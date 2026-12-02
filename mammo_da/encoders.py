"""Pretrained encoders and update scopes.

Frozen benchmark (lower bound 1): eight encoders, all parameters frozen.
Partial update (L1, used for lower bound 2, the upper bound and adaptation):
  Mammo-FM  : last EfficientNet-B5 stage (_blocks 36-38), _conv_head, _bn1
  DINOv3-B  : last transformer block + final norm
  RAD-DINO  : last transformer block + final layernorm
All encoder modules stay in eval mode (dropout off, BatchNorm running
statistics frozen); BN affine weights inside the L1 scope are trainable.
Feature = global average pool (CNNs) or CLS token (ViTs).

Mammo-FM and Mammo-CLIP use the custom EfficientNet from the Mammo-CLIP code
base. Set MAMMOCLIP_CODE to the folder that contains `efficientnet_custom.py`.
"""
import os
import sys

import torch

IMAGENET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
MAMMO = dict(mean=[0.3089279] * 3, std=[0.25053555408335154] * 3)

# name: source, weights, feature dimension, frozen-benchmark input size (H, W)
ENCODERS = {
    'mammo_fm': dict(source='mammoclip', weights='batmanLab/Mammo-FM:Mammo-FM_BatmanlabTrained_CLIP.tar',
                     dim=2048, input_hw=(1520, 912), **MAMMO),
    'mammo_clip_b5': dict(source='mammoclip', weights='shawn24/Mammo-CLIP:Pre-trained-checkpoints/b5-model-best-epoch-7.tar',
                          dim=2048, input_hw=(1520, 912), **MAMMO),
    'dinov3_b16': dict(source='hf', weights='facebook/dinov3-vitb16-pretrain-lvd1689m',
                       dim=768, input_hw=(224, 224), **IMAGENET),
    'rad_dino': dict(source='hf', weights='microsoft/rad-dino',
                     dim=768, input_hw=(518, 518), mean=[0.5307] * 3, std=[0.2583] * 3),
    'mae_b16': dict(source='timm', weights='vit_base_patch16_224.mae', dim=768, input_hw=(224, 224), **IMAGENET),
    'convnextv2_tiny': dict(source='timm', weights='convnextv2_tiny.fcmae_ft_in22k_in1k', dim=768, input_hw=(224, 224), **IMAGENET),
    'dinov1_s16': dict(source='timm', weights='vit_small_patch16_224.dino', dim=384, input_hw=(224, 224), **IMAGENET),
    'imagenet_efficientnet_b0': dict(source='torchvision', weights='IMAGENET1K_V1', dim=1280, input_hw=(224, 224), **IMAGENET),
}

L1_SCOPE = {
    'mammo_fm': ['_blocks.36', '_blocks.37', '_blocks.38', '_conv_head', '_bn1'],
    'dinov3_b16': ['model.layer.{last}', 'norm'],
    'rad_dino': ['encoder.layer.{last}', 'layernorm'],
}


def _mammoclip_efficientnet(weights, image_hw):
    sys.path.insert(0, os.environ.get('MAMMOCLIP_CODE', '.'))
    from efficientnet_custom import EfficientNet
    from huggingface_hub import hf_hub_download
    repo, filename = weights.split(':')
    net = EfficientNet.from_name('efficientnet-b5', num_classes=1, image_size=tuple(image_hw))
    state = torch.load(hf_hub_download(repo, filename), map_location='cpu', weights_only=False)['model']
    net.load_state_dict({k.removeprefix('image_encoder.'): v for k, v in state.items()
                         if k.startswith('image_encoder.')}, strict=True)
    return net, net


def build_encoder(name, depth='L0', image_hw=None):
    """Return (module, forward(x) -> features, spec). depth: 'L0' frozen, 'L1' partial."""
    spec = dict(ENCODERS[name], name=name)
    image_hw = image_hw or spec['input_hw']
    if spec['source'] == 'mammoclip':
        net, _ = _mammoclip_efficientnet(spec['weights'], image_hw)
        forward = net
    elif spec['source'] == 'hf':
        from transformers import AutoModel
        net = AutoModel.from_pretrained(spec['weights'])
        forward = lambda x: net(pixel_values=x).last_hidden_state[:, 0]
    elif spec['source'] == 'timm':
        import timm
        net = timm.create_model(spec['weights'], pretrained=True, num_classes=0)
        forward = net
    else:
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        forward = lambda x: net.avgpool(net.features(x)).flatten(1)

    net.eval()
    scope = []
    if depth == 'L1':
        if name not in L1_SCOPE:
            raise ValueError(f'No partial-update scope defined for {name}')
        blocks = net.model.layer if name == 'dinov3_b16' else getattr(getattr(net, 'encoder', None), 'layer', [])
        scope = [s.format(last=len(blocks) - 1) for s in L1_SCOPE[name]]
    for n, p in net.named_parameters():
        p.requires_grad_(any(n == s or n.startswith(s + '.') for s in scope))
    return net, forward, spec


class Classifier(torch.nn.Module):
    """Encoder + linear head. Input: (B, 1, H, W) in [0, 1]. Returns (logits, features)."""

    def __init__(self, encoder_name, classes, depth='L1', image_hw=(1024, 768)):
        super().__init__()
        self.encoder, self._forward, spec = build_encoder(encoder_name, depth, image_hw)
        self.head = torch.nn.Linear(spec['dim'], classes)
        self.register_buffer('mean', torch.tensor(spec['mean'])[None, :, None, None])
        self.register_buffer('std', torch.tensor(spec['std'])[None, :, None, None])

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # frozen normalisation statistics, no dropout
        return self

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            features = self._forward(x)
        features = features.float()
        return self.head(features), features

    def trainable_state(self):
        return dict(head={k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
                    enc={n: p.detach().cpu().clone() for n, p in self.encoder.named_parameters() if p.requires_grad})

    def load_trainable_state(self, state):
        self.head.load_state_dict(state['head'])
        params = dict(self.encoder.named_parameters())
        with torch.no_grad():
            for n, v in state['enc'].items():
                params[n].copy_(v)
