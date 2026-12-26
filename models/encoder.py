"""Camera encoders for the front-camera baselines.

tiny is the Phase 1 stride-8 CNN, used when ImageNet weights are not wanted.
It is GroupNorm, like the BEV decoder. resnet18 and efficientnet_b0 are
ImageNet classifiers cut at stride 8, then a 1x1 projection. Their BatchNorm
stays in eval mode on the ImageNet running statistics (or the initialization,
when the backbone is not pretrained), and the affine scale and bias are not
trained. A training step and eval.py therefore see the same features.
Pretrained nets also see ImageNet mean and std; the dataset still stores
pixels in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.backbone import Backbone

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    def __init__(self, name: str, out_channels: int, pretrained: bool) -> None:
        super().__init__()
        if name not in ("tiny", "resnet18", "efficientnet_b0"):
            raise ValueError(f"backbone must be tiny, resnet18, or efficientnet_b0, got {name}")
        self.name = name
        self.stride = 8
        self.pretrained = bool(pretrained) and name != "tiny"
        if name == "tiny":
            self.body = Backbone(out_channels)
            self.proj = nn.Identity()
            self._normalize = False
        elif name == "resnet18":
            body, channels = _resnet18_stride8(self.pretrained)
            self.body = body
            self.proj = nn.Conv2d(channels, out_channels, kernel_size=1)
            self._normalize = self.pretrained
        else:
            body, channels = _efficientnet_stride8(self.pretrained)
            self.body = body
            self.proj = nn.Conv2d(channels, out_channels, kernel_size=1)
            self._normalize = self.pretrained
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)
        self._freeze_batchnorm()

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_batchnorm()
        return self

    def _freeze_batchnorm(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
                if module.weight is not None:
                    module.weight.requires_grad_(False)
                if module.bias is not None:
                    module.bias.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"encoder expected (B, 3, H, W), got {tuple(images.shape)}")
        if self._normalize:
            images = (images - self.imagenet_mean) / self.imagenet_std
        return self.proj(self.body(images))


def _resnet18_stride8(pretrained: bool) -> tuple[nn.Module, int]:
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for resnet18. Install torchvision=0.20.1 "
            "into the Phase 1 env (it matches pytorch=2.5.1)."
        ) from exc
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = resnet18(weights=weights)
    # conv1 stride 2, maxpool stride 2, layer2 stride 2 → 8. 128 channels.
    body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
    return body, 128


def _efficientnet_stride8(pretrained: bool) -> tuple[nn.Module, int]:
    try:
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for efficientnet_b0. Install torchvision=0.20.1 "
            "into the Phase 1 env (it matches pytorch=2.5.1)."
        ) from exc
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    net = efficientnet_b0(weights=weights)
    used = []
    probe = torch.zeros(1, 3, 64, 64)
    hidden = probe
    channels = 3
    with torch.no_grad():
        for layer in net.features:
            hidden = layer(hidden)
            used.append(layer)
            channels = int(hidden.shape[1])
            if hidden.shape[-2] <= 64 // 8 and hidden.shape[-1] <= 64 // 8:
                break
    if hidden.shape[-2] != 64 // 8 or hidden.shape[-1] != 64 // 8:
        raise RuntimeError(f"efficientnet_b0 stride-8 cut produced spatial size {tuple(hidden.shape)}")
    return nn.Sequential(*used), channels
