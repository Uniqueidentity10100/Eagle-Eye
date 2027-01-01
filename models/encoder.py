"""Camera encoders for the front-camera baselines.

tiny is the Phase 1 stride-8 CNN, used when ImageNet weights are not wanted.
It is GroupNorm, like the BEV decoder. resnet18 and efficientnet_b0 are
ImageNet classifiers cut at stride 8, then a 1x1 projection. Their BatchNorm
stays in eval mode on the ImageNet running statistics (or the initialization,
when the backbone is not pretrained), and the affine scale and bias are not
trained. A training step and eval.py therefore see the same features.
Pretrained nets also see ImageNet mean and std; the dataset still stores
pixels in [0, 1].

resnet18 and efficientnet_b0 stay truncated at stride 8. That is the
reference encoder. resnet18_deep and efficientnet_b0_deep keep the full
trunk and upsample-and-concatenate back to the same stride-8 grid.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import Backbone
from models.blocks import conv_gn_relu

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    def __init__(self, name: str, out_channels: int, pretrained: bool) -> None:
        super().__init__()
        if name not in ("tiny", "resnet18", "efficientnet_b0", "resnet18_deep", "efficientnet_b0_deep"):
            raise ValueError(
                "backbone must be tiny, resnet18, efficientnet_b0, "
                f"resnet18_deep, or efficientnet_b0_deep, got {name}"
            )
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
        elif name == "efficientnet_b0":
            body, channels = _efficientnet_stride8(self.pretrained)
            self.body = body
            self.proj = nn.Conv2d(channels, out_channels, kernel_size=1)
            self._normalize = self.pretrained
        elif name == "resnet18_deep":
            self.body = _resnet18_deep(self.pretrained, out_channels)
            self.proj = nn.Identity()
            self._normalize = self.pretrained
        else:
            self.body = _efficientnet_b0_deep(self.pretrained, out_channels)
            self.proj = nn.Identity()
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


def _upsample_to(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)


class _ResNet18Deep(nn.Module):
    """Full ResNet-18 trunk through layer4, then a neck back to stride 8."""

    def __init__(self, pretrained: bool, out_channels: int) -> None:
        super().__init__()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise ImportError(
                "torchvision is required for resnet18_deep. Install torchvision=0.20.1 "
                "into the Phase 1 env (it matches pytorch=2.5.1)."
            ) from exc
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        # layer4 is stride 32, layer3 stride 16, layer2 stride 8.
        self.fuse16 = conv_gn_relu(512 + 256, 256)
        self.fuse8 = conv_gn_relu(256 + 128, 128)
        self.proj = nn.Conv2d(128, out_channels, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        hidden = self.stem(images)
        hidden = self.layer1(hidden)
        stride8 = self.layer2(hidden)
        stride16 = self.layer3(stride8)
        stride32 = self.layer4(stride16)
        fused16 = self.fuse16(torch.cat((_upsample_to(stride32, stride16), stride16), dim=1))
        fused8 = self.fuse8(torch.cat((_upsample_to(fused16, stride8), stride8), dim=1))
        return self.proj(fused8)


class _EfficientNetB0Deep(nn.Module):
    """Full EfficientNet-B0 trunk, paper concat at stride 16, then stride 8.

    Torchvision features[5] is the last stride-16 map (112 channels).
    features[8] is the last stride-32 map (1280 channels). features[3] is
    the stride-8 map (40 channels). The paper upsamples reduction_5 and
    concatenates it with reduction_4. That concat is still stride 16, so
    this neck then upsamples again and concatenates with the stride-8 map.
    """

    def __init__(self, pretrained: bool, out_channels: int) -> None:
        super().__init__()
        try:
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        except ImportError as exc:
            raise ImportError(
                "torchvision is required for efficientnet_b0_deep. Install torchvision=0.20.1 "
                "into the Phase 1 env (it matches pytorch=2.5.1)."
            ) from exc
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = efficientnet_b0(weights=weights)
        self.features = net.features
        self.fuse16 = conv_gn_relu(1280 + 112, 112)
        self.fuse8 = conv_gn_relu(112 + 40, out_channels)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        hidden = images
        stride8 = None
        stride16 = None
        stride32 = None
        for index, layer in enumerate(self.features):
            hidden = layer(hidden)
            if index == 3:
                stride8 = hidden
            elif index == 5:
                stride16 = hidden
            elif index == 8:
                stride32 = hidden
        if stride8 is None or stride16 is None or stride32 is None:
            raise RuntimeError("efficientnet_b0_deep did not see the stride-8, stride-16, and stride-32 taps")
        fused16 = self.fuse16(torch.cat((_upsample_to(stride32, stride16), stride16), dim=1))
        return self.fuse8(torch.cat((_upsample_to(fused16, stride8), stride8), dim=1))


def _resnet18_deep(pretrained: bool, out_channels: int) -> nn.Module:
    return _ResNet18Deep(pretrained, out_channels)


def _efficientnet_b0_deep(pretrained: bool, out_channels: int) -> nn.Module:
    return _EfficientNetB0Deep(pretrained, out_channels)
