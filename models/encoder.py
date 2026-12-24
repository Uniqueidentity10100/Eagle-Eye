"""Camera encoders for the front-camera baselines.

tiny is the Phase 1 stride-8 CNN, used when ImageNet weights are not wanted.
It is GroupNorm, like the BEV decoder. resnet18 and efficientnet_b0 are
ImageNet classifiers cut at stride 8, then a 1x1 projection. Their BatchNorm
stays in eval mode on the ImageNet running statistics (or the initialization,
when the backbone is not pretrained), and the affine scale and bias are not
trained. A training step and eval.py therefore see the same features.
Pretrained nets also see ImageNet mean and std; the dataset still stores
pixels in [0, 1].

BatchNorm is frozen because overfit batches of size 2 made running
statistics noisy: IPM eval IoU fell from 0.277 in train mode to 0.002 in
eval. The BEV decoder uses GroupNorm for the same reason. Phase 3 reuses
this Encoder with resnet18 so the six-camera run matches the Phase 2
front baselines. Phase 3 images are 224x480, stride 8, so the feature
map is 28x60 with 64 projected channels.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.backbone import Backbone

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    """Stride-8 camera encoder with optional ImageNet weights and frozen BN.

    One instance is shared across cameras. Callers pass (B, 3, H, W);
    Lift-Splat-Shoot flattens six cameras into that layout first. Output
    width is out_channels (64 in Phase 3).
    """

    def __init__(self, name: str, out_channels: int, pretrained: bool) -> None:
        """Select tiny, resnet18, or efficientnet_b0 and freeze BatchNorm.

        Args:
            name (str): tiny, resnet18, or efficientnet_b0.
            out_channels (int): Projected feature width. Phase 3 uses 64.
            pretrained (bool): Load ImageNet weights when name is not tiny.
                Tiny always ignores this flag. Pretrained encoders also
                apply ImageNet mean and std.

        Raises:
            ValueError: If name is not one of the three supported encoders.
        """
        super().__init__()
        if name not in ("tiny", "resnet18", "efficientnet_b0"):
            raise ValueError(f"backbone must be tiny, resnet18, or efficientnet_b0, got {name}")
        self.name = name
        self.stride = 8
        # Tiny has no ImageNet checkpoint, even if the config asks for pretrained.
        self.pretrained = bool(pretrained) and name != "tiny"
        if name == "tiny":
            self.body = Backbone(out_channels)
            self.proj = nn.Identity()
            self._normalize = False
        elif name == "resnet18":
            body, channels = _resnet18_stride8(self.pretrained)
            self.body = body
            # 1x1 maps ResNet-18 layer2 (128 channels) onto the BEV width.
            self.proj = nn.Conv2d(channels, out_channels, kernel_size=1)
            self._normalize = self.pretrained
        else:
            body, channels = _efficientnet_stride8(self.pretrained)
            self.body = body
            self.proj = nn.Conv2d(channels, out_channels, kernel_size=1)
            self._normalize = self.pretrained
        # (3,) -> (1, 3, 1, 1) so mean/std broadcast over (B, 3, H, W).
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean)
        self.register_buffer("imagenet_std", std)
        self._freeze_batchnorm()

    def train(self, mode: bool = True):
        """Set train/eval mode, then put every BatchNorm back into eval.

        nn.Module.train would otherwise restore BatchNorm running-stat
        updates. Overfit batches of size 2 made those stats noisy and
        dropped IPM eval IoU from 0.277 to 0.002, so BN stays frozen
        even while convolution weights train.

        Args:
            mode (bool): True for training mode, False for eval.

        Returns:
            Encoder: self, matching nn.Module.train.
        """
        super().train(mode)
        self._freeze_batchnorm()
        return self

    def _freeze_batchnorm(self) -> None:
        """Keep every BatchNorm in eval mode with affine parameters frozen.

        Running mean and variance stay at the ImageNet values (or at the
        initialization when pretrained is False). Scale and bias do not
        receive gradients. GroupNorm modules are left untouched.
        """
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                # eval(): use stored running stats, do not update them.
                module.eval()
                if module.weight is not None:
                    module.weight.requires_grad_(False)
                if module.bias is not None:
                    module.bias.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode RGB images to a stride-8 feature map.

        Args:
            images (torch.Tensor): Shape (B, 3, H, W), float in [0, 1]
                before ImageNet norm. Phase 3 uses H=224, W=480. H and W
                must be divisible by stride 8. When LSS packs cameras,
                B is B_batch * N_cams.

        Returns:
            torch.Tensor: Features of shape (B, out_channels, H/8, W/8).
            Phase 3: (B, 64, 28, 60).

        Raises:
            ValueError: If images is not (B, 3, H, W).
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"encoder expected (B, 3, H, W), got {tuple(images.shape)}")
        if self._normalize:
            # ImageNet classifiers expect (x - mean) / std. Dataset pixels
            # stay in [0, 1]; only pretrained encoders apply this.
            images = (images - self.imagenet_mean) / self.imagenet_std
        return self.proj(self.body(images))


def _resnet18_stride8(pretrained: bool) -> tuple[nn.Module, int]:
    """Cut ImageNet ResNet-18 after layer2 so the map is stride 8.

    conv1 (stride 2), maxpool (stride 2), and layer2 (stride 2) together
    downsample by 8. layer3 and later are dropped because IPM and LSS
    sample this 28x60 grid, not a coarser classifier map.

    Args:
        pretrained (bool): Load ResNet18_Weights.IMAGENET1K_V1 when True.

    Returns:
        tuple[nn.Module, int]: Sequential body and channel count 128.

    Raises:
        ImportError: If torchvision is not installed.
    """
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
    """Cut EfficientNet-B0 at the first feature map whose spatial size is 1/8.

    EfficientNet's features list is not a named stride-8 stage like
    ResNet layer2, so a 64x64 probe walks layers until both spatial axes
    are at most 8. The returned channel count is whatever that cut emits.

    Args:
        pretrained (bool): Load EfficientNet_B0_Weights.IMAGENET1K_V1
            when True.

    Returns:
        tuple[nn.Module, int]: Sequential prefix of net.features and the
        channel count at the stride-8 cut.

    Raises:
        ImportError: If torchvision is not installed.
        RuntimeError: If the probe width is not 8 after the cut.
    """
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
    # Square 64x64 probe: stride 8 must land on 8x8.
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
    if hidden.shape[-1] != 64 // 8:
        raise RuntimeError(f"efficientnet_b0 stride-8 cut produced spatial size {tuple(hidden.shape)}")
    return nn.Sequential(*used), channels
