"""Truncated stride-8 encoders, deep necks, and frozen backbone BatchNorm."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.encoder import Encoder
from models.lss import LiftSplatShoot, build_model
from utils.config import load_config
from utils.seed import set_seed

BOUNDS = (-50.0, 50.0, 0.5)

# Seed-42 reference LSS, configs/phase4_lss.yaml, backbone resnet18.
# pretrained=False so the pin does not need ImageNet weights.
# These hashes matched the model built at b49a1dc and at 5648639.
REFERENCE_PARAM_COUNT = 772462
REFERENCE_STATE_SHA256 = "13d4e679f8c10f0fa0e00952206f76c41d1c5973df0ed8ce1e04585c49d53036"
REFERENCE_LOGITS_SHA256 = "df3ca399606686966e2a86e76a37dd60df352bd4290cdccbea4d2445c4a22ed1"
REFERENCE_PARAM_NAMES = (
    "backbone.body.0.weight",
    "backbone.body.1.weight",
    "backbone.body.1.bias",
    "backbone.body.4.0.conv1.weight",
    "backbone.body.4.0.bn1.weight",
    "backbone.body.4.0.bn1.bias",
    "backbone.body.4.0.conv2.weight",
    "backbone.body.4.0.bn2.weight",
    "backbone.body.4.0.bn2.bias",
    "backbone.body.4.1.conv1.weight",
    "backbone.body.4.1.bn1.weight",
    "backbone.body.4.1.bn1.bias",
    "backbone.body.4.1.conv2.weight",
    "backbone.body.4.1.bn2.weight",
    "backbone.body.4.1.bn2.bias",
    "backbone.body.5.0.conv1.weight",
    "backbone.body.5.0.bn1.weight",
    "backbone.body.5.0.bn1.bias",
    "backbone.body.5.0.conv2.weight",
    "backbone.body.5.0.bn2.weight",
    "backbone.body.5.0.bn2.bias",
    "backbone.body.5.0.downsample.0.weight",
    "backbone.body.5.0.downsample.1.weight",
    "backbone.body.5.0.downsample.1.bias",
    "backbone.body.5.1.conv1.weight",
    "backbone.body.5.1.bn1.weight",
    "backbone.body.5.1.bn1.bias",
    "backbone.body.5.1.conv2.weight",
    "backbone.body.5.1.bn2.weight",
    "backbone.body.5.1.bn2.bias",
    "backbone.proj.weight",
    "backbone.proj.bias",
    "lift.depth_head.weight",
    "lift.depth_head.bias",
    "lift.context_head.weight",
    "lift.context_head.bias",
    "head.net.0.0.weight",
    "head.net.0.1.weight",
    "head.net.0.1.bias",
    "head.net.1.0.weight",
    "head.net.1.1.weight",
    "head.net.1.1.bias",
    "head.net.2.weight",
    "head.net.2.bias",
)


def _stage_params(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters())


def _tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(cpu.shape)).encode())
    digest.update(str(cpu.dtype).encode())
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def _state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def _cached_resnet18_weights() -> Path | None:
    home = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch"))
    path = home / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
    return path if path.is_file() else None


def test_truncated_resnet18_keeps_stem_layer1_and_layer2():
    encoder = Encoder("resnet18", out_channels=64, pretrained=False)
    body = encoder.body
    assert isinstance(body, nn.Sequential)
    assert len(body) == 6
    assert _stage_params(body[0]) == 9408
    assert _stage_params(body[1]) == 128
    assert _stage_params(body[4]) == 147968
    assert _stage_params(body[5]) == 525568
    assert _stage_params(body) == 683072
    assert _stage_params(encoder.proj) == 8256
    assert _stage_params(encoder) == 691328
    features = encoder(torch.zeros(1, 3, 224, 480))
    assert tuple(features.shape) == (1, 64, 28, 60)


def test_truncated_efficientnet_keeps_features_through_the_first_stride8_block():
    encoder = Encoder("efficientnet_b0", out_channels=64, pretrained=False)
    body = encoder.body
    assert isinstance(body, nn.Sequential)
    assert len(body) == 4
    assert [_stage_params(layer) for layer in body] == [928, 1448, 16714, 46640]
    assert _stage_params(body) == 65730
    assert _stage_params(encoder.proj) == 2624
    assert _stage_params(encoder) == 68354
    features = encoder(torch.zeros(1, 3, 224, 480))
    assert tuple(features.shape) == (1, 64, 28, 60)


def test_deep_encoders_return_the_stride8_grid_the_splat_already_uses():
    for name, image_hw, expected in (
        ("resnet18_deep", (224, 480), (1, 64, 28, 60)),
        ("efficientnet_b0_deep", (224, 480), (1, 64, 28, 60)),
        ("resnet18_deep", (128, 352), (1, 64, 16, 44)),
        ("efficientnet_b0_deep", (128, 352), (1, 64, 16, 44)),
    ):
        encoder = Encoder(name, out_channels=64, pretrained=False)
        assert encoder.stride == 8
        features = encoder(torch.zeros(1, 3, *image_hw))
        assert tuple(features.shape) == expected


def test_deep_resnet_keeps_layer3_and_layer4_and_deep_efficientnet_keeps_the_last_stage():
    resnet = Encoder("resnet18_deep", out_channels=64, pretrained=False)
    assert hasattr(resnet.body, "layer3")
    assert hasattr(resnet.body, "layer4")
    assert _stage_params(resnet.body.layer3) == 2099712
    assert _stage_params(resnet.body.layer4) == 8393728
    efficient = Encoder("efficientnet_b0_deep", out_channels=64, pretrained=False)
    assert len(efficient.body.features) == 9
    assert _stage_params(efficient.body.features[5]) == 543148
    assert _stage_params(efficient.body.features[8]) == 412160


def test_deep_backbone_batchnorm_stays_frozen_and_the_decoder_is_groupnorm():
    for backbone in ("resnet18_deep", "efficientnet_b0_deep"):
        model = LiftSplatShoot(
            x_bound=BOUNDS,
            y_bound=BOUNDS,
            d_bound=(1.0, 5.0, 1.0),
            backbone_channels=8,
            context_channels=8,
            backbone=backbone,
            pretrained=False,
        )
        model.train()
        batch_norms = [
            module for module in model.backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)
        ]
        assert batch_norms
        assert all(not module.training for module in batch_norms)
        assert all(module.weight is not None and not module.weight.requires_grad for module in batch_norms)
        assert all(module.bias is not None and not module.bias.requires_grad for module in batch_norms)
        conv = [param for param in model.backbone.parameters() if param.ndim == 4]
        assert conv and all(param.requires_grad for param in conv)
        assert any(isinstance(module, torch.nn.GroupNorm) for module in model.backbone.modules())
        assert any(isinstance(module, torch.nn.GroupNorm) for module in model.head.modules())
        assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in model.head.modules())


def test_reference_and_deep_configs_build_the_named_encoder():
    images = torch.zeros(1, 6, 3, 64, 128)
    for path, name in (
        ("configs/phase4_lss.yaml", "resnet18"),
        ("configs/phase4_resnet18_deep.yaml", "resnet18_deep"),
        ("configs/phase4_efficientnet_deep.yaml", "efficientnet_b0_deep"),
    ):
        cfg = load_config(ROOT / path)
        cfg["model"]["pretrained"] = False
        model = build_model(cfg)
        assert model.backbone.name == name
        logits = model(images)
        assert tuple(logits.shape) == (1, 2, 200, 200)


def test_reference_configs_still_select_truncated_resnet18():
    for name in (
        "phase4_lss.yaml",
        "phase4_lss_seed43.yaml",
        "phase4_lss_seed44.yaml",
        "phase4_depth_4_45.yaml",
        "phase4_depth_1_60.yaml",
        "phase4_image_128x352.yaml",
    ):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg["model"]["backbone"] == "resnet18"


def test_reference_encoder_path_matches_seed42_checksums():
    cfg = load_config(ROOT / "configs" / "phase4_lss.yaml")
    cfg["model"]["pretrained"] = False
    set_seed(42)
    model = build_model(cfg)
    model.eval()
    assert model.backbone.name == "resnet18"
    assert [name for name, _ in model.named_parameters()] == list(REFERENCE_PARAM_NAMES)
    assert sum(param.numel() for param in model.parameters()) == REFERENCE_PARAM_COUNT
    assert _state_sha256(model) == REFERENCE_STATE_SHA256
    generator = torch.Generator().manual_seed(42)
    images = torch.rand(1, 6, 3, 224, 480, generator=generator)
    with torch.no_grad():
        logits = model(images)
    assert tuple(logits.shape) == (1, 2, 200, 200)
    assert _tensor_sha256(logits) == REFERENCE_LOGITS_SHA256


def test_reference_pretrained_path_matches_when_weights_are_cached():
    weights = _cached_resnet18_weights()
    if weights is None:
        import pytest

        pytest.skip("cached resnet18 weights are not present")
    cfg = load_config(ROOT / "configs" / "phase4_lss.yaml")
    assert cfg["model"]["pretrained"] is True
    set_seed(42)
    model = build_model(cfg)
    model.eval()
    assert sum(param.numel() for param in model.parameters()) == REFERENCE_PARAM_COUNT
    assert [name for name, _ in model.named_parameters()] == list(REFERENCE_PARAM_NAMES)
    assert _state_sha256(model) == "5c7ea52b7360f84f33faaae009c317b98e18f640fd3f4cffb70217e366e1c82b"
    generator = torch.Generator().manual_seed(42)
    images = torch.rand(1, 6, 3, 224, 480, generator=generator)
    with torch.no_grad():
        logits = model(images)
    assert _tensor_sha256(logits) == "50cccce00d8a06ac8bc9108b9cba2d5566d6f672c56df360cfefdde3af0e5ca4"


def test_deep_backbones_reuse_the_cached_imagenet_files():
    from tools.cache_weights import needed_backbones

    assert needed_backbones(["configs/phase4_resnet18_deep.yaml"]) == ["resnet18"]
    assert needed_backbones(["configs/phase4_efficientnet_deep.yaml"]) == ["efficientnet_b0"]
    script = (ROOT / "scripts" / "check_pretrained_weights.sh").read_text()
    assert "resnet18_deep" in script
    assert "efficientnet_b0_deep" in script
