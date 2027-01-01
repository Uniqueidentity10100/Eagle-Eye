"""Truncated stride-8 encoders, deep necks, and frozen backbone BatchNorm."""

from __future__ import annotations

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

BOUNDS = (-50.0, 50.0, 0.5)


def _stage_params(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters())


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


def test_deep_backbones_reuse_the_cached_imagenet_files():
    from tools.cache_weights import needed_backbones

    assert needed_backbones(["configs/phase4_resnet18_deep.yaml"]) == ["resnet18"]
    assert needed_backbones(["configs/phase4_efficientnet_deep.yaml"]) == ["efficientnet_b0"]
    script = (ROOT / "scripts" / "check_pretrained_weights.sh").read_text()
    assert "resnet18_deep" in script
    assert "efficientnet_b0_deep" in script
