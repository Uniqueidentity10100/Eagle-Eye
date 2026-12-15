"""CPU forward of the LSS model. No dataset and no pretrained weights."""

from __future__ import annotations

from pathlib import Path

import torch

from models.lss import LiftSplatShoot, build_model
from models.splat import splat_to_bev
from utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-50.0, 50.0, 0.5)


def test_splat_known_point_lands_in_center_bin():
    features = torch.zeros(1, 1, 1, 1, 1, 1)
    features[0, 0, 0, 0, 0, 0] = 1.0
    points = torch.zeros(1, 1, 1, 1, 1, 3)
    points[..., 0] = 0.1
    points[..., 1] = 0.1
    bev = splat_to_bev(features, points, BOUNDS, BOUNDS)
    assert bev.shape == (1, 1, 200, 200)
    assert float(bev[0, 0, 100, 100]) == 1.0
    assert float(bev.sum()) == 1.0

    points[..., 0] = 1000.0
    missed = splat_to_bev(features, points, BOUNDS, BOUNDS)
    assert float(missed.sum()) == 0.0


def test_dummy_cpu_forward_logits_are_2_by_200_by_200():
    torch.manual_seed(0)
    model = LiftSplatShoot(
        x_bound=BOUNDS,
        y_bound=BOUNDS,
        d_bound=(1.0, 5.0, 1.0),
        backbone_channels=16,
        context_channels=16,
    )
    model.train()
    images = torch.randn(2, 6, 3, 32, 64)
    logits = model(images)
    assert logits.shape == (2, 2, 200, 200)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert model.head.net[-1].weight.grad is not None
    assert torch.isfinite(model.head.net[-1].weight.grad).all()


def test_debug_config_forward_matches_grid():
    torch.manual_seed(0)
    cfg = load_config(ROOT / "configs" / "debug.yaml")
    model = build_model(cfg)
    model.eval()
    height, width = cfg["data"]["image_size"]
    images = torch.randn(1, 6, 3, int(height), int(width))
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (1, 2, 200, 200)
    assert torch.isfinite(logits).all()
