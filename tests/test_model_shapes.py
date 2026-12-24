"""CPU forward of the LSS model. No dataset and no pretrained weights.

Splat binning matches the stored BEV convention: row grows with ego forward,
column with ego left. A point at (0.1, 0.1) lands in cell (100, 100).
"""

from __future__ import annotations

from pathlib import Path

import torch

from models.lss import LiftSplatShoot, build_model
from models.splat import splat_to_bev
from utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-50.0, 50.0, 0.5)


def test_splat_known_point_lands_in_center_bin():
    """One frustum feature at ego (0.1, 0.1) writes cell (100, 100); a far point is dropped.

    features is (B, N, C, D, H, W) = (1, 1, 1, 1, 1, 1). points is
    (1, 1, 1, 1, 1, 3). The splat sums into (1, 1, 200, 200). A point at
    x = 1000 m is outside ±50 m, so the canvas stays zero.
    """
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
    """A tiny LSS forward on CPU emits finite (2, 2, 200, 200) logits and a head gradient.

    Images are (B, 6, 3, H, W) = (2, 6, 3, 32, 64). Intrinsics and extrinsics
    are omitted, so the model uses the built-in pinhole and surround poses.
    """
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
    """build_model on debug.yaml emits (1, 2, 200, 200) finite logits at the config image size.

    The debug image size is read from the YAML so a later resolution change
    still has to match the 200×200 label grid.
    """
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
