"""Phase 2 geometry, losses, and front-camera forwards. No nuScenes files.

Stored BEV: row increases with ego forward, column with ego left. The lock
is that (10 m forward, 5 m left) is row 120, column 110. Display flip
(forward up, ego left on the left) is only in the viewers.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from data.augment import update_intrinsic_for_crop
from data.cache import assert_meta, label_spec, load_target, save_target, write_meta
from data.targets import annotation_kept, category_allowed
from data.bev import rasterize_bev
from data.geometry import ego_xy_to_bev_rc
from models.front import FrontBaseline
from models.ipm import ground_to_pixels, ipm_backward, ipm_sample, pixels_to_ground
from utils.bev_vis import bev_color, ego_xy_to_display, prediction_panel
from utils.visibility import frustum_mask
from utils.config import load_config
from utils.loss import BEVLoss
from utils.metrics import distance_masks
from utils.results import HEADER, write_results
from utils.scene import scene_tags
from utils.schedule import cosine_warmup_lr

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-50.0, 50.0, 0.5)


def _front_pose(height: float = 1.5) -> torch.Tensor:
    """Front-camera ego_from_camera with the optical axis along ego +x.

    Camera at (0, 0, height). OpenCV +z is ego +x, +x is ego -y, +y is ego -z.
    Image right is therefore ego right (negative y).

    Args:
        height: Camera height above z = 0, in meters.

    Returns:
        float32 tensor of shape (4, 4).
    """
    pose = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    pose[2, 3] = height
    return pose


def _intrinsic() -> torch.Tensor:
    """Pinhole intrinsic used by the synthetic front-camera tests.

    fx = fy = 100, principal point (50, 40), matching an 80×100 image.

    Returns:
        float32 tensor of shape (3, 3).
    """
    return torch.tensor(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )


def test_vehicle_categories_skip_bikes_and_prefix_traps():
    """vehicle.car matches exactly; vehicle.bus covers bus.rigid; bikes and carts do not.

    Prefix matching requires a trailing dot, so vehicle.cart is not vehicle.car.
    Visibility token "1" is dropped when min_visibility is 2, and kept when the
    floor is 1. A bicycle is never in the vehicle.car set.
    """
    assert category_allowed("vehicle.car", ("vehicle.car",))
    assert category_allowed("vehicle.bus.rigid", ("vehicle.bus",))
    assert not category_allowed("vehicle.cart", ("vehicle.car",))
    assert not category_allowed("vehicle.motorcycle", ("vehicle.car", "vehicle.bus"))
    kept = {"category_name": "vehicle.car", "visibility_token": "2"}
    hidden = {"category_name": "vehicle.car", "visibility_token": "1"}
    bike = {"category_name": "vehicle.bicycle", "visibility_token": "4"}
    assert annotation_kept(kept, ("vehicle.car",), 2)
    assert not annotation_kept(hidden, ("vehicle.car",), 2)
    assert annotation_kept(hidden, ("vehicle.car",), 1)
    assert not annotation_kept(bike, ("vehicle.car",), 1)


def test_crop_updates_principal_point_and_focal_length():
    """A crop shifts the principal point, then the resize scales focal length.

    Crop origin (10, 5) from a 20×20 window resized to 40×40 doubles fx/fy
    and moves (cx, cy) from (50, 40) to (80, 70). Extrinsics stay put: the
    camera did not move.
    """
    intrinsic = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    updated = update_intrinsic_for_crop(intrinsic, left=10, top=5, crop_w=20, crop_h=20, dst_w=40, dst_h=40)
    np.testing.assert_allclose(updated[0, 0], 200.0)
    np.testing.assert_allclose(updated[0, 2], 80.0)
    np.testing.assert_allclose(updated[1, 1], 200.0)
    np.testing.assert_allclose(updated[1, 2], 70.0)


def test_ground_hit_is_in_front_and_image_right_is_ego_right():
    """Image-right pixels hit negative ego y; image-left pixels hit positive ego y.

    With the synthetic front pose, pixel (75, 60) lands at (7.5, -1.875) and
    (25, 60) at (7.5, 1.875). Both hits are in front of the camera (x > 0).
    """
    pose = _front_pose()
    intrinsic = _intrinsic()
    right, right_ok = pixels_to_ground(torch.tensor([[75.0, 60.0]]), intrinsic, pose)
    left, left_ok = pixels_to_ground(torch.tensor([[25.0, 60.0]]), intrinsic, pose)
    assert bool(right_ok[0]) and bool(left_ok[0])
    torch.testing.assert_close(right[0], torch.tensor([7.5, -1.875]))
    torch.testing.assert_close(left[0], torch.tensor([7.5, 1.875]))
    assert float(right[0, 0]) > 0.0 and float(right[0, 1]) < 0.0
    assert float(left[0, 1]) > 0.0


def test_display_puts_forward_up_and_ego_left_on_the_left():
    """Viewers flip the stored grid so forward is up and ego left is image left.

    The stored grid keeps +y on the high column. Cell (120, 120) is forward
    and left of center, so after the display flip it paints in the upper-left
    of the PNG. ego_xy_to_display must put (10, 10) left of (10, -10) and
    above the image midline. Ground hits from image-left pixels must also
    land left of image-right hits on that canvas. The npz is not flipped.
    """
    target = np.zeros((2, 200, 200), dtype=np.float32)
    target[0, 120, 120] = 1.0
    painted = np.argwhere(bev_color(target)[..., 0] > 0.5)
    assert painted[:, 0].mean() < 100
    assert painted[:, 1].mean() < 100
    front_left = ego_xy_to_display(np.array([[10.0, 10.0]]), BOUNDS, BOUNDS)
    front_right = ego_xy_to_display(np.array([[10.0, -10.0]]), BOUNDS, BOUNDS)
    assert float(front_left[0, 0]) < float(front_right[0, 0])
    assert float(front_left[0, 1]) < 100
    pose = _front_pose()
    intrinsic = _intrinsic()
    right, _ = pixels_to_ground(torch.tensor([[75.0, 60.0]]), intrinsic, pose)
    left, _ = pixels_to_ground(torch.tensor([[25.0, 60.0]]), intrinsic, pose)
    left_px = ego_xy_to_display(left.numpy(), BOUNDS, BOUNDS)
    right_px = ego_xy_to_display(right.numpy(), BOUNDS, BOUNDS)
    assert float(left_px[0, 0]) < float(right_px[0, 0])


def test_box_at_ten_forward_five_left_fills_those_cells():
    """(10 m forward, 5 m left) is row 120, column 110.

    Row grows with ego +x and column with ego +y on the stored grid. A
    footprint covering [10.05, 10.45] × [5.05, 5.45] fills exactly the four
    cells (120, 110), (120, 111), (121, 110), (121, 111). The origin cell
    stays empty and the drivable channel stays zero.
    """
    row, col = ego_xy_to_bev_rc(np.array([[10.0, 5.0]]), BOUNDS, BOUNDS)
    assert int(row[0]) == 120 and int(col[0]) == 110
    footprint = np.array(
        [[10.05, 5.05], [10.45, 5.05], [10.45, 5.45], [10.05, 5.45]],
        dtype=np.float64,
    )
    target = rasterize_bev([footprint], [], [], BOUNDS, BOUNDS)
    filled = np.argwhere(target[0] > 0.5)
    assert filled.tolist() == [[120, 110], [120, 111], [121, 110], [121, 111]]
    assert target[0, 100, 100] == 0.0
    assert target[1].sum() == 0.0


def test_frustum_mask_keeps_the_forward_wedge_and_drops_the_far_corner():
    """The front-camera ground wedge keeps a forward cell and drops cells behind ego.

    frustum_mask returns bool (1, 200, 200). Cell (115, 100) is in front of
    the camera; (80, 100) is behind. A very wide focal length still drops the
    far corner (180, 180), which is outside the 50 m range or the wedge.
    """
    pose = _front_pose()
    intrinsic = _intrinsic()
    mask = frustum_mask(intrinsic, pose, (80, 100), BOUNDS, BOUNDS)
    assert mask.shape == (1, 200, 200)
    assert bool(mask[0, 115, 100])
    assert not bool(mask[0, 80, 100])
    wide = intrinsic.clone()
    wide[0, 0] = 10.0
    wide[1, 1] = 10.0
    wide_mask = frustum_mask(wide, pose, (80, 100), BOUNDS, BOUNDS)
    assert bool(wide_mask[0, 140, 140])
    assert not bool(wide_mask[0, 180, 180])


def test_prediction_panel_uses_the_same_flip_as_bev_color():
    """The wandb panel's ground-truth tile matches bev_color, including the display flip.

    prediction_panel concatenates camera, GT, and prediction. The middle tile
    is columns 40:240 of a 200-row panel. Cell (120, 120) is painted with the
    same flip as bev_color so wandb and the PNG tools agree.
    """
    image = np.zeros((3, 200, 40), dtype=np.float32)
    target = np.zeros((2, 200, 200), dtype=np.float32)
    target[0, 120, 120] = 1.0
    logits = np.full((2, 200, 200), -20.0, dtype=np.float32)
    panel = prediction_panel(image, target, logits)
    painted = bev_color(target)
    middle = panel[:, 40:240].astype(np.float32) / 255.0
    np.testing.assert_allclose(middle, painted, atol=1.0 / 255.0)


def test_ground_projection_round_trips_and_backward_ipm_zeros_behind():
    """pixels_to_ground then ground_to_pixels recovers the pixel; backward IPM zeros behind ego.

    A ground point at x = -10 m has negative camera depth. Backward IPM
    samples features of shape (1, 1, 2, 2) onto (1, 1, 200, 200). The lit
    feature at the bottom-right of the map writes cell (115, 96) above 3.
    Row 80 (behind) and cell (140, 0) stay zero. Forward splat is a different
    map, which is why backward is the default.
    """
    pose = _front_pose()
    intrinsic = _intrinsic()
    uv = torch.tensor([[75.0, 60.0]])
    xy, ok = pixels_to_ground(uv, intrinsic, pose)
    assert bool(ok[0])
    back, depth = ground_to_pixels(xy, intrinsic, pose)
    torch.testing.assert_close(back, uv, atol=1e-4, rtol=1e-4)
    assert float(depth[0]) > 0.0
    behind, behind_depth = ground_to_pixels(torch.tensor([[-10.0, 0.0]]), intrinsic, pose)
    assert float(behind_depth[0]) < 0.0
    assert behind.shape == (1, 2)

    features = torch.zeros(1, 1, 2, 2)
    features[0, 0, 1, 1] = 4.0
    bev = ipm_backward(features, intrinsic.unsqueeze(0), pose.unsqueeze(0), (80, 100), BOUNDS, BOUNDS)
    assert bev.shape == (1, 1, 200, 200)
    assert float(bev[0, 0, 115, 96]) > 3.0
    assert float(bev[0, 0, 80].abs().sum()) == 0.0
    assert float(bev[0, 0, 140, 0]) == 0.0
    forward = ipm_sample(features, intrinsic.unsqueeze(0), pose.unsqueeze(0), (80, 100), BOUNDS, BOUNDS)
    assert not torch.equal(bev, forward)


def test_ipm_scatters_that_hit_into_the_front_right_cell():
    """Forward IPM writes the lit feature into cell (115, 96) and nowhere else.

    Pixel (75, 60) hits ego (7.5, -1.875). Row 115 and column 96 follow from
    floor binning with origin at -50 m and 0.5 m cells. The BEV sum equals
    the feature value 4.
    """
    pose = _front_pose().unsqueeze(0)
    intrinsic = _intrinsic().unsqueeze(0)
    features = torch.zeros(1, 1, 2, 2)
    features[0, 0, 1, 1] = 4.0
    bev = ipm_sample(features, intrinsic, pose, (80, 100), BOUNDS, BOUNDS)
    assert bev.shape == (1, 1, 200, 200)
    assert float(bev[0, 0, 115, 96]) == 4.0
    assert float(bev.sum()) == 4.0


def test_distance_bands_split_near_and_far_cells():
    """Radial bands put the origin in 0–20 m and the far edge cell in 35–50 m.

    Cell centers are used. (100, 100) is near the ego. (199, 100) is near
    +50 m forward, so it is in 35–50 and not in 0–20.
    """
    masks = distance_masks(BOUNDS, BOUNDS)
    assert bool(masks["0-20"][100, 100])
    assert not bool(masks["35-50"][100, 100])
    assert bool(masks["35-50"][199, 100])
    assert not bool(masks["0-20"][199, 100])


def test_scene_tags_and_schedule():
    """Night and rain tags come from the scene text; warmup LR starts at 0.1 of base.

    Day is every scene that is not night. cosine_warmup_lr at step 0 with
    warmup 10 and base 1.0 is 0.1. The last warmup-scale step is below 0.1
    once cosine decay has started.
    """
    tags = scene_tags("Night, rain, downtown")
    assert tags == {"day": False, "night": True, "rain": True}
    assert scene_tags("Daytime, clear")["day"]
    assert cosine_warmup_lr(0, 100, 10, 1.0, 0.0) == 0.1
    assert cosine_warmup_lr(99, 100, 10, 1.0, 0.0) < 0.1


def test_loss_pos_weight_and_focal_change_the_value():
    """Vehicle pos_weight raises the loss; focal is a different finite value.

    Logits and target are (1, 2, 4, 4). One vehicle cell is positive. A
    pos_weight of 5 must exceed pos_weight 1, and enabling focal must change
    the scalar.
    """
    logits = torch.zeros(1, 2, 4, 4)
    target = torch.zeros(1, 2, 4, 4)
    target[:, 0, 0, 0] = 1.0
    plain = BEVLoss(pos_weight_vehicle=1.0, focal=False)
    heavy = BEVLoss(pos_weight_vehicle=5.0, focal=False)
    focal = BEVLoss(pos_weight_vehicle=5.0, focal=True, focal_gamma=2.0)
    assert float(heavy(logits, target)) > float(plain(logits, target))
    assert float(focal(logits, target)) != float(heavy(logits, target))
    assert torch.isfinite(focal(logits, target))


def test_front_models_match_the_grid_and_train_a_step():
    """IPM and view-transform forwards emit (2, 2, 200, 200) and backprop into the decoder.

    Images are (2, 1, 3, 64, 176): batch, one front camera, RGB. Intrinsics
    are (2, 1, 3, 3) and extrinsics (2, 1, 4, 4). Both variants must produce
    a decoder gradient.
    """
    torch.manual_seed(0)
    for variant in ("ipm", "view_transform"):
        model = FrontBaseline(
            variant=variant,
            backbone="tiny",
            pretrained=False,
            channels=16,
            image_hw=(64, 176),
        )
        model.train()
        images = torch.randn(2, 1, 3, 64, 176)
        intrinsics = torch.zeros(2, 1, 3, 3)
        intrinsics[:, :, 0, 0] = 80
        intrinsics[:, :, 1, 1] = 80
        intrinsics[:, :, 0, 2] = 88
        intrinsics[:, :, 1, 2] = 32
        intrinsics[:, :, 2, 2] = 1
        extrinsics = _front_pose().view(1, 1, 4, 4).expand(2, 1, 4, 4).contiguous()
        logits = model(images, intrinsics, extrinsics)
        assert logits.shape == (2, 2, 200, 200)
        logits.sum().backward()
        assert model.decoder.net[-1].weight.grad is not None
        model.zero_grad(set_to_none=True)


def test_backbone_batchnorm_is_frozen_and_decoder_is_groupnorm():
    """ResNet-18 BatchNorm stays in eval with frozen affine; the decoder uses GroupNorm.

    Batch size 2 made BN stats noisy and eval IoU collapsed. Frozen backbone
    BN plus GroupNorm is the fix. Train and eval logits must match, and
    running_mean must not move. The tiny view-transform decoder and view map
    must not contain BatchNorm2d.
    """
    pytest = __import__("pytest")
    pytest.importorskip("torchvision")
    model = FrontBaseline(
        variant="ipm",
        backbone="resnet18",
        pretrained=False,
        channels=8,
        image_hw=(64, 176),
        ipm="backward",
    )
    model.train()
    batch_norms = [module for module in model.encoder.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    assert batch_norms
    assert all(not module.training for module in batch_norms)
    assert all(module.weight is not None and not module.weight.requires_grad for module in batch_norms)
    assert all(module.bias is not None and not module.bias.requires_grad for module in batch_norms)
    running = batch_norms[0].running_mean.detach().clone()
    images = torch.randn(2, 1, 3, 64, 176)
    intrinsics = torch.zeros(2, 1, 3, 3)
    intrinsics[:, :, 0, 0] = 80
    intrinsics[:, :, 1, 1] = 80
    intrinsics[:, :, 0, 2] = 88
    intrinsics[:, :, 1, 2] = 32
    intrinsics[:, :, 2, 2] = 1
    extrinsics = _front_pose().view(1, 1, 4, 4).expand(2, 1, 4, 4).contiguous()
    train_logits = model(images, intrinsics, extrinsics)
    assert torch.equal(batch_norms[0].running_mean, running)
    model.eval()
    eval_logits = model(images, intrinsics, extrinsics)
    torch.testing.assert_close(train_logits, eval_logits)
    view = FrontBaseline(
        variant="view_transform",
        backbone="tiny",
        pretrained=False,
        channels=16,
        image_hw=(64, 176),
    )
    assert any(isinstance(module, torch.nn.GroupNorm) for module in view.decoder.modules())
    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in view.decoder.modules())
    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in view.view.modules())


def test_resnet18_and_efficientnet_stride_without_downloading_weights():
    """Untrained ResNet-18 and EfficientNet-B0 emit stride-8 maps for 128×352 inputs.

    pretrained=False so the test does not need the ImageNet cache. Feature
    height and width must be 128/stride and 352/stride, and stride is 8.
    """
    pytest = __import__("pytest")
    pytest.importorskip("torchvision")
    from models.encoder import Encoder

    for name in ("resnet18", "efficientnet_b0"):
        encoder = Encoder(name, out_channels=8, pretrained=False)
        features = encoder(torch.zeros(1, 3, 128, 352))
        assert features.shape[-2] == 128 // encoder.stride
        assert features.shape[-1] == 352 // encoder.stride
        assert encoder.stride == 8


def test_phase2_config_is_front_only_and_debug_stays_six_cameras():
    """Phase 2 trainval is CAM_FRONT, backward IPM, batch 16, 35180 steps; debug stays six cameras.

    IPM and view share labels, BEV bounds, and the cosine schedule: warmup
    500 to 2e-4, decay to 1e-6 at step 35180. Overfit configs keep 4 samples
    and disable save_epochs. The LR at the end of warmup equals base, the
    last step is min_lr, and the midpoint sits between floor and base.
    """
    phase2 = load_config(ROOT / "configs" / "phase2_front.yaml")
    view = load_config(ROOT / "configs" / "phase2_view.yaml")
    debug = load_config(ROOT / "configs" / "debug.yaml")
    assert phase2["data"]["cameras"] == ["CAM_FRONT"]
    assert phase2["model"]["kind"] == "ipm"
    assert view["model"]["kind"] == "view_transform"
    assert phase2["labels"]["categories"] == view["labels"]["categories"]
    assert phase2["bev"] == view["bev"]
    assert len(debug["data"]["cameras"]) == 6
    assert debug["labels"]["min_visibility"] == 2
    overfit = load_config(ROOT / "configs" / "phase2_overfit.yaml")
    overfit_view = load_config(ROOT / "configs" / "phase2_overfit_view.yaml")
    assert overfit["model"]["kind"] == "ipm"
    assert phase2["model"]["ipm"] == overfit["model"]["ipm"] == "backward"
    assert overfit_view["model"]["kind"] == "view_transform"
    assert overfit["data"]["max_samples"] == overfit_view["data"]["max_samples"] == 4
    assert overfit["train"]["epochs"] == overfit_view["train"]["epochs"] == 1000
    assert overfit["train"]["save_epochs"] is False
    assert overfit_view["train"]["save_epochs"] is False
    assert phase2["train"]["batch_size"] == view["train"]["batch_size"] == 16
    assert phase2["train"]["steps"] == view["train"]["steps"] == 35180
    assert phase2["train"]["epochs"] == view["train"]["epochs"] == 20
    assert phase2["train"]["lr"] == view["train"]["lr"] == 0.0002
    assert phase2["train"]["min_lr"] == view["train"]["min_lr"] == 0.000001
    assert phase2["train"]["warmup_steps"] == view["train"]["warmup_steps"] == 500
    assert phase2["data"]["num_workers"] == view["data"]["num_workers"] == 6
    total = int(phase2["train"]["steps"])
    warmup = int(phase2["train"]["warmup_steps"])
    base = float(phase2["train"]["lr"])
    floor = float(phase2["train"]["min_lr"])
    assert cosine_warmup_lr(499, total, warmup, base, floor) == base
    end = cosine_warmup_lr(total - 1, total, warmup, base, floor)
    assert abs(end - floor) < 1e-9
    middle = cosine_warmup_lr(warmup + (total - warmup) // 2, total, warmup, base, floor)
    assert floor < middle < base


def test_cache_roundtrip_refuses_a_different_spec(tmp_path):
    """A saved (2, 200, 200) target reloads, and a cache with another min_visibility is refused.

    Args:
        tmp_path: Temporary cache root.
    """
    target = np.zeros((2, 200, 200), dtype=np.float32)
    target[0, 10, 10] = 1
    spec = label_spec("v1.0-mini", "train", BOUNDS, BOUNDS, ("vehicle.car",), 2)
    write_meta(str(tmp_path), spec)
    save_target(str(tmp_path), "v1.0-mini", "train", "tok", target)
    loaded = load_target(str(tmp_path), "v1.0-mini", "train", "tok")
    assert loaded.shape == (2, 200, 200)
    assert loaded[0, 10, 10] == 1.0
    assert_meta(str(tmp_path), spec)
    other = dict(spec)
    other["min_visibility"] = 1
    try:
        assert_meta(str(tmp_path), other)
    except RuntimeError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("mismatched cache spec was accepted")


def test_results_table_appends_a_row(tmp_path):
    """write_results appends one markdown row with commit prefix, seed, and night IoU.

    The payload is a synthetic eval JSON. The repo results.md must still
    contain the shared HEADER so Phase 2 and Phase 3 rows stay aligned.

    Args:
        tmp_path: Directory that receives the JSON snapshot and results.md.
    """
    payload = {
        "when": "2026-12-14 21:00:00 EST",
        "run": "phase2-ipm",
        "model": "ipm",
        "split": "v1.0-mini/val",
        "iou_0.5": {"vehicle": 0.2, "drivable": 0.5},
        "iou_visible_0.5": {"vehicle": 0.4, "drivable": 0.7},
        "best_threshold": {
            "vehicle": {"threshold": 0.4, "iou": 0.22},
            "drivable": {"threshold": 0.5, "iou": 0.5},
        },
        "distance_iou_0.5": {
            "0-20": {"vehicle": 0.3, "drivable": 0.6},
            "20-35": {"vehicle": 0.2, "drivable": 0.4},
            "35-50": {"vehicle": 0.1, "drivable": 0.2},
        },
        "condition_iou_0.5": {
            "day": {"vehicle": 0.21, "drivable": 0.51, "samples": 3},
            "night": {"vehicle": 0.11, "drivable": 0.22, "samples": 1},
            "rain": {"vehicle": 0.05, "drivable": 0.12, "samples": 1},
        },
        "commit": "abc123def4567890",
        "seed": 42,
    }
    json_path, table = write_results(tmp_path, payload)
    assert json_path.is_file()
    text = table.read_text()
    assert "phase2-ipm" in text
    assert "0.4000" in text
    assert "0.1100" in text
    assert "abc123def456" in text
    assert "| 42 |" in text
    assert text.count("phase2-ipm") == 1
    assert HEADER in (ROOT / "results" / "results.md").read_text()


def test_dummy_front_step_runs(tmp_path):
    """One dummy Phase 2 train step and a dummy eval both exit 0.

    CHECKPOINT_DIR is redirected so the test does not write under /scratch.

    Args:
        tmp_path: Checkpoint directory for the dummy train process.
    """
    env = os.environ.copy()
    env["CHECKPOINT_DIR"] = str(tmp_path)
    subprocess.check_call(
        [
            sys.executable,
            "train.py",
            "--config",
            "configs/phase2_debug.yaml",
            "--dummy",
            "--steps",
            "1",
            "--no-resume",
        ],
        cwd=ROOT,
        env=env,
    )
    subprocess.check_call(
        [sys.executable, "eval.py", "--config", "configs/phase2_debug.yaml", "--dummy"],
        cwd=ROOT,
        env=env,
    )
