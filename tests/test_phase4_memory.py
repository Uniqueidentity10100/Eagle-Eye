"""Compact sample index, worker devkit release, and cgroup peak parsing."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.cache import sample_path, save_target, write_meta
from data.dataset import NuScenesBEVDataset, release_worker_devkit
from data.layout import CAMERAS
from utils.seed import set_seed

MINI_ROOT = Path("/Users/arunachalamthyagarajan/Desktop/Eagle Eye/nuscenes-data")


def _mini_available() -> bool:
    return (MINI_ROOT / "v1.0-mini").is_dir()


def _dataset(**overrides) -> NuScenesBEVDataset:
    if not _mini_available():
        pytest.skip("v1.0-mini is not on this machine")
    kwargs = dict(
        root=str(MINI_ROOT),
        version="v1.0-mini",
        split="val",
        cameras=CAMERAS,
        image_size=(128, 352),
        max_samples=2,
        raster="cell_center",
        vehicle_categories=("vehicle.car", "vehicle.truck", "vehicle.bus", "vehicle.trailer", "vehicle.construction"),
        min_visibility=2,
    )
    kwargs.update(overrides)
    return NuScenesBEVDataset(**kwargs)


def _assert_same_sample(left: dict, right: dict) -> None:
    for key in ("images", "intrinsics", "extrinsics", "target"):
        torch.testing.assert_close(left[key], right[key], rtol=0.0, atol=0.0)
    assert left["sample_token"] == right["sample_token"]
    assert left["scene_description"] == right["scene_description"]


def test_compact_index_keeps_order_paths_calibration_and_poses():
    dataset = _dataset()
    index = dataset.sample_index
    assert list(index.tokens) == dataset.tokens
    assert len(index) == len(dataset)
    assert index.cameras == dataset.cameras
    assert index.camera_intrinsics.shape == (len(dataset), 6, 3, 3)
    assert index.camera_ego_from_sensor.shape == (len(dataset), 6, 4, 4)
    assert index.camera_global_from_ego.shape == (len(dataset), 6, 4, 4)
    assert index.lidar_global_from_ego.shape == (len(dataset), 4, 4)
    for row, token in enumerate(dataset.tokens):
        sample = dataset.nusc.get("sample", token)
        scene = dataset.nusc.get("scene", sample["scene_token"])
        location = dataset.nusc.get("log", scene["log_token"])["location"]
        assert index.scene_descriptions[row] == scene["description"]
        assert index.locations[row] == location
        lidar_sd = dataset.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_pose = dataset.nusc.get("ego_pose", lidar_sd["ego_pose_token"])
        np.testing.assert_allclose(
            index.lidar_global_from_ego[row, :3, 3],
            np.asarray(lidar_pose["translation"], dtype=np.float64),
        )
        for camera_index, camera in enumerate(dataset.cameras):
            sample_data = dataset.nusc.get("sample_data", sample["data"][camera])
            calibrated = dataset.nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
            path = dataset.nusc.get_sample_data_path(sample_data["token"])
            assert index.image_paths[row][camera_index] == path
            assert Path(path).is_file()
            np.testing.assert_allclose(
                index.camera_intrinsics[row, camera_index],
                np.asarray(calibrated["camera_intrinsic"], dtype=np.float64),
            )
            np.testing.assert_allclose(
                index.camera_ego_from_sensor[row, camera_index, :3, 3],
                np.asarray(calibrated["translation"], dtype=np.float64),
            )


def test_compact_index_records_label_cache_paths(tmp_path):
    dataset = _dataset(cache_dir=str(tmp_path))
    for token, cache_path in zip(dataset.tokens, dataset.sample_index.cache_paths):
        assert cache_path == str(sample_path(str(tmp_path), "v1.0-mini", "val", token))


def test_fixed_batch_matches_the_devkit_path_on_mini():
    dataset = _dataset()
    set_seed(42)
    reference = dataset.getitem_from_devkit(0)
    set_seed(42)
    compact = dataset[0]
    _assert_same_sample(reference, compact)
    train = _dataset(split="train", augment={"enabled": True, "brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "crop_scale": [0.85, 1.0]})
    set_seed(7)
    reference_train = train.getitem_from_devkit(1)
    set_seed(7)
    compact_train = train[1]
    _assert_same_sample(reference_train, compact_train)


def test_worker_reads_the_index_without_the_devkit(tmp_path, monkeypatch):
    dataset = _dataset(cache_dir=str(tmp_path), require_cache=True)
    write_meta(str(tmp_path), dataset._spec())
    target, _description = dataset.compute_target(0)
    save_target(str(tmp_path), "v1.0-mini", "val", dataset.tokens[0], target)
    target, _description = dataset.compute_target(1)
    save_target(str(tmp_path), "v1.0-mini", "val", dataset.tokens[1], target)

    constructed = {"count": 0}
    import nuscenes.nuscenes as nuscenes_mod

    real_init = nuscenes_mod.NuScenes.__init__

    def wrapped(self, *args, **kwargs):
        constructed["count"] += 1
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(nuscenes_mod.NuScenes, "__init__", wrapped)
    payload = pickle.dumps(dataset)
    restored = pickle.loads(payload)
    assert restored.nusc is None
    assert constructed["count"] == 0
    sample = restored[0]
    assert sample["sample_token"] == dataset.tokens[0]
    assert sample["images"].shape[0] == 6

    dataset.release_devkit()
    assert dataset.nusc is None
    released = dataset[1]
    assert released["sample_token"] == dataset.tokens[1]

    class Holder:
        def __init__(self, inner):
            self.dataset = inner

    holder_dataset = _dataset(cache_dir=str(tmp_path), require_cache=True)
    monkeypatch.setattr(
        "data.dataset.torch.utils.data.get_worker_info",
        lambda: Holder(holder_dataset),
    )
    release_worker_devkit(0)
    assert holder_dataset.nusc is None
    worker_sample = holder_dataset[0]
    assert worker_sample["images"].shape == (6, 3, 128, 352)


def test_cgroup_peak_parser_prefers_memory_peak(tmp_path):
    peak = tmp_path / "peak"
    peak.mkdir()
    (peak / "memory.peak").write_text("123456789\n")
    (peak / "memory.max_usage_in_bytes").write_text("999\n")
    env = os.environ.copy()
    env["LSS_CGROUP_DIR"] = str(peak)
    result = subprocess.run(
        ["bash", "scripts/log_cgroup_memory.sh"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "cgroup memory.peak 123456789 bytes" in result.stdout
    assert "memory.max_usage_in_bytes" not in result.stdout.splitlines()[0]

    fallback = tmp_path / "v1"
    fallback.mkdir()
    (fallback / "memory.max_usage_in_bytes").write_text("4242\n")
    env["LSS_CGROUP_DIR"] = str(fallback)
    v1 = subprocess.run(
        ["bash", "scripts/log_cgroup_memory.sh"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "cgroup memory.max_usage_in_bytes 4242 bytes" in v1.stdout

    empty = tmp_path / "empty"
    empty.mkdir()
    env["LSS_CGROUP_DIR"] = str(empty)
    missing = subprocess.run(
        ["bash", "scripts/log_cgroup_memory.sh"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "neither memory.peak nor memory.max_usage_in_bytes is present" in missing.stdout


def test_phase4_chunk_script_logs_cgroup_peak_and_keeps_64g():
    script = (ROOT / "scripts" / "train_phase3.sbatch").read_text()
    assert "#SBATCH --mem=64G" in script
    assert "scripts/log_cgroup_memory.sh" in script
    logger = (ROOT / "scripts" / "log_cgroup_memory.sh").read_text()
    assert "memory.peak" in logger
    assert "memory.max_usage_in_bytes" in logger
    subprocess.check_call(["bash", "-n", "scripts/log_cgroup_memory.sh"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/train_phase3.sbatch"], cwd=ROOT)
