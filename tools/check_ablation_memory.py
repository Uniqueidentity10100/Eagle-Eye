"""Measure Phase 4 ablation memory and a short steady step at batch 16.

Does not train a run and does not write checkpoints. Peak memory and s/step
are measurements of this process. Parameter and frustum-point counts are
estimates from the config, labeled as estimates.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.lss import build_model, depth_bin_centers
from train import autocast, make_scaler, run_step
from utils.config import load_config
from utils.loss import BEVLoss
from utils.seed import set_seed
from utils.synthetic import synthetic_batch

CONFIGS = (
    ("reference", "configs/phase4_lss.yaml"),
    ("a1", "configs/phase4_resnet18_deep.yaml"),
    ("a2", "configs/phase4_efficientnet_deep.yaml"),
    ("b", "configs/phase4_depth_4_45.yaml"),
    ("c", "configs/phase4_depth_1_60.yaml"),
    ("d", "configs/phase4_image_128x352.yaml"),
)
H200_BYTES = 141 * 1024**3


def frustum_points_estimate(cfg: dict) -> int:
    height, width = (int(value) for value in cfg["data"]["image_size"])
    cameras = len(cfg["data"]["cameras"])
    bins = int(depth_bin_centers(cfg["bev"]["d_bound"]).numel())
    feat_h = height // 8
    feat_w = width // 8
    return cameras * bins * feat_h * feat_w


def measure_one(label: str, config_path: str, device: torch.device, warmup: int, steps: int) -> None:
    cfg = load_config(ROOT / config_path)
    set_seed(int(cfg["seed"]))
    model = build_model(cfg).to(device)
    params = sum(param.numel() for param in model.parameters())
    bins = int(depth_bin_centers(cfg["bev"]["d_bound"]).numel())
    points = frustum_points_estimate(cfg)
    print(
        f"estimate {label} params {params} depth_bins {bins} "
        f"frustum_points_per_sample {points} image {cfg['data']['image_size']}"
    )
    amp = device.type == "cuda" and bool(cfg["train"]["amp"])
    amp_dtype = torch.bfloat16 if amp and str(cfg["train"].get("amp_dtype", "bf16")) == "bf16" else None
    scaler = make_scaler(False if amp_dtype == torch.bfloat16 else amp)
    criterion = BEVLoss(
        pos_weight_vehicle=float(cfg["train"].get("pos_weight_vehicle", 5.0)),
        vehicle_weight=float(cfg["train"].get("vehicle_loss_weight", 1.0)),
        drivable_weight=float(cfg["train"].get("drivable_loss_weight", 1.0)),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]))
    batch = synthetic_batch(cfg, device)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    try:
        for _ in range(max(1, warmup)):
            run_step(model, optimizer, scaler, batch, device, amp, criterion, 1.0, amp_dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(max(1, steps)):
            run_step(model, optimizer, scaler, batch, device, amp, criterion, 1.0, amp_dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        step_s = elapsed / max(1, steps)
        if device.type == "cuda":
            allocated = int(torch.cuda.max_memory_allocated(device))
            reserved = int(torch.cuda.max_memory_reserved(device))
            total = int(torch.cuda.get_device_properties(device).total_memory)
            fits = reserved < total
            print(
                f"measure {label} peak_allocated_bytes {allocated} "
                f"peak_reserved_bytes {reserved} device_bytes {total} "
                f"s_per_step {step_s:.4f} fits {fits}"
            )
        else:
            print(
                f"measure {label} device cpu s_per_step {step_s:.4f} "
                "fits unknown (no H200 on this machine)"
            )
    except RuntimeError as exc:
        print(f"measure {label} failed: {type(exc).__name__}: {exc}")
        print(f"measure {label} fits False")
    finally:
        del model, optimizer, batch
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Phase 4 ablation memory at batch 16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--only", default="", help="Comma-separated labels: reference,a1,a2,b,c,d")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    wanted = {item.strip() for item in args.only.split(",") if item.strip()}
    print("H200 capacity used for the fit line is the visible device memory, not a guessed constant.")
    print(f"published H200 HBM3 size is {H200_BYTES} bytes; the fit check uses the device property.")
    for label, path in CONFIGS:
        if wanted and label not in wanted:
            continue
        measure_one(label, path, device, args.warmup, args.steps)


if __name__ == "__main__":
    main()
