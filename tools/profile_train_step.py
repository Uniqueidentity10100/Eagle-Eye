"""Time one LSS training step. Does not train a run and does not write checkpoints.

Batches are preloaded so DataLoader time is excluded. The timed step matches
training: bf16 autocast on CUDA, the same BEV loss, gradient clip, and AdamW.
Warmup steps run before the clock starts. torch.profiler then reports the
top CUDA and CPU ops. A static scan flags host syncs in the training path,
including the per-step IoU and visible-mask work in train.py.

    python tools/profile_train_step.py --config configs/phase4_lss.yaml
    python tools/profile_train_step.py --dummy --device cpu --batch-size 1 --image-size 32 64
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.cache import label_spec, manifest_status
from data.dataset import build_dataloader
from data.geometry import grid_size
from models.lss import LiftSplatShoot, build_model
from models.speedups import apply_channels_last, maybe_compile, speedup_flags
from models.splat import SPLAT_METHODS
from train import autocast, make_scaler
from utils.config import load_config
from utils.loss import BEVLoss
from utils.metrics import binary_counts, iou_from_counts
from utils.seed import set_seed
from utils.synthetic import synthetic_batch
from utils.visibility import frustum_mask, surround_mask

STAGE_NAMES = (
    "encoder",
    "lift",
    "frustum",
    "splat",
    "bev_head",
    "loss",
    "backward",
    "optimizer",
)

STATIC_FILES = (
    "train.py",
    "models/lss.py",
    "models/splat.py",
    "models/lift.py",
    "models/encoder.py",
    "models/bev_head.py",
    "utils/loss.py",
    "utils/metrics.py",
    "utils/visibility.py",
)

STATIC_PATTERNS = (
    (r"\.item\(", ".item() forces a GPU-CPU sync"),
    (r"float\((loss|scores|iou|visible_scores|current_lr)", "float() on a tensor calls .item() and syncs"),
    (r"\.cpu\(", ".cpu() copies to host and syncs"),
    (r"\.numpy\(", ".numpy() requires a host tensor"),
    (r"torch\.isfinite\(", "isfinite on a CUDA tensor syncs when used as a Python bool"),
    (r"nonzero", "nonzero output size is data-dependent and can sync"),
    (r"argsort|torch\.sort|\.sort\(", "sort stays on device unless the ranks were moved to the host"),
    (r"detach\(\)\.cpu\(\)|cpu\(\)\.numpy\(", "explicit host copy"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile one LSS training step")
    parser.add_argument("--config", default=None, help="YAML config. Default: phase4 if that cache exists, else phase3")
    parser.add_argument("--dummy", action="store_true", help="Synthetic batch; no nuScenes files")
    parser.add_argument("--device", default=None, help="cuda or cpu. Default: cuda if available")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=None, metavar=("H", "W"))
    parser.add_argument("--steps", type=int, default=8, help="Timed steps after warmup")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--preload", type=int, default=4, help="Real batches to preload")
    parser.add_argument("--root", default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0, help="Workers used only while preloading")
    parser.add_argument("--speedups", action="store_true", help="Benchmark opt-in candidates on the same batch")
    parser.add_argument("--no-profiler", action="store_true", help="Skip torch.profiler")
    parser.add_argument("--tiny", action="store_true", help="Force the tiny backbone, for a fast CPU smoke")
    return parser.parse_args()


def choose_config(requested: str | None) -> tuple[Path, str]:
    if requested:
        return Path(requested), f"explicit --config {requested}"
    phase4 = ROOT / "configs" / "phase4_lss.yaml"
    phase3 = ROOT / "configs" / "phase3_lss.yaml"
    cfg4 = load_config(phase4)
    cache_dir = (cfg4.get("labels") or {}).get("cache_dir")
    if cache_dir and Path(cache_dir).is_dir():
        labels = cfg4.get("labels") or {}
        categories = tuple(labels.get("categories") or ())
        specs = {}
        try:
            for split in ("train", "val"):
                specs[split] = label_spec(
                    cfg4["data"]["version"],
                    split,
                    cfg4["bev"]["x_bound"],
                    cfg4["bev"]["y_bound"],
                    categories,
                    int(labels["min_visibility"]),
                    raster=None if labels.get("raster") in (None, "round") else str(labels["raster"]),
                )
            code, message = manifest_status(cache_dir, cfg4["data"]["version"], specs)
        except Exception as exc:
            return phase3, f"phase4 cache check failed ({exc}); using configs/phase3_lss.yaml"
        if code == 0:
            return phase4, "Phase 4 cell-center cache is complete; using configs/phase4_lss.yaml"
        return phase3, f"Phase 4 cache is absent or incomplete ({message}); using configs/phase3_lss.yaml"
    return phase3, "Phase 4 cache directory is absent; using configs/phase3_lss.yaml"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def elapsed_ms(device: torch.device, started: float) -> float:
    sync(device)
    return (time.perf_counter() - started) * 1000.0


class GpuSampler:
    def __init__(self) -> None:
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                raw = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                )
            except (FileNotFoundError, subprocess.SubprocessError, OSError):
                return
            line = raw.strip().splitlines()[0]
            parts = [item.strip() for item in line.split(",")]
            if len(parts) >= 3:
                self.samples.append((float(parts[0]), float(parts[1]), float(parts[2])))
            self._stop.wait(0.05)


def inspect_static_offenders() -> list[str]:
    findings = []
    for relative in STATIC_FILES:
        path = ROOT / relative
        text = path.read_text()
        for line_number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pattern, reason in STATIC_PATTERNS:
                if re.search(pattern, line):
                    findings.append(f"{relative}:{line_number}: {reason}: {stripped}")
                    break
    return findings


def prepare_cfg(args: argparse.Namespace) -> tuple[dict, str]:
    config_path, reason = choose_config(args.config)
    if args.dummy and args.config is None:
        config_path = ROOT / "configs" / "debug.yaml"
        reason = "dummy CPU/GPU smoke uses configs/debug.yaml"
    cfg = load_config(config_path)
    cfg.setdefault("model", {})
    if args.root:
        cfg["data"]["root"] = args.root
    if args.version:
        cfg["data"]["version"] = args.version
    if args.cache_dir:
        cfg["labels"]["cache_dir"] = args.cache_dir
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.image_size:
        cfg["data"]["image_size"] = [int(args.image_size[0]), int(args.image_size[1])]
    if args.max_samples:
        cfg["data"]["max_samples"] = args.max_samples
    if args.tiny or args.dummy:
        cfg["model"]["backbone"] = "tiny" if args.tiny or args.device == "cpu" or not torch.cuda.is_available() else cfg["model"].get("backbone", "tiny")
        if args.dummy:
            cfg["model"]["pretrained"] = False
            if args.tiny or (args.device == "cpu") or not torch.cuda.is_available():
                cfg["model"]["backbone"] = "tiny"
                cfg["model"]["channels"] = min(int(cfg["model"].get("channels", 16)), 16)
                cfg["model"]["context_channels"] = cfg["model"]["channels"]
    cfg["_config_path"] = str(config_path)
    cfg["_config_reason"] = reason
    return cfg, reason


def preload_batches(cfg: dict, args: argparse.Namespace, device: torch.device) -> list[tuple]:
    if args.dummy:
        batches = []
        for _ in range(max(1, args.preload)):
            images, intrinsics, extrinsics, target = synthetic_batch(cfg, torch.device("cpu"))
            batches.append((images, intrinsics, extrinsics, target))
        return batches
    cfg = dict(cfg)
    cfg["data"] = dict(cfg["data"])
    cfg["data"]["num_workers"] = int(args.workers)
    loader = build_dataloader(cfg, "train", shuffle=False)
    batches = []
    for batch in loader:
        batches.append(
            (
                batch["images"].cpu(),
                batch["intrinsics"].cpu(),
                batch["extrinsics"].cpu(),
                batch["target"].cpu(),
            )
        )
        if len(batches) >= max(1, args.preload):
            break
    if not batches:
        raise RuntimeError("no training batches were loaded")
    del loader
    return batches


def build_train_objects(cfg: dict, device: torch.device):
    model = build_model(cfg).to(device)
    flags = speedup_flags(cfg)
    if flags["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
        if hasattr(model, "channels_last"):
            model.channels_last = True
    model = maybe_compile(model, flags["compile"])
    weight_decay = float(cfg["train"].get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=weight_decay)
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg["train"].get("amp_dtype", "bf16")) == "bf16" else None
    scaler = make_scaler(False if amp_dtype is torch.bfloat16 else amp)
    criterion = BEVLoss(
        pos_weight_vehicle=float(cfg["train"].get("pos_weight_vehicle", 5.0)),
        vehicle_weight=float(cfg["train"].get("vehicle_loss_weight", 1.0)),
        drivable_weight=float(cfg["train"].get("drivable_loss_weight", 1.0)),
        focal=bool(cfg["train"].get("focal", False)),
        focal_gamma=float(cfg["train"].get("focal_gamma", 2.0)),
    ).to(device)
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    return model, optimizer, scaler, criterion, grad_clip, amp, amp_dtype


def to_device(batch, device: torch.device):
    images, intrinsics, extrinsics, target = batch
    return (
        images.to(device, non_blocking=True),
        intrinsics.to(device, non_blocking=True),
        extrinsics.to(device, non_blocking=True),
        target.to(device, non_blocking=True),
    )


def staged_step(model, optimizer, scaler, criterion, grad_clip, batch, device, amp, amp_dtype) -> dict:
    """One training step with per-stage CUDA/CPU timing. Matches train.run_step."""
    images, intrinsics, extrinsics, target = to_device(batch, device)
    timings = {}
    optimizer.zero_grad(set_to_none=True)
    raw = model.module if hasattr(model, "module") else model
    # torch.compile wraps the module; staged timing needs the eager LSS object.
    eager = raw
    if not isinstance(eager, LiftSplatShoot) and hasattr(eager, "_orig_mod"):
        eager = eager._orig_mod

    sync(device)
    started = time.perf_counter()
    with autocast(amp, amp_dtype):
        if isinstance(eager, LiftSplatShoot):
            batch_n, cameras, channels, height, width = images.shape
            flat = images.reshape(batch_n * cameras, channels, height, width)
            if eager.channels_last:
                flat = flat.contiguous(memory_format=torch.channels_last)
            features = eager.backbone(flat)
            timings["encoder"] = elapsed_ms(device, started)

            started = time.perf_counter()
            lifted = eager.lift(features)
            _, context, bins, feat_h, feat_w = lifted.shape
            lifted = lifted.view(batch_n, cameras, context, bins, feat_h, feat_w)
            timings["lift"] = elapsed_ms(device, started)

            started = time.perf_counter()
            points = eager.splat._cached_pixel_grid((feat_h, feat_w), (height, width), features.device)
            from models.splat import frustum_points

            geom = frustum_points(
                intrinsics,
                extrinsics,
                eager.depth_bins,
                (feat_h, feat_w),
                (height, width),
                pixel_grid=points,
            )
            timings["frustum"] = elapsed_ms(device, started)

            started = time.perf_counter()
            from models.splat import splat_to_bev

            bev = splat_to_bev(lifted, geom, eager.splat.x_bound, eager.splat.y_bound, method=eager.splat.method)
            timings["splat"] = elapsed_ms(device, started)

            started = time.perf_counter()
            if eager.channels_last:
                bev = bev.contiguous(memory_format=torch.channels_last)
            logits = eager.head(bev)
            timings["bev_head"] = elapsed_ms(device, started)
        else:
            logits = model(images, intrinsics, extrinsics)
            total_forward = elapsed_ms(device, started)
            for name in ("encoder", "lift", "frustum", "splat", "bev_head"):
                timings[name] = float("nan")
            timings["forward"] = total_forward

        started = time.perf_counter()
        loss = criterion(logits, target)
        timings["loss"] = elapsed_ms(device, started)

    started = time.perf_counter()
    scaler.scale(loss).backward()
    timings["backward"] = elapsed_ms(device, started)

    started = time.perf_counter()
    if grad_clip is not None and grad_clip > 0:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    timings["optimizer"] = elapsed_ms(device, started)
    timings["loss_value"] = float(loss.detach())
    return timings, logits.detach(), images, target


def full_step(model, optimizer, scaler, criterion, grad_clip, batch, device, amp, amp_dtype):
    images, intrinsics, extrinsics, target = to_device(batch, device)
    optimizer.zero_grad(set_to_none=True)
    with autocast(amp, amp_dtype):
        logits = model(images, intrinsics, extrinsics)
        loss = criterion(logits, target)
    scaler.scale(loss).backward()
    if grad_clip is not None and grad_clip > 0:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), logits.detach(), images, target


def logging_work(cfg, logits, target, images, intrinsics, extrinsics, device) -> dict:
    """The per-step IoU and visible-mask work train.py does after the optimizer."""
    sync(device)
    started = time.perf_counter()
    loss_host = float(logits.new_zeros(()))  # placeholder, overwritten below
    del loss_host
    scores = iou_from_counts(*binary_counts(logits, target))
    vehicle = float(scores[0])
    drivable = float(scores[1])
    image_hw = (int(images.shape[-2]), int(images.shape[-1]))
    if images.shape[1] == 1:
        visible = frustum_mask(intrinsics[:, 0], extrinsics[:, 0], image_hw, cfg["bev"]["x_bound"], cfg["bev"]["y_bound"])
    else:
        visible = surround_mask(intrinsics, extrinsics, image_hw, cfg["bev"]["x_bound"], cfg["bev"]["y_bound"])
    visible_scores = iou_from_counts(*binary_counts(logits, target, mask=visible))
    visible_v = float(visible_scores[0])
    visible_d = float(visible_scores[1])
    finite = bool(torch.isfinite(logits).all())
    ms = elapsed_ms(device, started)
    return {
        "logging_ms": ms,
        "vehicle_iou": vehicle,
        "drivable_iou": drivable,
        "vehicle_iou_visible": visible_v,
        "drivable_iou_visible": visible_d,
        "finite": finite,
    }


def mean_stage(rows: list[dict], key: str) -> float:
    values = [row[key] for row in rows if key in row and row[key] == row[key]]
    if not values:
        return float("nan")
    return sum(values) / len(values)


def run_profiler(model, optimizer, scaler, criterion, grad_clip, batch, device, amp, amp_dtype) -> None:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
    with torch.profiler.profile(activities=activities, record_shapes=False, with_stack=False) as prof:
        full_step(model, optimizer, scaler, criterion, grad_clip, batch, device, amp, amp_dtype)
        sync(device)
    print("profiler top ops by", sort_key)
    print(prof.key_averages().table(sort_by=sort_key, row_limit=12))
    print("profiler top ops by cpu_time_total")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))
    sync_events = []
    for event in prof.events():
        name = str(event.name).lower()
        if "sync" in name or "memcpy" in name or "item" in name:
            sync_events.append(event.name)
    if sync_events:
        unique = sorted(set(sync_events))
        print("profiler sync or memcpy events:", ", ".join(unique[:20]))
    else:
        print("profiler sync or memcpy events: none named in the captured step")


def clone_cfg(cfg: dict, **model_updates) -> dict:
    copied = yaml.safe_load(yaml.safe_dump({key: value for key, value in cfg.items() if not str(key).startswith("_")}))
    copied["model"] = dict(copied.get("model") or {})
    copied["train"] = dict(copied.get("train") or {})
    for key, value in model_updates.items():
        if key in ("channels_last", "compile"):
            copied["train"][key] = value
            copied["model"][key] = value
        else:
            copied["model"][key] = value
    return copied


def output_agreement(baseline: torch.Tensor, candidate: torch.Tensor) -> tuple[float, float]:
    delta = (baseline.float() - candidate.float()).abs()
    return float(delta.max()), float(delta.mean())


def _flat_grads(model: torch.nn.Module) -> torch.Tensor:
    pieces = []
    for param in model.parameters():
        if param.grad is None:
            pieces.append(torch.zeros(param.numel(), device=param.device, dtype=torch.float32))
        else:
            pieces.append(param.grad.detach().float().reshape(-1))
    if not pieces:
        return torch.zeros(1)
    return torch.cat(pieces)


def measure_default_noise_floor(cfg, batch, device, amp, amp_dtype) -> dict:
    """Default forward/backward twice on the same batch. CUDA scatter_add is noisy."""
    images, intrinsics, extrinsics, target = to_device(batch, device)
    set_seed(int(cfg["seed"]))
    model = build_model(clone_cfg(cfg)).to(device)
    criterion = BEVLoss(
        pos_weight_vehicle=float(cfg["train"].get("pos_weight_vehicle", 5.0)),
        vehicle_weight=float(cfg["train"].get("vehicle_loss_weight", 1.0)),
        drivable_weight=float(cfg["train"].get("drivable_loss_weight", 1.0)),
    ).to(device)

    def one_pass():
        model.train()
        model.zero_grad(set_to_none=True)
        with autocast(amp, amp_dtype):
            logits = model(images, intrinsics, extrinsics)
            loss = criterion(logits, target)
        loss.backward()
        return logits.detach().float(), _flat_grads(model), float(loss.detach())

    logits_a, grads_a, loss_a = one_pass()
    logits_b, grads_b, loss_b = one_pass()
    out_max, out_mean = output_agreement(logits_a, logits_b)
    grad_max, grad_mean = output_agreement(grads_a, grads_b)
    floor = {
        "output_max_abs": out_max,
        "output_mean_abs": out_mean,
        "grad_max_abs": grad_max,
        "grad_mean_abs": grad_mean,
        "loss_abs": abs(loss_a - loss_b),
    }
    print(
        "default vs default noise floor "
        f"output_max_abs {out_max:.6g} output_mean_abs {out_mean:.6g} "
        f"grad_max_abs {grad_max:.6g} grad_mean_abs {grad_mean:.6g} "
        f"loss_abs {floor['loss_abs']:.6g}"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return floor


def agreement_limit(floor_max: float, multiple: float = 5.0, abs_min: float = 1e-5) -> float:
    return max(multiple * float(floor_max), abs_min)


def benchmark_speedups(cfg, batch, device, amp, amp_dtype, warmup: int, steps: int) -> None:
    print("speedup candidates on the same preloaded batch; judged against the default noise floor")
    floor = measure_default_noise_floor(cfg, batch, device, amp, amp_dtype)
    output_tol = agreement_limit(floor["output_max_abs"])
    print(f"agreement limit output_max_abs {output_tol:.6g} (5x floor, min 1e-5)")
    images, intrinsics, extrinsics, target = to_device(batch, device)
    base_cfg = clone_cfg(cfg)
    set_seed(int(cfg["seed"]))
    baseline_model = build_model(base_cfg).to(device)
    baseline_model.eval()
    with torch.no_grad():
        with autocast(amp, amp_dtype):
            baseline = baseline_model(images, intrinsics, extrinsics).float()
    candidates = [
        ("index_add", {"splat": "index_add"}),
        ("cache_frustum_grid", {"cache_frustum_grid": True}),
        ("fused_lift", {"fused_lift": True}),
        ("channels_last", {"channels_last": True}),
        ("compile", {"compile": True}),
    ]
    for name, updates in candidates:
        trial_cfg = clone_cfg(cfg, **updates)
        set_seed(int(cfg["seed"]))
        model = None
        optimizer = None
        try:
            model = build_model(trial_cfg).to(device)
            eager = model
            copy_baseline_weights(eager, baseline_model)
            flags = speedup_flags(trial_cfg)
            if flags["channels_last"]:
                model, _images = apply_channels_last(model, images)
                if hasattr(model, "channels_last"):
                    model.channels_last = True
            model = maybe_compile(model, flags["compile"])
            model.eval()
            with torch.no_grad():
                with autocast(amp, amp_dtype):
                    trial_images = images
                    if flags["channels_last"] and images.ndim == 5:
                        _model, trial_images = apply_channels_last(model, images)
                    logits = model(trial_images, intrinsics, extrinsics).float()
            max_abs, mean_abs = output_agreement(baseline, logits)
            # Time a few eager forwards, data excluded.
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]))
            scaler = make_scaler(False)
            criterion = BEVLoss().to(device)
            for _ in range(max(1, warmup)):
                full_step(model, optimizer, scaler, criterion, 1.0, batch, device, amp, amp_dtype)
            sync(device)
            started = time.perf_counter()
            for _ in range(max(1, steps)):
                full_step(model, optimizer, scaler, criterion, 1.0, batch, device, amp, amp_dtype)
            step_ms = elapsed_ms(device, started) / max(1, steps)
            print(
                f"speedup {name} max_abs {max_abs:.6g} mean_abs {mean_abs:.6g} "
                f"step_ms {step_ms:.3f} agree {max_abs <= output_tol} limit {output_tol:.6g}"
            )
        except Exception as exc:
            print(f"speedup {name} failed: {type(exc).__name__}: {exc}")
        finally:
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()


def copy_baseline_weights(target: torch.nn.Module, source: torch.nn.Module) -> None:
    source_state = source.state_dict()
    target_state = target.state_dict()
    matched = {key: source_state[key] for key in target_state if key in source_state and target_state[key].shape == source_state[key].shape}
    target.load_state_dict(matched, strict=False)


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.warmup < 0:
        raise ValueError("steps must be positive and warmup cannot be negative")
    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    cfg, reason = prepare_cfg(args)
    set_seed(int(cfg["seed"]))
    print(f"config {cfg['_config_path']} ({reason})")
    print(
        f"device {device} cuda {torch.cuda.is_available()} dummy {args.dummy} "
        f"batch {cfg['train']['batch_size']} image {cfg['data']['image_size']} "
        f"backbone {cfg['model'].get('backbone')} workers_preload {args.workers}"
    )
    print("checkpoint writes disabled; this process does not touch a run directory")
    if device.type == "cuda" and hasattr(torch.cuda, "set_sync_debug_mode"):
        torch.cuda.set_sync_debug_mode("warn")
        print("cuda sync debug mode warn")
    else:
        print("cuda sync debug mode unavailable on this device")

    batches = preload_batches(cfg, args, device)
    print(f"preloaded {len(batches)} batch(es); data loading is excluded from the timed step")
    model, optimizer, scaler, criterion, grad_clip, amp, amp_dtype = build_train_objects(cfg, device)
    model.train()
    print(f"amp {amp} amp_dtype {amp_dtype} grad_clip {grad_clip} optimizer AdamW")

    batch_cycle = 0
    for _ in range(args.warmup):
        full_step(model, optimizer, scaler, criterion, grad_clip, batches[batch_cycle % len(batches)], device, amp, amp_dtype)
        batch_cycle += 1
    sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    sampler = GpuSampler()
    if device.type == "cuda":
        sampler.start()

    stage_rows = []
    full_times = []
    last = None
    for step in range(args.steps):
        batch = batches[batch_cycle % len(batches)]
        batch_cycle += 1
        sync(device)
        started = time.perf_counter()
        timings, logits, images, target = staged_step(
            model, optimizer, scaler, criterion, grad_clip, batch, device, amp, amp_dtype
        )
        step_ms = elapsed_ms(device, started)
        full_times.append(step_ms)
        stage_rows.append(timings)
        last = (batch, logits, images, target)
        print(f"timed step {step} full_ms {step_ms:.3f} loss {timings['loss_value']:.6f}")

    sampler.stop()
    print("stage mean ms")
    for name in STAGE_NAMES:
        print(f"  {name} {mean_stage(stage_rows, name):.3f}")
    print(f"full step mean ms {sum(full_times) / len(full_times):.3f}")

    if last is not None:
        batch, logits, images, target = last
        _images, intrinsics, extrinsics, _target = to_device(batch, device)
        log_stats = logging_work(cfg, logits, target.to(device), images, intrinsics, extrinsics, device)
        print(
            f"logging_iou_ms {log_stats['logging_ms']:.3f} "
            f"vehicle {log_stats['vehicle_iou']:.4f} drivable {log_stats['drivable_iou']:.4f} "
            f"visible_v {log_stats['vehicle_iou_visible']:.4f} visible_d {log_stats['drivable_iou_visible']:.4f}"
        )

    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        print(f"cuda max_memory_allocated_mb {allocated:.1f} max_memory_reserved_mb {reserved:.1f}")
        if sampler.samples:
            util = [row[0] for row in sampler.samples]
            mem_util = [row[1] for row in sampler.samples]
            mem_used = [row[2] for row in sampler.samples]
            print(
                f"nvidia-smi samples {len(sampler.samples)} "
                f"gpu_util_mean {sum(util) / len(util):.1f} gpu_util_max {max(util):.1f} "
                f"mem_util_mean {sum(mem_util) / len(mem_util):.1f} "
                f"mem_used_mb_mean {sum(mem_used) / len(mem_used):.1f} mem_used_mb_max {max(mem_used):.1f}"
            )
        else:
            print("nvidia-smi samples 0; sampler did not collect a row")
    else:
        print("gpu utilization skipped: CUDA is not available")
        print("cuda max_memory_allocated_mb n/a max_memory_reserved_mb n/a")

    if not args.no_profiler:
        run_profiler(model, optimizer, scaler, criterion, grad_clip, batches[0], device, amp, amp_dtype)

    print("static CPU/sync offenders in the training path")
    findings = inspect_static_offenders()
    if not findings:
        print("  none matched")
    for line in findings:
        print(" ", line)

    print("frustum cache note: pixel centers and depth bins can be reused.")
    print("intrinsics change every train sample because crop augmentation updates fx, fy, cx, cy.")
    print("extrinsics change every sample with ego pose. The unprojected frustum cannot be cached as a constant.")

    if args.speedups:
        # Rebuild a fresh model so the timed baseline is not mixed with candidate training.
        benchmark_speedups(cfg, batches[0], device, amp, amp_dtype, args.warmup, max(2, args.steps // 2))

    rows, cols = grid_size(cfg["bev"]["x_bound"], cfg["bev"]["y_bound"])
    print(f"done grid {rows}x{cols} splat_methods {','.join(SPLAT_METHODS)}")


if __name__ == "__main__":
    main()
