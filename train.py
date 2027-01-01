"""Train Lift-Splat-Shoot, or run a short synthetic loop with --dummy.

Phase 1 owns the loop, the seed, AMP, and checkpoint resume. It does not
define later-phase experiment grids.

A checkpoint restores the model, optimizer, AMP scaler, step, cosine
schedule, and RNG. SIGTERM (the SLURM walltime signal) and SIGINT only set
a stop flag. The current iteration finishes, then the consistent state is
saved and the process exits 2, which is not a failed run: the next chunk
resumes. Reaching ``train.steps`` or the end of the epoch loop writes
``DONE`` and exits 0.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import build_dataloader
from data.geometry import grid_size
from models.lss import build_model
from models.speedups import maybe_compile, speedup_flags
from utils.bev_vis import prediction_panel
from utils.checkpoint import git_commit, prepare_checkpoint_dir, restore_checkpoint, save_checkpoint
from utils.config import load_config
from utils.loss import BEVLoss
from utils.metrics import binary_counts, iou_from_counts
from utils.schedule import cosine_warmup_lr
from utils.seed import set_seed
from utils.synthetic import synthetic_batch
from utils.visibility import frustum_mask, surround_mask

log = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the nuScenes LSS BEV model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dummy", action="store_true", help="Train on synthetic batches; no nuScenes files")
    parser.add_argument("--steps", type=int, default=1, help="Optimizer steps to run with --dummy")
    parser.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps in this process")
    parser.add_argument("--no-resume", action="store_true", help="Ignore last.pt in the checkpoint dir")
    return parser.parse_args()


def make_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast(enabled: bool, dtype: torch.dtype | None = None):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        kwargs = {"device_type": "cuda", "enabled": enabled}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return torch.amp.autocast(**kwargs)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype or torch.float16)


def maybe_wandb(cfg: dict, dummy: bool):
    if dummy or not cfg["wandb"]["enabled"]:
        return None
    from utils.wandb_net import ensure_wandb_mode

    note = ensure_wandb_mode()
    if note:
        log.warning("%s", note)
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "wandb.enabled is true but wandb is not installed. "
            "Use requirements/environment.yml, or set wandb.enabled: false."
        ) from exc
    return wandb.init(project=cfg["wandb"]["project"], config=cfg, resume="allow")


def run_step(
    model,
    optimizer,
    scaler,
    batch,
    device,
    amp: bool,
    criterion=None,
    grad_clip: float | None = None,
    amp_dtype: torch.dtype | None = None,
):
    images, intrinsics, extrinsics, target = batch
    images = images.to(device, non_blocking=True)
    intrinsics = intrinsics.to(device, non_blocking=True)
    extrinsics = extrinsics.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast(amp, amp_dtype):
        logits = model(images, intrinsics, extrinsics)
        if criterion is None:
            loss = F.binary_cross_entropy_with_logits(logits, target)
        else:
            loss = criterion(logits, target)
    scaler.scale(loss).backward()
    if grad_clip is not None and grad_clip > 0:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), logits.detach()


class FiniteLossGuard:
    """Sticky device flag. Host checks happen at log and save time only."""

    def __init__(self, device: torch.device) -> None:
        self.ok = torch.ones((), dtype=torch.bool, device=device)

    def observe(self, loss: torch.Tensor) -> None:
        self.ok = self.ok & torch.isfinite(loss.detach()).reshape(())

    def failed(self) -> bool:
        return not bool(self.ok.item())

    def check(self) -> None:
        if self.failed():
            raise RuntimeError("non-finite loss")


def apply_schedule(optimizer, step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    lr = cosine_warmup_lr(step, total_steps, warmup_steps, base_lr, min_lr)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def log_prediction(run, step: int, every: int, images, target, logits) -> None:
    if run is None or every <= 0 or step % every != 0:
        return
    panel = prediction_panel(
        images[0, 0].detach().float().cpu().numpy(),
        target[0].detach().float().cpu().numpy(),
        logits[0].detach().float().cpu().numpy(),
    )
    import wandb

    run.log({"bev_prediction": wandb.Image(panel), "step": step}, commit=False)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_chunk_history(path: Path) -> list[dict]:
    """Return prior chunk records. An older chunk.json becomes the first entry."""
    if not path.is_file():
        return []
    previous = json.loads(path.read_text())
    history = list(previous.get("history") or [])
    if history:
        return history
    if previous.get("slurm_job_id") or previous.get("started"):
        history.append(
            {
                "slurm_job_id": previous.get("slurm_job_id"),
                "start_step": previous.get("step"),
                "end_step": previous.get("end_step"),
                "commit": previous.get("commit"),
                "started": previous.get("started"),
                "ended": previous.get("ended"),
                "exit_reason": previous.get("exit_reason"),
            }
        )
    return history


def write_chunk_record(path: Path, history: list[dict], current: dict) -> None:
    """Keep the latest chunk at the top level so status tools still read it."""
    write_json(
        path,
        {
            "slurm_job_id": current.get("slurm_job_id"),
            "step": current.get("start_step"),
            "started": current.get("started"),
            "commit": current.get("commit"),
            "history": history,
        },
    )


def write_progress(path: Path, progress: dict, cfg: dict, commit: str) -> None:
    payload = {
        "step": int(progress["step"]),
        "epoch": int(progress["epoch"]),
        "batch_in_epoch": int(progress["batch_in_epoch"]),
        "loss": progress.get("loss"),
        "vehicle_iou": progress.get("vehicle_iou"),
        "drivable_iou": progress.get("drivable_iou"),
        "vehicle_iou_visible": progress.get("vehicle_iou_visible"),
        "lr": progress.get("lr"),
        "updated": now_iso(),
        "git_commit": commit,
        "seed": int(cfg["seed"]),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")


def mark_done(path: Path, progress: dict) -> None:
    write_json(
        path,
        {
            "step": int(progress["step"]),
            "epoch": int(progress["epoch"]),
            "finished": now_iso(),
        },
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    ckpt_dir = prepare_checkpoint_dir(cfg["train"]["checkpoint_dir"], ROOT / "outputs" / "checkpoints")
    cfg["train"]["checkpoint_dir"] = str(ckpt_dir)
    run_path = ckpt_dir / "run.json"
    last_path = ckpt_dir / "last.pt"
    done_path = ckpt_dir / "DONE"
    saved_run = None
    if run_path.is_file() and last_path.is_file() and not args.no_resume:
        saved_run = json.loads(run_path.read_text())
        if saved_run.get("seed") is not None:
            cfg["seed"] = int(saved_run["seed"])
    set_seed(cfg["seed"])
    log.info("config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    rows, cols = grid_size(cfg["bev"]["x_bound"], cfg["bev"]["y_bound"])
    log.info("BEV grid %d x %d classes %s", rows, cols, cfg["classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    log.info("device %s amp %s", device, amp)

    commit_now = git_commit(ROOT)
    if saved_run is None:
        record = {
            "git_commit": commit_now,
            "config": str(args.config),
            "seed": int(cfg["seed"]),
            "started": now_iso(),
            "checkpoint_dir": str(ckpt_dir),
            "config_snapshot": cfg,
        }
    else:
        record = saved_run
        record["last_resume_commit"] = commit_now
        record.setdefault("git_commit", commit_now)
        record.setdefault("config", str(args.config))
        record.setdefault("seed", int(cfg["seed"]))
        record["checkpoint_dir"] = str(ckpt_dir)
    write_json(run_path, record)
    provenance_commit = str(record["git_commit"])

    model = build_model(cfg).to(device)
    flags = speedup_flags(cfg)
    if flags["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
        if hasattr(model, "channels_last"):
            model.channels_last = True
    # compile stays off unless the config asks. The Phase 4 reference omits it.
    model = maybe_compile(model, flags["compile"])
    kind = str(cfg.get("model", {}).get("kind", "lss"))
    # Phase 2 baselines and the Phase 3 six-camera run share the weighted loss,
    # bf16, warmup, and IoU logging. Phase 1 configs omit pos_weight_vehicle
    # and keep the original plain BCE loop.
    tracked = kind in ("ipm", "view_transform") or (
        kind == "lss" and "pos_weight_vehicle" in cfg["train"]
    )
    weight_decay = float(cfg["train"].get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=weight_decay)
    amp_dtype = None
    criterion = None
    grad_clip = None
    if tracked and str(cfg["train"].get("amp_dtype", "bf16")) == "bf16":
        amp_dtype = torch.bfloat16
        # bf16 does not need loss scaling. A fp16 GradScaler would underflow it.
        scaler = make_scaler(False)
    else:
        scaler = make_scaler(amp)
    if tracked:
        criterion = BEVLoss(
            pos_weight_vehicle=float(cfg["train"].get("pos_weight_vehicle", 5.0)),
            vehicle_weight=float(cfg["train"].get("vehicle_loss_weight", 1.0)),
            drivable_weight=float(cfg["train"].get("drivable_loss_weight", 1.0)),
            focal=bool(cfg["train"].get("focal", False)),
            focal_gamma=float(cfg["train"].get("focal_gamma", 2.0)),
        ).to(device)
        grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    base_lr = float(cfg["train"]["lr"])
    min_lr = float(cfg["train"].get("min_lr", base_lr * 0.01))
    warmup_steps = int(cfg["train"].get("warmup_steps", 0 if not tracked else 500))
    log_images_every = int(cfg["train"].get("log_images_every", 0))
    log_every = max(1, int(cfg["train"].get("log_every", 50)))
    target_steps = cfg["train"].get("steps")
    target_steps = int(target_steps) if target_steps else None
    schedule_total = {"value": None}
    sched = {"warmup_steps": warmup_steps, "base_lr": base_lr, "min_lr": min_lr}
    progress = {"epoch": 0, "batch_in_epoch": 0, "step": 0}
    # progress.json is a per-step status file. It can be ahead of last.pt.
    # Resume position, optimizer, schedule, and RNG come from last.pt only.
    if last_path.is_file() and not args.no_resume:
        state = restore_checkpoint(last_path, model, optimizer, scaler, device)
        progress = {
            "epoch": int(state["epoch"]),
            "batch_in_epoch": int(state["batch_in_epoch"]),
            "step": int(state["step"]),
        }
        log.info("resume state comes from %s; progress.json is not a checkpoint", last_path)
        saved_schedule = state.get("schedule") or {}
        if int(saved_schedule.get("total_steps") or 0) > 0:
            schedule_total["value"] = int(saved_schedule["total_steps"])
            sched["warmup_steps"] = int(saved_schedule["warmup_steps"])
            sched["base_lr"] = float(saved_schedule["base_lr"])
            sched["min_lr"] = float(saved_schedule["min_lr"])
            log.info("restored schedule total_steps=%s", schedule_total["value"])
        log.info(
            "resumed %s epoch=%s batch_in_epoch=%s step=%s",
            last_path,
            progress["epoch"],
            progress["batch_in_epoch"],
            progress["step"],
        )

    progress_path = ckpt_dir / "progress.json"

    def schedule_payload() -> dict | None:
        total = schedule_total["value"]
        if not total or int(total) < 1:
            return None
        return {
            "total_steps": int(total),
            "warmup_steps": int(sched["warmup_steps"]),
            "base_lr": float(sched["base_lr"]),
            "min_lr": float(sched["min_lr"]),
        }

    finite_guard = FiniteLossGuard(device)

    def persist(path: Path) -> None:
        finite_guard.check()
        save_checkpoint(
            path,
            model,
            optimizer,
            scaler,
            progress,
            cfg,
            schedule=schedule_payload(),
            git_commit_hash=provenance_commit,
            seed=int(cfg["seed"]),
        )
        write_progress(progress_path, progress, cfg, provenance_commit)

    if done_path.is_file() and not args.no_resume:
        log.info("DONE exists at %s. Not training.", done_path)
        return
    if target_steps is not None and progress["step"] >= target_steps:
        mark_done(done_path, progress)
        log.info("checkpoint already at step %s of train.steps=%s", progress["step"], target_steps)
        return

    run = maybe_wandb(cfg, args.dummy)

    stop = {"requested": False, "signum": None}

    def handle_signal(signum, _frame) -> None:
        # Do not save or exit here. A signal can arrive between optimizer.step()
        # and the progress counters, and a mid-iteration checkpoint would resume
        # one step behind the weights. The training loop saves after the
        # iteration finishes. A second signal means the caller wants out now.
        if stop["requested"]:
            log.warning("signal %s arrived while a stop was already pending; exiting 2", signum)
            raise SystemExit(2)
        stop["requested"] = True
        stop["signum"] = signum
        log.warning(
            "signal %s: finishing the current iteration, then saving %s and exiting 2",
            signum,
            last_path,
        )

    def stop_if_requested() -> None:
        if not stop["requested"]:
            return
        persist(last_path)
        log.info(
            "stopped on signal %s at step %s; saved %s",
            stop["signum"],
            progress["step"],
            last_path,
        )
        raise SystemExit(2)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    chunk_path = ckpt_dir / "chunk.json"
    chunk_history = load_chunk_history(chunk_path)
    chunk_entry = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "start_step": int(progress["step"]),
        "end_step": None,
        "commit": commit_now,
        "started": now_iso(),
        "ended": None,
        "exit_reason": None,
    }
    chunk_history.append(chunk_entry)
    write_chunk_record(chunk_path, chunk_history, chunk_entry)
    log.info(
        "budget steps=%s epochs=%s batch=%s workers=%s",
        target_steps,
        cfg["train"]["epochs"],
        cfg["train"]["batch_size"],
        cfg["data"]["num_workers"],
    )

    try:
        if args.dummy:
            if args.steps < 1:
                raise ValueError("--steps must be positive")
            if schedule_total["value"] is None:
                schedule_total["value"] = int(args.steps)
            model.train()
            ran = 0
            for _ in range(args.steps):
                stop_if_requested()
                current_lr = base_lr
                if tracked:
                    current_lr = apply_schedule(
                        optimizer,
                        progress["step"],
                        int(schedule_total["value"]),
                        int(sched["warmup_steps"]),
                        float(sched["base_lr"]),
                        float(sched["min_lr"]),
                    )
                batch = synthetic_batch(cfg, device)
                loss, logits = run_step(
                    model,
                    optimizer,
                    scaler,
                    batch,
                    device,
                    amp,
                    criterion,
                    grad_clip,
                    amp_dtype,
                )
                finite_guard.observe(loss)
                try:
                    finite_guard.check()
                except RuntimeError:
                    progress["loss"] = float("nan")
                    write_progress(progress_path, progress, cfg, provenance_commit)
                    raise
                progress["loss"] = float(loss)
                progress["lr"] = current_lr
                if tracked:
                    log.info("dummy step %d loss %.6f lr %.6g", progress["step"], progress["loss"], current_lr)
                else:
                    log.info("dummy step %d loss %.6f", progress["step"], progress["loss"])
                if run is not None:
                    payload = {"loss": progress["loss"], "step": progress["step"], "lr": current_lr}
                    if tracked:
                        scores = binary_counts(logits, batch[3].to(device))
                        iou = iou_from_counts(*scores)
                        payload["vehicle_iou"] = float(iou[0])
                        payload["drivable_iou"] = float(iou[1])
                        progress["vehicle_iou"] = float(iou[0])
                        progress["drivable_iou"] = float(iou[1])
                        log_prediction(run, progress["step"], log_images_every, batch[0], batch[3], logits)
                    run.log(payload)
                progress["step"] += 1
                # Synthetic steps must not skip real batches on a later resume.
                progress["batch_in_epoch"] = 0
                ran += 1
                write_progress(progress_path, progress, cfg, provenance_commit)
                stop_if_requested()
                if args.max_steps is not None and ran >= args.max_steps:
                    persist(last_path)
                    log.info("stopping after %d step(s) this process", ran)
                    return
            persist(last_path)
            stop_if_requested()
            return

        ran = 0
        save_every = max(1, int(cfg["train"]["save_every"]))
        loss_window: list[torch.Tensor] = []
        if schedule_total["value"] is None and target_steps:
            schedule_total["value"] = int(target_steps)
        for epoch in range(progress["epoch"], int(cfg["train"]["epochs"])):
            generator = torch.Generator()
            generator.manual_seed(int(cfg["seed"]) + epoch)
            loader = build_dataloader(cfg, "train", shuffle=True, generator=generator)
            skip = progress["batch_in_epoch"] if epoch == progress["epoch"] else 0
            if tracked and schedule_total["value"] is None:
                schedule_total["value"] = max(1, int(cfg["train"]["epochs"]) * len(loader))
            model.train()
            for batch_idx, batch in enumerate(tqdm(loader, desc=f"epoch {epoch}")):
                if batch_idx < skip:
                    stop_if_requested()
                    continue
                stop_if_requested()
                current_lr = base_lr
                if tracked:
                    current_lr = apply_schedule(
                        optimizer,
                        progress["step"],
                        int(schedule_total["value"]),
                        int(sched["warmup_steps"]),
                        float(sched["base_lr"]),
                        float(sched["min_lr"]),
                    )
                batch_tensors = (
                    batch["images"],
                    batch["intrinsics"],
                    batch["extrinsics"],
                    batch["target"],
                )
                loss, logits = run_step(
                    model, optimizer, scaler, batch_tensors, device, amp, criterion, grad_clip, amp_dtype
                )
                finite_guard.observe(loss)
                loss_window.append(loss.detach().float())
                progress["lr"] = current_lr
                progress["step"] += 1
                progress["batch_in_epoch"] = batch_idx + 1
                progress["epoch"] = epoch
                ran += 1
                should_log = progress["step"] % log_every == 0
                should_save = progress["step"] % save_every == 0
                hit_budget = target_steps is not None and progress["step"] >= target_steps
                hit_cap = args.max_steps is not None and ran >= args.max_steps
                if should_log or should_save or hit_budget or hit_cap:
                    try:
                        finite_guard.check()
                    except RuntimeError:
                        progress["loss"] = float("nan")
                        write_progress(progress_path, progress, cfg, provenance_commit)
                        raise
                if should_log:
                    mean_loss = float(torch.stack(loss_window).mean()) if loss_window else float("nan")
                    loss_window.clear()
                    message = "epoch %d step %d loss %.6f"
                    values = [epoch, progress["step"] - 1, mean_loss]
                    payload = {
                        "loss": mean_loss,
                        "step": progress["step"] - 1,
                        "epoch": epoch,
                        "lr": current_lr,
                    }
                    progress["loss"] = mean_loss
                    if tracked:
                        target_dev = batch_tensors[3].to(device, non_blocking=True)
                        scores = iou_from_counts(*binary_counts(logits, target_dev))
                        payload["vehicle_iou"] = float(scores[0])
                        payload["drivable_iou"] = float(scores[1])
                        progress["vehicle_iou"] = float(scores[0])
                        progress["drivable_iou"] = float(scores[1])
                        image_hw = (int(batch_tensors[0].shape[-2]), int(batch_tensors[0].shape[-1]))
                        if batch_tensors[0].shape[1] == 1:
                            visible = frustum_mask(
                                batch_tensors[1][:, 0].to(device),
                                batch_tensors[2][:, 0].to(device),
                                image_hw,
                                cfg["bev"]["x_bound"],
                                cfg["bev"]["y_bound"],
                            )
                        else:
                            visible = surround_mask(
                                batch_tensors[1].to(device),
                                batch_tensors[2].to(device),
                                image_hw,
                                cfg["bev"]["x_bound"],
                                cfg["bev"]["y_bound"],
                            )
                        visible_scores = iou_from_counts(*binary_counts(logits, target_dev, mask=visible))
                        payload["vehicle_iou_visible"] = float(visible_scores[0])
                        payload["drivable_iou_visible"] = float(visible_scores[1])
                        progress["vehicle_iou_visible"] = float(visible_scores[0])
                        message += " vehicle_iou %.4f drivable_iou %.4f visible_v %.4f visible_d %.4f lr %.6g"
                        values.extend(
                            [
                                float(scores[0]),
                                float(scores[1]),
                                float(visible_scores[0]),
                                float(visible_scores[1]),
                                current_lr,
                            ]
                        )
                        log_prediction(
                            run, progress["step"] - 1, log_images_every, batch_tensors[0], batch_tensors[3], logits
                        )
                    log.info(message, *values)
                    if run is not None:
                        run.log(payload)
                    write_progress(progress_path, progress, cfg, provenance_commit)
                if should_save:
                    persist(last_path)
                # Counters now match the optimizer update. A pending walltime
                # save has to happen here, before DONE or another batch.
                stop_if_requested()
                if target_steps is not None and progress["step"] >= target_steps:
                    persist(last_path)
                    mark_done(done_path, progress)
                    log.info("reached train.steps=%s", target_steps)
                    return
                if args.max_steps is not None and ran >= args.max_steps:
                    persist(last_path)
                    log.info("stopping after %d step(s) this process", ran)
                    return
            if loss_window:
                try:
                    finite_guard.check()
                except RuntimeError:
                    progress["loss"] = float("nan")
                    write_progress(progress_path, progress, cfg, provenance_commit)
                    raise
                mean_loss = float(torch.stack(loss_window).mean())
                loss_window.clear()
                progress["loss"] = mean_loss
                log.info("epoch %d step %d loss %.6f", epoch, max(progress["step"] - 1, 0), mean_loss)
                write_progress(progress_path, progress, cfg, provenance_commit)
            progress["epoch"] = epoch + 1
            progress["batch_in_epoch"] = 0
            persist(last_path)
            # A 1000-epoch overfit writes one file per epoch. Full runs keep them;
            # overfit configs set save_epochs: false and rely on last.pt.
            if bool(cfg["train"].get("save_epochs", True)):
                epoch_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
                persist(epoch_path)
            stop_if_requested()
        persist(last_path)
        mark_done(done_path, progress)
        log.info("finished the epoch budget at step %s", progress["step"])
    finally:
        chunk_entry["end_step"] = int(progress["step"])
        chunk_entry["ended"] = now_iso()
        pending = sys.exc_info()[1]
        if isinstance(pending, SystemExit):
            chunk_entry["exit_reason"] = f"exit {pending.code}"
        elif pending is not None:
            chunk_entry["exit_reason"] = type(pending).__name__
        elif done_path.is_file():
            chunk_entry["exit_reason"] = "done"
        else:
            chunk_entry["exit_reason"] = "stopped"
        write_chunk_record(chunk_path, chunk_history, chunk_entry)
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
