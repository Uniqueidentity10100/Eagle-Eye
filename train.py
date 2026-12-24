"""Train Lift-Splat-Shoot, or run a short synthetic loop with --dummy.

Phase 1 owns the loop, the seed, AMP, and checkpoint resume. It does not
define later-phase experiment grids.

A checkpoint restores the model, optimizer, AMP scaler, step, cosine
schedule, and RNG. SIGTERM (the SLURM walltime signal) and SIGINT only set
a stop flag. The current iteration finishes, then the consistent state is
saved and the process exits 2, which is not a failed run: the next chunk
resumes. Reaching ``train.steps`` or the end of the epoch loop writes
``DONE`` and exits 0.

Resume reads step, epoch, batch, optimizer, schedule, and RNG from
``last.pt`` only, never from ``progress.json``. Full trainval uses a
500-step warmup to 2e-4, then cosine decay to 1e-6 at step 35180.
``save_every`` 1000 bounds how much work a hard kill can lose.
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
    """Parse the training command line.

    Returns:
        argparse.Namespace: Config path, dummy-loop flags, optional step cap,
        and whether to ignore ``last.pt``.
    """
    parser = argparse.ArgumentParser(description="Train the nuScenes LSS BEV model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dummy", action="store_true", help="Train on synthetic batches; no nuScenes files")
    parser.add_argument("--steps", type=int, default=1, help="Optimizer steps to run with --dummy")
    parser.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps in this process")
    parser.add_argument("--no-resume", action="store_true", help="Ignore last.pt in the checkpoint dir")
    return parser.parse_args()


def make_scaler(enabled: bool):
    """Build a CUDA gradient scaler, or a disabled one for bf16.

    bf16 does not need loss scaling. Phase 2 and Phase 3 pass ``enabled=False``
    when ``amp_dtype`` is bf16, so the scaler is a no-op.

    Args:
        enabled (bool): Whether the scaler multiplies the loss.

    Returns:
        GradScaler: Torch AMP scaler for this process.
    """
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast(enabled: bool, dtype: torch.dtype | None = None):
    """CUDA autocast context. Phase 2 and Phase 3 pass bfloat16.

    Args:
        enabled (bool): True only when AMP is on and the device is CUDA.
        dtype (torch.dtype | None): Autocast dtype. ``None`` keeps the
            torch default, which is float16 on the older API.

    Returns:
        Context manager that casts eligible CUDA ops.
    """
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        kwargs = {"device_type": "cuda", "enabled": enabled}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return torch.amp.autocast(**kwargs)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype or torch.float16)


def maybe_wandb(cfg: dict, dummy: bool):
    """Start a wandb run, or return None for dummy and disabled configs.

    GPU nodes may lack outbound internet. ``ensure_wandb_mode`` then sets
    offline mode so training still runs. Sync later from the login node.

    Args:
        cfg (dict): Loaded config. Reads ``wandb.enabled`` and ``wandb.project``.
        dummy (bool): Dummy loops skip wandb.

    Returns:
        The wandb run, or None.
    """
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
    """One optimizer step: forward, loss, backward, optional clip, step.

    Args:
        model: BEV model. Forward returns logits ``(B, 2, H, W)``.
        optimizer: AdamW over ``model.parameters()``.
        scaler: AMP scaler. Disabled for bf16.
        batch: Tuple ``(images, intrinsics, extrinsics, target)``.
            Phase 3 images are ``(B, 6, 3, H, W)`` float in ``[0, 1]``.
            Target is ``(B, 2, 200, 200)``.
        device: CUDA or CPU.
        amp (bool): Enable autocast.
        criterion: ``BEVLoss`` for tracked runs, or None for plain BCE.
        grad_clip (float | None): Max grad norm. Phase 2 and Phase 3 use 1.0.
        amp_dtype (torch.dtype | None): Autocast dtype.

    Returns:
        tuple: Detached scalar loss and detached logits.
    """
    images, intrinsics, extrinsics, target = batch
    images = images.to(device, non_blocking=True)
    intrinsics = intrinsics.to(device, non_blocking=True)
    extrinsics = extrinsics.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast(amp, amp_dtype):
        logits = model(images, intrinsics, extrinsics)
        if criterion is None:
            # Phase 1 keeps unweighted BCE with logits on both channels.
            loss = F.binary_cross_entropy_with_logits(logits, target)
        else:
            loss = criterion(logits, target)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss")
    scaler.scale(loss).backward()
    if grad_clip is not None and grad_clip > 0:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), logits.detach()


def apply_schedule(optimizer, step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    """Write the warmup-cosine learning rate onto every optimizer group.

    Full trainval uses 500 warmup steps to 2e-4, then cosine decay to 1e-6
    at step 35180. ``step`` is the global step restored from ``last.pt``.

    Args:
        optimizer: Optimizer whose param groups receive the new lr.
        step (int): Zero-based global step about to run.
        total_steps (int): Schedule horizon stored in the checkpoint.
        warmup_steps (int): Linear warmup length.
        base_lr (float): Peak learning rate.
        min_lr (float): Cosine floor.

    Returns:
        float: Learning rate applied to this step.
    """
    lr = cosine_warmup_lr(step, total_steps, warmup_steps, base_lr, min_lr)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def log_prediction(run, step: int, every: int, images, target, logits) -> None:
    """Log a camera / label / prediction panel to wandb every ``every`` steps.

    The panel uses the first camera of the first sample. The BEV tiles are
    display-flipped inside ``prediction_panel``. Stored labels are not flipped.

    Args:
        run: wandb run, or None.
        step (int): Global step before the counter increments.
        every (int): Log interval. ``log_images_every`` in the config.
        images: Batch images. Only ``images[0, 0]`` is drawn, shape ``(3, H, W)``.
        target: Batch labels ``(B, 2, H, W)``.
        logits: Batch logits ``(B, 2, H, W)``.
    """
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
    """Write ``payload`` as indented JSON, creating the parent directory.

    Args:
        path (Path): Destination file.
        payload (dict): JSON-serializable record.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def now_iso() -> str:
    """Local timestamp with offset, used in run, progress, and DONE files.

    Returns:
        str: ISO-8601 time to the second.
    """
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_progress(path: Path, progress: dict, cfg: dict, commit: str) -> None:
    """Write the per-step status file. Resume does not read this file.

    ``progress.json`` can sit ahead of ``last.pt`` because it is written every
    step, while the checkpoint is written every ``save_every`` steps. Status
    tools display it. The restart position comes from ``last.pt`` only.

    Args:
        path (Path): ``progress.json`` in the checkpoint directory.
        progress (dict): Current step, epoch, batch, loss, and IoU fields.
        cfg (dict): Loaded config. The seed is copied into the status file.
        commit (str): Git commit recorded when the run started.
    """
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
    """Write ``DONE`` so later chunks exit and the finishing chunk can release eval.

    Args:
        path (Path): ``DONE`` path in the checkpoint directory.
        progress (dict): Final step and epoch.
    """
    write_json(
        path,
        {
            "step": int(progress["step"]),
            "epoch": int(progress["epoch"]),
            "finished": now_iso(),
        },
    )


def main() -> None:
    """Train until the step budget, the epoch budget, a signal, or ``--max-steps``.

    Resume restores model, optimizer, scaler, schedule, and RNG from
    ``last.pt``. SIGTERM and SIGINT set a flag; the save runs after the
    current iteration's counters match the optimizer update, then the
    process exits 2.
    """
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
            "config_snapshot": cfg,
        }
    else:
        record = saved_run
        record["last_resume_commit"] = commit_now
        record.setdefault("git_commit", commit_now)
        record.setdefault("config", str(args.config))
        record.setdefault("seed", int(cfg["seed"]))
    write_json(run_path, record)
    provenance_commit = str(record["git_commit"])

    model = build_model(cfg).to(device)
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
        """Schedule fields stored in ``last.pt``, or None before the horizon is known.

        Returns:
            dict | None: ``total_steps``, ``warmup_steps``, ``base_lr``, and
            ``min_lr``. A resumed run keeps the original horizon.
        """
        total = schedule_total["value"]
        if not total or int(total) < 1:
            return None
        return {
            "total_steps": int(total),
            "warmup_steps": int(sched["warmup_steps"]),
            "base_lr": float(sched["base_lr"]),
            "min_lr": float(sched["min_lr"]),
        }

    def persist(path: Path) -> None:
        """Save a full checkpoint and refresh ``progress.json``.

        Args:
            path (Path): ``last.pt`` or an epoch checkpoint path.
        """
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
        """Record SIGTERM or SIGINT and let the current iteration finish.

        Args:
            signum (int): Signal number. SLURM walltime and ``scancel`` send SIGTERM.
            _frame: Unused interpreter frame from the signal module.
        """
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
        """Save ``last.pt`` and exit 2 when a signal is pending.

        Called only after the iteration counters match the optimizer update,
        so the checkpoint step and the weights describe the same step.
        Exit 2 tells the chunk script to resume rather than write STOP.
        """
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
    write_json(
        ckpt_dir / "chunk.json",
        {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "step": int(progress["step"]),
            "started": now_iso(),
        },
    )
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
                try:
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
                except RuntimeError as exc:
                    if "non-finite" in str(exc):
                        progress["loss"] = float("nan")
                        write_progress(progress_path, progress, cfg, provenance_commit)
                    raise
                progress["loss"] = float(loss)
                progress["lr"] = float(current_lr)
                if tracked:
                    log.info("dummy step %d loss %.6f lr %.6g", progress["step"], float(loss), current_lr)
                else:
                    log.info("dummy step %d loss %.6f", progress["step"], float(loss))
                if run is not None:
                    payload = {"loss": float(loss), "step": progress["step"], "lr": current_lr}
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
                try:
                    loss, logits = run_step(
                        model, optimizer, scaler, batch_tensors, device, amp, criterion, grad_clip, amp_dtype
                    )
                except RuntimeError as exc:
                    if "non-finite" in str(exc):
                        progress["loss"] = float("nan")
                        write_progress(progress_path, progress, cfg, provenance_commit)
                    raise
                message = "epoch %d step %d loss %.6f"
                values = [epoch, progress["step"], float(loss)]
                payload = {"loss": float(loss), "step": progress["step"], "epoch": epoch, "lr": current_lr}
                progress["loss"] = float(loss)
                progress["lr"] = float(current_lr)
                if tracked:
                    scores = iou_from_counts(*binary_counts(logits, batch_tensors[3].to(device)))
                    payload["vehicle_iou"] = float(scores[0])
                    payload["drivable_iou"] = float(scores[1])
                    progress["vehicle_iou"] = float(scores[0])
                    progress["drivable_iou"] = float(scores[1])
                    image_hw = (int(batch_tensors[0].shape[-2]), int(batch_tensors[0].shape[-1]))
                    # One camera: front wedge. Six cameras: union of the wedges.
                    # Full-grid IoU stays the headline; this mask is the companion.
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
                    visible_scores = iou_from_counts(
                        *binary_counts(logits, batch_tensors[3].to(device), mask=visible)
                    )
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
                    log_prediction(run, progress["step"], log_images_every, batch_tensors[0], batch_tensors[3], logits)
                log.info(message, *values)
                if run is not None:
                    run.log(payload)
                progress["step"] += 1
                progress["batch_in_epoch"] = batch_idx + 1
                progress["epoch"] = epoch
                ran += 1
                write_progress(progress_path, progress, cfg, provenance_commit)
                # save_every 1000 bounds a hard kill to about 1000 steps.
                # A handled SIGTERM still saves immediately after this step.
                if progress["step"] % save_every == 0:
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
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
