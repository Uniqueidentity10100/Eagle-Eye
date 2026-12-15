"""Train Lift-Splat-Shoot, or run a short synthetic loop with --dummy.

Phase 1 owns the loop, the seed, AMP, and checkpoint resume. It does not
define later-phase experiment grids.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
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
from utils.checkpoint import prepare_checkpoint_dir, restore_checkpoint, save_checkpoint
from utils.config import load_config
from utils.loss import BEVLoss
from utils.metrics import binary_counts, iou_from_counts
from utils.schedule import cosine_warmup_lr
from utils.seed import set_seed
from utils.synthetic import synthetic_batch
from utils.visibility import frustum_mask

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


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    log.info("config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    rows, cols = grid_size(cfg["bev"]["x_bound"], cfg["bev"]["y_bound"])
    log.info("BEV grid %d x %d classes %s", rows, cols, cfg["classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    log.info("device %s amp %s", device, amp)

    model = build_model(cfg).to(device)
    kind = str(cfg.get("model", {}).get("kind", "lss"))
    front = kind in ("ipm", "view_transform")
    weight_decay = float(cfg["train"].get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=weight_decay)
    amp_dtype = None
    criterion = None
    grad_clip = None
    if front and str(cfg["train"].get("amp_dtype", "bf16")) == "bf16":
        amp_dtype = torch.bfloat16
        # bf16 does not need loss scaling. A fp16 GradScaler would underflow it.
        scaler = make_scaler(False)
    else:
        scaler = make_scaler(amp)
    if front:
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
    warmup_steps = int(cfg["train"].get("warmup_steps", 0 if not front else 500))
    log_images_every = int(cfg["train"].get("log_images_every", 0))
    schedule_total = {"value": None}
    ckpt_dir = prepare_checkpoint_dir(cfg["train"]["checkpoint_dir"], ROOT / "outputs" / "checkpoints")
    cfg["train"]["checkpoint_dir"] = str(ckpt_dir)
    last_path = ckpt_dir / "last.pt"
    progress = {"epoch": 0, "batch_in_epoch": 0, "step": 0}
    if last_path.is_file() and not args.no_resume:
        state = restore_checkpoint(last_path, model, optimizer, scaler, device)
        progress = {
            "epoch": int(state["epoch"]),
            "batch_in_epoch": int(state["batch_in_epoch"]),
            "step": int(state["step"]),
        }
        log.info(
            "resumed %s epoch=%s batch_in_epoch=%s step=%s",
            last_path,
            progress["epoch"],
            progress["batch_in_epoch"],
            progress["step"],
        )

    run = maybe_wandb(cfg, args.dummy)
    stop = {"flag": False}

    def handle_signal(signum, _frame) -> None:
        log.info("signal %s: saving %s", signum, last_path)
        save_checkpoint(last_path, model, optimizer, scaler, progress, cfg)
        stop["flag"] = True
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        if args.dummy:
            if args.steps < 1:
                raise ValueError("--steps must be positive")
            model.train()
            schedule_total["value"] = args.steps
            for _ in range(args.steps):
                current_lr = base_lr
                if front:
                    current_lr = apply_schedule(
                        optimizer, progress["step"], schedule_total["value"], warmup_steps, base_lr, min_lr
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
                if front:
                    log.info("dummy step %d loss %.6f lr %.6g", progress["step"], float(loss), current_lr)
                else:
                    log.info("dummy step %d loss %.6f", progress["step"], float(loss))
                if run is not None:
                    payload = {"loss": float(loss), "step": progress["step"], "lr": current_lr}
                    if front:
                        scores = binary_counts(logits, batch[3].to(device))
                        iou = iou_from_counts(*scores)
                        payload["vehicle_iou"] = float(iou[0])
                        payload["drivable_iou"] = float(iou[1])
                        log_prediction(run, progress["step"], log_images_every, batch[0], batch[3], logits)
                    run.log(payload)
                progress["step"] += 1
                # Synthetic steps must not skip real batches on a later resume.
                progress["batch_in_epoch"] = 0
            save_checkpoint(last_path, model, optimizer, scaler, progress, cfg)
            return

        ran = 0
        save_every = max(1, int(cfg["train"]["save_every"]))
        for epoch in range(progress["epoch"], int(cfg["train"]["epochs"])):
            generator = torch.Generator()
            generator.manual_seed(int(cfg["seed"]) + epoch)
            loader = build_dataloader(cfg, "train", shuffle=True, generator=generator)
            skip = progress["batch_in_epoch"] if epoch == progress["epoch"] else 0
            if front and schedule_total["value"] is None:
                schedule_total["value"] = max(1, int(cfg["train"]["epochs"]) * len(loader))
            model.train()
            for batch_idx, batch in enumerate(tqdm(loader, desc=f"epoch {epoch}")):
                if batch_idx < skip:
                    continue
                current_lr = base_lr
                if front:
                    current_lr = apply_schedule(
                        optimizer, progress["step"], schedule_total["value"], warmup_steps, base_lr, min_lr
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
                message = "epoch %d step %d loss %.6f"
                values = [epoch, progress["step"], float(loss)]
                payload = {"loss": float(loss), "step": progress["step"], "epoch": epoch, "lr": current_lr}
                if front:
                    scores = iou_from_counts(*binary_counts(logits, batch_tensors[3].to(device)))
                    payload["vehicle_iou"] = float(scores[0])
                    payload["drivable_iou"] = float(scores[1])
                    visible = frustum_mask(
                        batch_tensors[1][:, 0].to(device),
                        batch_tensors[2][:, 0].to(device),
                        (int(batch_tensors[0].shape[-2]), int(batch_tensors[0].shape[-1])),
                        cfg["bev"]["x_bound"],
                        cfg["bev"]["y_bound"],
                    )
                    visible_scores = iou_from_counts(
                        *binary_counts(logits, batch_tensors[3].to(device), mask=visible)
                    )
                    payload["vehicle_iou_visible"] = float(visible_scores[0])
                    payload["drivable_iou_visible"] = float(visible_scores[1])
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
                if progress["step"] % save_every == 0:
                    save_checkpoint(last_path, model, optimizer, scaler, progress, cfg)
                if stop["flag"] or (args.max_steps is not None and ran >= args.max_steps):
                    save_checkpoint(last_path, model, optimizer, scaler, progress, cfg)
                    log.info("stopping after %d step(s) this process", ran)
                    return
            progress["epoch"] = epoch + 1
            progress["batch_in_epoch"] = 0
            save_checkpoint(last_path, model, optimizer, scaler, progress, cfg)
            # A 1000-epoch overfit writes one file per epoch. Full runs keep them;
            # overfit configs set save_epochs: false and rely on last.pt.
            if bool(cfg["train"].get("save_epochs", True)):
                epoch_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
                save_checkpoint(epoch_path, model, optimizer, scaler, progress, cfg)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
