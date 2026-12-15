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
from utils.checkpoint import prepare_checkpoint_dir, restore_checkpoint, save_checkpoint
from utils.config import load_config
from utils.seed import set_seed
from utils.synthetic import synthetic_batch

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


def autocast(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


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


def run_step(model, optimizer, scaler, batch, device, amp: bool) -> torch.Tensor:
    images, intrinsics, extrinsics, target = batch
    images = images.to(device, non_blocking=True)
    intrinsics = intrinsics.to(device, non_blocking=True)
    extrinsics = extrinsics.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast(amp):
        logits = model(images, intrinsics, extrinsics)
        loss = F.binary_cross_entropy_with_logits(logits, target)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.detach()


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
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]))
    scaler = make_scaler(amp)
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
            for _ in range(args.steps):
                loss = run_step(
                    model,
                    optimizer,
                    scaler,
                    synthetic_batch(cfg, device),
                    device,
                    amp,
                )
                log.info("dummy step %d loss %.6f", progress["step"], float(loss))
                if run is not None:
                    run.log({"loss": float(loss), "step": progress["step"]})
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
            model.train()
            for batch_idx, batch in enumerate(tqdm(loader, desc=f"epoch {epoch}")):
                if batch_idx < skip:
                    continue
                batch_tensors = (
                    batch["images"],
                    batch["intrinsics"],
                    batch["extrinsics"],
                    batch["target"],
                )
                loss = run_step(model, optimizer, scaler, batch_tensors, device, amp)
                log.info("epoch %d step %d loss %.6f", epoch, progress["step"], float(loss))
                if run is not None:
                    run.log({"loss": float(loss), "step": progress["step"], "epoch": epoch})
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
            epoch_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(epoch_path, model, optimizer, scaler, progress, cfg)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
