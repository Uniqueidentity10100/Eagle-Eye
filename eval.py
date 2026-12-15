"""IoU for vehicle and drivable logits. --dummy uses one synthetic batch."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import build_dataloader
from models.lss import build_model
from utils.checkpoint import load_checkpoint, prepare_checkpoint_dir
from utils.config import load_config
from utils.metrics import binary_counts, format_iou, iou_from_counts
from utils.seed import set_seed
from utils.synthetic import synthetic_batch

log = logging.getLogger("eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate vehicle and drivable IoU")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to load. Defaults to last.pt when it exists")
    parser.add_argument("--dummy", action="store_true", help="Score one synthetic batch; nuScenes is not read")
    return parser.parse_args()


def autocast(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def resolve_checkpoint(args, cfg) -> Path | None:
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path
    ckpt_dir = prepare_checkpoint_dir(cfg["train"]["checkpoint_dir"], ROOT / "outputs" / "checkpoints")
    last = ckpt_dir / "last.pt"
    return last if last.is_file() else None


def load_model(cfg, path: Path | None, device: torch.device):
    model = build_model(cfg).to(device)
    if path is None:
        log.info("no checkpoint found; scoring the randomly initialized model")
        return model
    state = load_checkpoint(path, device)
    try:
        model.load_state_dict(state["model"])
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint {path} does not match this config. {exc}") from exc
    log.info("loaded %s (step=%s epoch=%s)", path, state.get("step"), state.get("epoch"))
    return model


def score_batch(model, images, intrinsics, extrinsics, target, amp: bool):
    with torch.no_grad():
        with autocast(amp):
            logits = model(images, intrinsics, extrinsics)
    return binary_counts(logits.float(), target)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    log.info("config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    checkpoint = resolve_checkpoint(args, cfg)
    model = load_model(cfg, checkpoint, device)
    model.eval()
    intersection = None
    union = None
    if args.dummy:
        images, intrinsics, extrinsics, target = synthetic_batch(cfg, device)
        intersection, union = score_batch(model, images, intrinsics, extrinsics, target, amp)
    else:
        if checkpoint is None:
            raise FileNotFoundError(
                "eval of real data needs a checkpoint. Train first, or pass --checkpoint, or use --dummy."
            )
        loader = build_dataloader(cfg, "val", shuffle=False)
        for batch in loader:
            inter, uni = score_batch(
                model,
                batch["images"].to(device),
                batch["intrinsics"].to(device),
                batch["extrinsics"].to(device),
                batch["target"].to(device),
                amp,
            )
            intersection = inter if intersection is None else intersection + inter
            union = uni if union is None else union + uni
        if intersection is None:
            raise RuntimeError("validation split produced no batches")
    scores = iou_from_counts(intersection, union)
    print(format_iou(cfg["classes"], scores))


if __name__ == "__main__":
    main()
