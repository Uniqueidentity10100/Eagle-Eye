"""IoU for vehicle and drivable logits.

--dummy scores one synthetic batch and prints the two Phase 1 lines.
A real split also reports the best threshold, radial distance bands, and
day/night/rain slices from the scene description, then appends results/results.md.

Headline IoU uses threshold 0.5 on the full grid. Visible-region IoU is
the companion: Phase 2 scores the front-camera wedge, Phase 3 scores the
union of the six camera wedges. Distance bands are 0-20 / 20-35 / 35-50 m
by ego radius. Best threshold is a val diagnostic, not the headline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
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
from utils.metrics import binary_counts, distance_masks, format_iou, iou_from_counts
from utils.visibility import frustum_mask, surround_mask
from utils.results import write_results
from utils.scene import scene_tags
from utils.seed import set_seed
from utils.synthetic import synthetic_batch

log = logging.getLogger("eval")
THRESHOLDS = tuple(round(0.05 * step, 2) for step in range(1, 20))


def parse_args() -> argparse.Namespace:
    """Parse evaluation CLI flags.

    Dummy mode scores one synthetic batch. A real split needs a checkpoint
    and writes the results table.

    Returns:
        argparse.Namespace: Config path, optional checkpoint, dummy flag, and results dir.
    """
    parser = argparse.ArgumentParser(description="Evaluate vehicle and drivable IoU")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to load. Defaults to last.pt when it exists")
    parser.add_argument("--dummy", action="store_true", help="Score one synthetic batch; nuScenes is not read")
    parser.add_argument("--results-dir", default="results", help="Where to write the JSON snapshot and results.md")
    return parser.parse_args()


def autocast(enabled: bool, dtype: torch.dtype | None = None):
    """Return a CUDA autocast context, preferring the torch.amp API.

    Args:
        enabled (bool): Whether mixed precision is active.
        dtype (torch.dtype | None): Autocast dtype. ``None`` keeps the API default.

    Returns:
        Context manager for the forward pass.
    """
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        kwargs = {"device_type": "cuda", "enabled": enabled}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return torch.amp.autocast(**kwargs)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype or torch.float16)


def resolve_checkpoint(args, cfg) -> Path | None:
    """Pick the checkpoint path from ``--checkpoint`` or ``last.pt``.

    Args:
        args (argparse.Namespace): Parsed CLI, including ``checkpoint``.
        cfg (dict): Loaded config, used for the default checkpoint directory.

    Returns:
        Path | None: Existing checkpoint path, or None when neither is present.
    """
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path
    ckpt_dir = prepare_checkpoint_dir(cfg["train"]["checkpoint_dir"], ROOT / "outputs" / "checkpoints")
    last = ckpt_dir / "last.pt"
    return last if last.is_file() else None


def load_model(cfg, path: Path | None, device: torch.device):
    """Build the model and load weights when a checkpoint path is given.

    A missing checkpoint is allowed only for dummy scoring of a random
    init. Real eval refuses to run without weights. The saved ``model.kind``
    must match the config so an IPM checkpoint cannot be scored as LSS.

    Args:
        cfg (dict): Loaded config.
        path (Path | None): Checkpoint file, or None.
        device (torch.device): Device that receives the model.

    Returns:
        tuple: ``(model, state)`` where ``state`` is the checkpoint dict or ``{}``.
    """
    model = build_model(cfg).to(device)
    if path is None:
        log.info("no checkpoint found; scoring the randomly initialized model")
        return model, {}
    state = load_checkpoint(path, device)
    saved_kind = str((state.get("config") or {}).get("model", {}).get("kind", "lss"))
    kind = str(cfg.get("model", {}).get("kind", "lss"))
    if saved_kind != kind:
        raise RuntimeError(
            f"Checkpoint {path} was trained as model.kind={saved_kind}, but this config is {kind}."
        )
    try:
        model.load_state_dict(state["model"])
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint {path} does not match this config. {exc}") from exc
    log.info("loaded %s (step=%s epoch=%s)", path, state.get("step"), state.get("epoch"))
    return model, state


def score_batch(model, images, intrinsics, extrinsics, target, amp: bool, amp_dtype):
    """Run the model in eval mode and return float32 logits.

    Args:
        model: BEV module.
        images (torch.Tensor): Camera batch of shape ``(B, N, 3, H, W)``.
        intrinsics (torch.Tensor): Intrinsics of shape ``(B, N, 3, 3)``.
        extrinsics (torch.Tensor): Extrinsics of shape ``(B, N, 4, 4)``.
        target (torch.Tensor): Labels of shape ``(B, 2, H, W)``. Unused here;
            kept so the call site can pass the batch through.
        amp (bool): Whether autocast is enabled.
        amp_dtype: Autocast dtype, or None.

    Returns:
        torch.Tensor: Logits of shape ``(B, 2, H, W)`` in float32.
    """
    with torch.no_grad():
        with autocast(amp, amp_dtype):
            logits = model(images, intrinsics, extrinsics)
    return logits.float()


class CountBook:
    """Running intersection and union for one slice, at one or more thresholds.

    Counts accumulate across the val split so IoU is a dataset-level ratio.
    Headline books keep only threshold 0.5. The overall book also stores the
    0.05-step sweep used for the best-threshold diagnostic.
    """

    def __init__(self, thresholds: tuple[float, ...]) -> None:
        """Allocate empty count slots for each threshold.

        Args:
            thresholds (tuple[float, ...]): Probability cutoffs to accumulate.
                Headline books use ``(0.5,)``. The overall book also stores
                the sweep used for the best-threshold diagnostic.
        """
        self.thresholds = thresholds
        self.intersection = {threshold: None for threshold in thresholds}
        self.union = {threshold: None for threshold in thresholds}
        self.samples = 0

    def add(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Add one batch of intersection and union counts.

        A mask restricts the slice: visible region, a distance band, or one
        scene. ``None`` keeps the full grid.

        Args:
            logits (torch.Tensor): Scores of shape ``(B, 2, H, W)``.
            target (torch.Tensor): Labels of shape ``(B, 2, H, W)``.
            mask (torch.Tensor | None): Optional mask of shape
                ``(B, rows, cols)`` or ``(rows, cols)``. ``None`` scores
                the full grid.
        """
        self.samples += int(logits.shape[0])
        for threshold in self.thresholds:
            inter, uni = binary_counts(logits, target, threshold=threshold, mask=mask)
            if self.intersection[threshold] is None:
                self.intersection[threshold] = inter
                self.union[threshold] = uni
            else:
                self.intersection[threshold] = self.intersection[threshold] + inter
                self.union[threshold] = self.union[threshold] + uni

    def iou(self, threshold: float) -> torch.Tensor | None:
        """IoU at one threshold from the accumulated counts.

        Args:
            threshold (float): Cutoff previously passed to ``add``.

        Returns:
            torch.Tensor | None: Per-class IoU of shape ``(2,)``, or None
            when no samples were added.
        """
        if self.samples == 0 or self.intersection[threshold] is None:
            return None
        return iou_from_counts(self.intersection[threshold], self.union[threshold])

    def best(self) -> list[dict]:
        """Pick the threshold with the highest IoU for each class.

        This sweep is a val diagnostic. The headline number stays IoU at 0.5.

        Returns:
            list[dict]: Two dicts, vehicle then drivable, each with
            ``threshold`` and ``iou``. Missing scores yield None fields.
        """
        chosen = []
        for class_index in range(2):
            winner = None
            for threshold in self.thresholds:
                scores = self.iou(threshold)
                if scores is None:
                    continue
                value = float(scores[class_index])
                if winner is None or value > winner["iou"]:
                    winner = {"threshold": threshold, "iou": value}
            chosen.append(winner or {"threshold": None, "iou": None})
        return chosen


def _pair(scores: torch.Tensor | None) -> dict:
    """Pack a two-class IoU tensor as vehicle and drivable floats.

    Args:
        scores (torch.Tensor | None): Per-class IoU of shape ``(2,)``, or None.

    Returns:
        dict: ``vehicle`` and ``drivable`` keys, each a float or None.
    """
    if scores is None:
        return {"vehicle": None, "drivable": None}
    return {"vehicle": float(scores[0]), "drivable": float(scores[1])}


def main() -> None:
    """Score dummy data or the val split and write the results row.

    Dummy mode prints the two Phase 1 IoU lines and returns. A real split
    reports full-grid IoU at 0.5, visible IoU, the best-threshold
    diagnostic, distance bands, and day/night/rain slices.
    """
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    log.info("config:\n%s", yaml.safe_dump(cfg, sort_keys=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind = str(cfg.get("model", {}).get("kind", "lss"))
    tracked = kind in ("ipm", "view_transform") or (
        kind == "lss" and "pos_weight_vehicle" in cfg["train"]
    )
    amp_dtype = torch.bfloat16 if tracked and str(cfg["train"].get("amp_dtype", "bf16")) == "bf16" else None
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    checkpoint = resolve_checkpoint(args, cfg)
    model, ckpt_state = load_model(cfg, checkpoint, device)
    model.eval()
    if args.dummy:
        images, intrinsics, extrinsics, target = synthetic_batch(cfg, device)
        logits = score_batch(model, images, intrinsics, extrinsics, target, amp, amp_dtype)
        scores = iou_from_counts(*binary_counts(logits, target))
        print(format_iou(cfg["classes"], scores))
        return

    if checkpoint is None:
        raise FileNotFoundError(
            "eval of real data needs a checkpoint. Train first, or pass --checkpoint, or use --dummy."
        )
    bands = distance_masks(cfg["bev"]["x_bound"], cfg["bev"]["y_bound"], device=device)
    overall = CountBook(THRESHOLDS)
    visible = CountBook((0.5,))
    cameras = list(cfg["data"]["cameras"])
    report_visible = cameras == ["CAM_FRONT"] or len(cameras) == 6
    image_hw = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    by_distance = {name: CountBook((0.5,)) for name in bands}
    by_condition = {name: CountBook((0.5,)) for name in ("day", "night", "rain")}
    loader = build_dataloader(cfg, "val", shuffle=False)
    for batch in loader:
        images = batch["images"].to(device)
        intrinsics = batch["intrinsics"].to(device)
        extrinsics = batch["extrinsics"].to(device)
        logits = score_batch(model, images, intrinsics, extrinsics, batch["target"].to(device), amp, amp_dtype)
        target = batch["target"].to(device)
        # Full-grid counts, including the threshold sweep. Headline IoU is 0.5.
        overall.add(logits, target)
        if report_visible:
            if len(cameras) == 1:
                # Phase 2 visible IoU: front-camera ground wedge.
                mask = frustum_mask(
                    intrinsics[:, 0],
                    extrinsics[:, 0],
                    image_hw,
                    cfg["bev"]["x_bound"],
                    cfg["bev"]["y_bound"],
                )
            else:
                # Phase 3 visible IoU: union of the six camera wedges.
                mask = surround_mask(
                    intrinsics,
                    extrinsics,
                    image_hw,
                    cfg["bev"]["x_bound"],
                    cfg["bev"]["y_bound"],
                )
            visible.add(logits, target, mask)
        for name, mask in bands.items():
            by_distance[name].add(logits, target, mask)
        descriptions = batch["scene_description"]
        for index, description in enumerate(descriptions):
            tags = scene_tags(description)
            for name, flagged in tags.items():
                if flagged:
                    by_condition[name].add(logits[index : index + 1], target[index : index + 1])
    if overall.samples == 0:
        raise RuntimeError("validation split produced no batches")

    # Threshold 0.5 on the full grid is the headline. Visible IoU is the companion.
    at_half = overall.iou(0.5)
    visible_at_half = visible.iou(0.5) if report_visible else None
    print(format_iou(cfg["classes"], at_half))
    if visible_at_half is None:
        print("visible_iou n/a")
    else:
        print("visible " + format_iou(cfg["classes"], visible_at_half).replace("\n", " "))
    # Best threshold is tuned on val, so it is a calibration diagnostic.
    best = overall.best()
    print(f"vehicle_best_iou {best[0]['iou']:.6f} at {best[0]['threshold']}")
    print(f"drivable_best_iou {best[1]['iou']:.6f} at {best[1]['threshold']}")
    for name, book in by_distance.items():
        scores = book.iou(0.5)
        print(f"distance_{name} " + format_iou(cfg["classes"], scores).replace("\n", " "))
    for name, book in by_condition.items():
        scores = book.iou(0.5)
        if scores is None:
            print(f"{name}_iou n/a samples 0")
            continue
        print(f"{name} " + format_iou(cfg["classes"], scores).replace("\n", " ") + f" samples {book.samples}")

    run_name = str((cfg.get("run") or {}).get("name") or kind)
    payload = {
        "when": datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z").strip(),
        "run": run_name,
        "model": kind,
        "split": f"{cfg['data']['version']}/val",
        "checkpoint": str(checkpoint),
        "samples": overall.samples,
        "iou_0.5": _pair(at_half),
        "iou_visible_0.5": _pair(visible_at_half),
        "best_threshold": {"vehicle": best[0], "drivable": best[1]},
        "distance_iou_0.5": {name: _pair(book.iou(0.5)) for name, book in by_distance.items()},
        "condition_iou_0.5": {
            name: {**_pair(book.iou(0.5)), "samples": book.samples} for name, book in by_condition.items()
        },
        "commit": str(ckpt_state.get("git_commit") or "unknown"),
        "seed": ckpt_state.get("seed", cfg.get("seed")),
    }
    json_path, table_path = write_results(Path(args.results_dir), payload)
    log.info("wrote %s and appended %s", json_path, table_path)
    extra = os.environ.get("EVAL_JSON")
    if not extra and checkpoint is not None:
        extra = str(checkpoint.parent / "eval.json")
    if extra:
        dest = Path(extra)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2) + "\n")
        log.info("wrote %s", dest)


if __name__ == "__main__":
    main()
