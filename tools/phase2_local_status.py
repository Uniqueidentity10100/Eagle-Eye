"""Print local Phase 2 progress. Does not train or open nuScenes."""

from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    ("ipm", ROOT / "outputs" / "local" / "ipm"),
    ("view", ROOT / "outputs" / "local" / "view"),
)


def _read(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _age(path: Path) -> str:
    if not path.is_file():
        return "no last.pt"
    seconds = max(0.0, time.time() - path.stat().st_mtime)
    if seconds < 90:
        return f"{int(seconds)} s old"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min old"
    return f"{seconds / 3600:.1f} h old"


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def report(name: str, directory: Path) -> None:
    progress = _read(directory / "progress.json") or {}
    done = (directory / "DONE").is_file()
    state = "DONE" if done else "running or paused"
    if not directory.exists():
        state = "not started"
    print(f"## {name}  [{state}]")
    print(f"dir: {directory}")
    print(
        "step {step}  epoch {epoch}  loss {loss}  vehicle IoU {iou}  "
        "visible vehicle IoU {visible}  lr {lr}".format(
            step=progress.get("step", "n/a"),
            epoch=progress.get("epoch", "n/a"),
            loss=_fmt(progress.get("loss")),
            iou=_fmt(progress.get("vehicle_iou")),
            visible=_fmt(progress.get("vehicle_iou_visible")),
            lr=_fmt(progress.get("lr")),
        )
    )
    if progress.get("eta_hours") is not None:
        print(
            f"ETA from the first timed steps: {_fmt(progress.get('eta_hours'))} hours remaining "
            f"({_fmt(progress.get('seconds_per_step'))} s/step)"
        )
    eval_json = _read(directory / "eval.json") or {}
    val_iou = (eval_json.get("iou_0.5") or {}).get("vehicle")
    if val_iou is None:
        print("val vehicle IoU: not yet")
    else:
        print(f"val vehicle IoU: {_fmt(val_iou)}")
        print(
            "device {device}  subset {subset}".format(
                device=_fmt(eval_json.get("device")),
                subset=_fmt(eval_json.get("data_subset")),
            )
        )
    print(f"checkpoint: {_age(directory / 'last.pt')}")
    log_path = ROOT / "outputs" / "local" / "logs" / f"{name}.log"
    print(f"log: {log_path if log_path.is_file() else '(no log yet)'}")
    print()


def main() -> None:
    print("Phase 2 local status")
    print(f"results: {ROOT / 'results' / 'results.md'}")
    print()
    for name, directory in RUNS:
        report(name, directory)


if __name__ == "__main__":
    main()
