"""Mean and sample standard deviation over the three Phase 4 seed rows.

Reads results/results.md or eval JSON files. Does not invent missing seeds.
An ablation counts as real only if vehicle and/or drivable IoU differs from
the 3-seed mean by more than 2 times the seed standard deviation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.results import COLUMNS

SEED_RUNS = (
    "phase4-lss-resnet18",
    "phase4-lss-resnet18 seed43",
    "phase4-lss-resnet18 seed44",
)
SKIP = {"when", "run", "model", "split", "commit", "seed"}
REAL_RULE = (
    "An ablation counts as real only if its vehicle and/or drivable IoU "
    "differs from the 3-seed mean by more than 2 times the seed standard deviation."
)


def _parse_number(text: str) -> float | None:
    raw = str(text).strip()
    if not raw:
        return None
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    try:
        return float(raw)
    except ValueError:
        return None


def rows_from_table(path: Path) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| ---") or line.startswith("| when "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != len(COLUMNS):
            continue
        row = dict(zip(COLUMNS, cells))
        found[row["run"]] = row
    return found


def rows_from_json(paths: list[Path]) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for path in paths:
        payload = json.loads(path.read_text())
        run = str(payload.get("run") or "")
        iou = payload.get("iou_0.5") or {}
        visible = payload.get("iou_visible_0.5") or {}
        best = payload.get("best_threshold") or {}
        distance = payload.get("distance_iou_0.5") or {}
        condition = payload.get("condition_iou_0.5") or {}
        found[run] = {
            "run": run,
            "vehicle@0.5": str(iou.get("vehicle", "")),
            "drivable@0.5": str(iou.get("drivable", "")),
            "vehicle_visible": str(visible.get("vehicle", "")),
            "drivable_visible": str(visible.get("drivable", "")),
            "vehicle_best": f"{(best.get('vehicle') or {}).get('iou', '')}@{(best.get('vehicle') or {}).get('threshold', '')}",
            "drivable_best": f"{(best.get('drivable') or {}).get('iou', '')}@{(best.get('drivable') or {}).get('threshold', '')}",
            "vehicle_0_20": str(((distance.get("0-20") or {}).get("vehicle", ""))),
            "vehicle_20_35": str(((distance.get("20-35") or {}).get("vehicle", ""))),
            "vehicle_35_50": str(((distance.get("35-50") or {}).get("vehicle", ""))),
            "vehicle_day": str(((condition.get("day") or {}).get("vehicle", ""))),
            "vehicle_night": str(((condition.get("night") or {}).get("vehicle", ""))),
            "vehicle_rain": str(((condition.get("rain") or {}).get("vehicle", ""))),
            "drivable_day": str(((condition.get("day") or {}).get("drivable", ""))),
            "drivable_night": str(((condition.get("night") or {}).get("drivable", ""))),
            "drivable_rain": str(((condition.get("rain") or {}).get("drivable", ""))),
        }
    return found


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(var)


def summarize(rows: dict[str, dict[str, str]]) -> dict:
    missing = [name for name in SEED_RUNS if name not in rows]
    if missing:
        raise SystemExit(
            "seed summary needs all three Phase 4 rows: "
            + ", ".join(SEED_RUNS)
            + f". Missing: {', '.join(missing)}. Do not fill fake seed results."
        )
    metrics = [name for name in COLUMNS if name not in SKIP]
    report = {"n": 3, "metrics": {}, "rule": REAL_RULE}
    for metric in metrics:
        values = []
        for name in SEED_RUNS:
            parsed = _parse_number(rows[name].get(metric, ""))
            if parsed is None:
                values = []
                break
            values.append(parsed)
        if len(values) != 3:
            continue
        mean = sum(values) / 3.0
        std = sample_std(values)
        report["metrics"][metric] = {
            "values": values,
            "mean": mean,
            "std": std,
            "real_if_abs_diff_gt": 2.0 * std,
        }
    return report


def print_report(report: dict) -> None:
    print("Phase 4 seed summary over seeds 42, 43, and 44")
    print(f"{'metric':<20} {'mean':>10} {'std':>10} {'2*std':>10}")
    for metric, block in report["metrics"].items():
        print(
            f"{metric:<20} {block['mean']:10.4f} {block['std']:10.4f} {block['real_if_abs_diff_gt']:10.4f}"
        )
    vehicle = report["metrics"].get("vehicle@0.5") or {}
    drivable = report["metrics"].get("drivable@0.5") or {}
    print(REAL_RULE)
    if vehicle:
        print(
            f"vehicle IoU is real if |ablation - {vehicle['mean']:.4f}| > {vehicle['real_if_abs_diff_gt']:.4f}"
        )
    if drivable:
        print(
            f"drivable IoU is real if |ablation - {drivable['mean']:.4f}| > {drivable['real_if_abs_diff_gt']:.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Phase 4 seed noise")
    parser.add_argument("--results", default=str(ROOT / "results" / "results.md"))
    parser.add_argument("--json", action="append", default=[], help="Optional eval JSON instead of the table")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.json:
        rows = rows_from_json([Path(path) for path in args.json])
    else:
        rows = rows_from_table(Path(args.results))
    print_report(summarize(rows))


if __name__ == "__main__":
    main()
