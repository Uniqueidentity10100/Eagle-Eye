"""Append one eval run to results/results.md and write a JSON snapshot."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

COLUMNS = (
    "when",
    "run",
    "model",
    "split",
    "vehicle@0.5",
    "drivable@0.5",
    "vehicle_visible",
    "drivable_visible",
    "vehicle_best",
    "drivable_best",
    "vehicle_0_20",
    "vehicle_20_35",
    "vehicle_35_50",
    "vehicle_day",
    "vehicle_night",
    "vehicle_rain",
    "drivable_day",
    "drivable_night",
    "drivable_rain",
    "commit",
    "seed",
)

HEADER = (
    "| " + " | ".join(COLUMNS) + " |\n"
    "| " + " | ".join(["---"] * len(COLUMNS)) + " |\n"
)

PREAMBLE = """# Results

Rows are appended by `eval.py`. `@0.5` is the full grid, which is the headline metric.
`visible` is the same threshold inside the front-camera ground wedge, out to 50 m.
Distance bands and day/night/rain are full-grid slices. Rain is not exclusive of day or night.
`commit` is the git hash recorded when the run started. `seed` is the training seed.
A local Mac run keeps these columns and marks `run` with `[local <device> <subset>]`.

"""


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "/")


def _commit_cell(payload: dict) -> str:
    text = str(payload.get("commit") or "")
    if not text or text == "None":
        return ""
    return text[:12]


def result_row(payload: dict) -> str:
    iou = payload["iou_0.5"]
    visible = payload.get("iou_visible_0.5") or {}
    best = payload["best_threshold"]
    distance = payload["distance_iou_0.5"]
    condition = payload.get("condition_iou_0.5") or {}

    def condition_cell(name: str, cls: str) -> str:
        block = condition.get(name) or {}
        return _cell(block.get(cls))

    run_name = payload["run"]
    split_name = payload["split"]
    if payload.get("local"):
        device = payload.get("device") or "unknown"
        subset = payload.get("data_subset") or "subset"
        run_name = f"{run_name} [local {device} {subset}]"
        split_name = f"{split_name} [local]"
    cells = [
        _cell(payload["when"]),
        _cell(run_name),
        _cell(payload["model"]),
        _cell(split_name),
        _cell(iou["vehicle"]),
        _cell(iou["drivable"]),
        _cell(visible.get("vehicle")),
        _cell(visible.get("drivable")),
        f"{_cell(best['vehicle']['iou'])}@{_cell(best['vehicle']['threshold'])}",
        f"{_cell(best['drivable']['iou'])}@{_cell(best['drivable']['threshold'])}",
        _cell(distance["0-20"]["vehicle"]),
        _cell(distance["20-35"]["vehicle"]),
        _cell(distance["35-50"]["vehicle"]),
        condition_cell("day", "vehicle"),
        condition_cell("night", "vehicle"),
        condition_cell("rain", "vehicle"),
        condition_cell("day", "drivable"),
        condition_cell("night", "drivable"),
        condition_cell("rain", "drivable"),
        _commit_cell(payload),
        _cell(payload.get("seed")),
    ]
    return "| " + " | ".join(cells) + " |\n"


def write_results(directory: Path, payload: dict) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = str(payload.get("run") or "eval").replace("/", "-")
    json_path = directory / f"{name}-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    table = directory / "results.md"
    if not table.is_file():
        table.write_text(PREAMBLE + HEADER)
    with table.open("a") as handle:
        handle.write(result_row(payload))
    return json_path, table


def write_results_table(path: Path, payloads: list[dict]) -> None:
    """Rewrite the markdown table from the two Phase 2 eval JSON files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = PREAMBLE + HEADER + "".join(result_row(payload) for payload in payloads)
    path.write_text(body)
