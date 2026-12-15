"""Append one eval run to results/results.md and write a JSON snapshot."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


HEADER = (
    "| when | run | model | split | vehicle@0.5 | drivable@0.5 | "
    "vehicle_visible | drivable_visible | vehicle_best | drivable_best | "
    "vehicle_0_20 | vehicle_20_35 | vehicle_35_50 | "
    "vehicle_day | vehicle_night | vehicle_rain | drivable_day | drivable_night | drivable_rain |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "/")


def write_results(directory: Path, payload: dict) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = str(payload.get("run") or "eval").replace("/", "-")
    json_path = directory / f"{name}-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    table = directory / "results.md"
    if not table.is_file():
        table.write_text("# Results\n\nRows are appended by `eval.py`.\n\n" + HEADER)
    iou = payload["iou_0.5"]
    visible = payload.get("iou_visible_0.5") or {}
    best = payload["best_threshold"]
    distance = payload["distance_iou_0.5"]
    condition = payload.get("condition_iou_0.5") or {}

    def condition_cell(name: str, cls: str) -> str:
        block = condition.get(name) or {}
        return _cell(block.get(cls))

    row = (
        f"| {_cell(payload['when'])} | {_cell(payload['run'])} | {_cell(payload['model'])} | "
        f"{_cell(payload['split'])} | {_cell(iou['vehicle'])} | {_cell(iou['drivable'])} | "
        f"{_cell(visible.get('vehicle'))} | {_cell(visible.get('drivable'))} | "
        f"{_cell(best['vehicle']['iou'])}@{_cell(best['vehicle']['threshold'])} | "
        f"{_cell(best['drivable']['iou'])}@{_cell(best['drivable']['threshold'])} | "
        f"{_cell(distance['0-20']['vehicle'])} | {_cell(distance['20-35']['vehicle'])} | "
        f"{_cell(distance['35-50']['vehicle'])} | "
        f"{condition_cell('day', 'vehicle')} | {condition_cell('night', 'vehicle')} | "
        f"{condition_cell('rain', 'vehicle')} | {condition_cell('day', 'drivable')} | "
        f"{condition_cell('night', 'drivable')} | {condition_cell('rain', 'drivable')} |\n"
    )
    with table.open("a") as handle:
        handle.write(row)
    return json_path, table
