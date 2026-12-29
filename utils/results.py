"""Append one eval run to results/results.md and write a JSON snapshot.

The JSON file name uses a filesystem-safe slug. The markdown row keeps
the human-readable run label.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

_UNSAFE_SLUG = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_HYPHEN = re.compile(r"-{2,}")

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

    cells = [
        _cell(payload["when"]),
        _cell(payload["run"]),
        _cell(payload["model"]),
        _cell(payload["split"]),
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


def filesystem_slug(text: str, fallback: str = "eval") -> str:
    """Turn a run label into one filesystem-safe path segment.

    Simple names such as phase3-lss-resnet18 stay unchanged. Spaces,
    commas, slashes, and other punctuation become hyphens.
    """
    slug = _UNSAFE_SLUG.sub("-", str(text or "").strip())
    slug = _MULTI_HYPHEN.sub("-", slug).strip("-._")
    if not slug or slug in {".", ".."}:
        return fallback
    return slug


def run_file_slug(name: str | None = None, slug: str | None = None, fallback: str = "eval") -> str:
    """Prefer an explicit slug, otherwise slug the human-readable run name."""
    if slug:
        return filesystem_slug(str(slug), fallback=fallback)
    return filesystem_slug(str(name or fallback), fallback=fallback)


def write_results(directory: Path, payload: dict) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = run_file_slug(payload.get("run"), payload.get("slug"))
    json_path = directory / f"{name}-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    table = directory / "results.md"
    merge_results_table(table, [payload])
    return json_path, table


def _row_run_name(line: str) -> str | None:
    if not line.startswith("| ") or line.startswith("| ---") or line.startswith("| when "):
        return None
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) < 2:
        return None
    return cells[1]


def merge_results_table(path: Path, payloads: list[dict]) -> None:
    """Insert or replace rows by run name. Other phases' rows stay in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        lines = path.read_text().splitlines(keepends=True)
    else:
        lines = (PREAMBLE + HEADER).splitlines(keepends=True)
    if not any(line.startswith("| when ") for line in lines):
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.extend(HEADER.splitlines(keepends=True))
    incoming = {str(payload.get("run") or ""): result_row(payload) for payload in payloads}
    seen: set[str] = set()
    merged: list[str] = []
    last_table = -1
    for line in lines:
        name = _row_run_name(line)
        if name and name in incoming:
            if name not in seen:
                merged.append(incoming[name])
                seen.add(name)
                last_table = len(merged) - 1
            continue
        text = line if line.endswith("\n") else line + "\n"
        merged.append(text)
        if text.startswith("|"):
            last_table = len(merged) - 1
    pending = [row for name, row in incoming.items() if name not in seen]
    if pending:
        insert_at = last_table + 1 if last_table >= 0 else len(merged)
        if insert_at > 0 and not merged[insert_at - 1].endswith("\n"):
            merged[insert_at - 1] += "\n"
        for offset, row in enumerate(pending):
            merged.insert(insert_at + offset, row)
    path.write_text("".join(merged))


def write_results_table(path: Path, payloads: list[dict]) -> None:
    """Merge eval rows into the markdown table by run name."""
    merge_results_table(path, payloads)
