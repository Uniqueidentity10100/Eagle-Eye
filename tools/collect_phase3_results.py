"""Merge one Phase 3 eval JSON into results/results.md by run name.

A rescore uses a different run name, so the original phase3-lss-resnet18
row stays in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Append the Phase 3 eval JSON to results.md")
    parser.add_argument("--lss", required=True, help="Phase 3 eval.json")
    parser.add_argument("--output", default="results/results.md")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from utils.results import HEADER, PREAMBLE, merge_results_table

    path = Path(args.lss)
    if not path.is_file():
        raise SystemExit(f"missing Phase 3 eval JSON: {path}")
    payload = json.loads(path.read_text())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.is_file():
        output.write_text(PREAMBLE + HEADER)
    run = str(payload.get("run") or "")
    merge_results_table(output, [payload])
    print(f"wrote {run} to {output}")


if __name__ == "__main__":
    main()
