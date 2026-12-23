"""Append the Phase 3 eval JSON to results/results.md without dropping Phase 2 rows."""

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
    from utils.results import HEADER, PREAMBLE, result_row

    path = Path(args.lss)
    if not path.is_file():
        raise SystemExit(f"missing Phase 3 eval JSON: {path}")
    payload = json.loads(path.read_text())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.is_file():
        output.write_text(PREAMBLE + HEADER)
    text = output.read_text()
    run = str(payload.get("run") or "")
    if run and f"| {run} |" in text:
        print(f"{output} already has a row for {run}")
        return
    with output.open("a") as handle:
        if not text.endswith("\n"):
            handle.write("\n")
        handle.write(result_row(payload))
    print(f"appended {run} to {output}")


if __name__ == "__main__":
    main()
