"""Merge the IPM and view eval JSON rows into results/results.md by run name."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Phase 2 eval JSON into results.md")
    parser.add_argument("--ipm", required=True, help="IPM eval.json")
    parser.add_argument("--view", required=True, help="View-transformer eval.json")
    parser.add_argument("--output", default="results/results.md")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from utils.results import write_results_table

    payloads = []
    for label, raw in (("ipm", args.ipm), ("view", args.view)):
        path = Path(raw)
        if not path.is_file():
            raise SystemExit(f"missing {label} eval JSON: {path}")
        payloads.append(json.loads(path.read_text()))
    output = Path(args.output)
    write_results_table(output, payloads)
    print(f"wrote {output} ({len(payloads)} rows)")


if __name__ == "__main__":
    main()
