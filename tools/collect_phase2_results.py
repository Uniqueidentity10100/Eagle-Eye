"""Rewrite results/results.md from the IPM and view eval JSON files.

The Phase 2 collect job writes both headline rows from the two eval JSON
payloads. Each row records git commit, config-derived run name, and seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    """Load the IPM and view eval JSON files and rewrite the results table.

    Missing JSON is a hard error so a collect job cannot publish a half table.
    The markdown file is replaced, not appended, so a rerun does not duplicate
    the two Phase 2 rows.

    Raises:
        SystemExit: If either eval JSON path is not a file.
    """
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
