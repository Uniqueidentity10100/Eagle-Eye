"""Time steady-state training steps. Does not write the real Phase 4 run.

Used by scripts/throughput_phase4.sbatch. The caller sets CHECKPOINT_DIR
to a throwaway directory. This process refuses the real Phase 4 path,
results/results.md, and ~/lss-results.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


FORBIDDEN_NAMES = ("lss-phase4", "lss-results", "results.md")


def refuse_real_run(path: Path) -> None:
    resolved = path.expanduser().resolve()
    text = str(resolved)
    home_results = str((Path.home() / "lss-results").resolve())
    if text == home_results or text.startswith(home_results + os.sep):
        raise SystemExit(f"refusing to write {resolved}: that is the persistent results archive")
    if resolved.name == "lss-phase4" or text.endswith("/lss-phase4"):
        raise SystemExit(f"refusing to write {resolved}: that is the real Phase 4 checkpoint dir")
    if "results.md" in resolved.parts or resolved.name == "results.md":
        raise SystemExit(f"refusing to write {resolved}: results.md is not a throughput output")
    for name in FORBIDDEN_NAMES:
        if name == "lss-phase4" and "lss-phase4-throughput" in text:
            continue
        if name in resolved.parts and name != "lss-phase4-throughput":
            if name == "lss-phase4" and any(part.startswith("lss-phase4-throughput") for part in resolved.parts):
                continue
            raise SystemExit(f"refusing path {resolved} because it contains {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure training throughput")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--label", default="run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = Path(args.checkpoint_dir)
    refuse_real_run(ckpt)
    os.environ["CHECKPOINT_DIR"] = str(ckpt)
    os.environ["WANDB_MODE"] = "disabled"
    warmup = max(1, int(args.warmup))
    timed = max(1, int(args.steps))
    total = warmup + timed

    import train

    sys.argv = [
        "train.py",
        "--config",
        args.config,
        "--max-steps",
        str(total),
        "--no-resume",
    ]
    started = time.perf_counter()
    train.main()
    elapsed = time.perf_counter() - started
    # The first process includes dataset startup. A second call with only
    # warmup steps lets the caller subtract that cost. This helper prints
    # wall time; the sbatch script does the subtraction.
    print(
        f"throughput {args.label} steps {total} wall_s {elapsed:.3f} "
        f"s_per_step_including_startup {elapsed / total:.4f}"
    )


if __name__ == "__main__":
    main()
