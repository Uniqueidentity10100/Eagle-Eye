"""Copy one Phase 2 run off scratch onto a persistent directory.

Checkpoints are copied only when they are at or under the size limit.
A missing best.pt, or a file over the limit, is a warning. The config and
the results JSON are still copied. Scratch is purged, so the collect job
uses this to keep a run under $HOME/lss-results.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

CHECKPOINT_NAMES = ("best.pt", "last.pt")
DEFAULT_MAX_BYTES = 512 * 1024 * 1024


def archive_run(
    checkpoint_dir: Path,
    dest_dir: Path,
    config_path: Path,
    extra_files: list[Path],
    max_bytes: int,
) -> list[str]:
    """Copy the run. Returns warning strings. Does not raise for a skipped file.

    Config, extra JSON, and run.json are copied when present. best.pt and
    last.pt are copied only when they exist and are at most max_bytes, so a
    large checkpoint stays on scratch instead of filling the home quota.

    Args:
        checkpoint_dir: Directory that holds last.pt, best.pt, and run.json.
        dest_dir: Destination directory. Created if missing.
        config_path: YAML config copied under its own filename.
        extra_files: Additional files, typically eval JSON, copied by name.
        max_bytes: Inclusive size limit for each checkpoint, in bytes.

    Returns:
        Warning strings for missing files and checkpoints left on scratch.

    Raises:
        ValueError: If max_bytes is less than 1.
    """
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    if not config_path.is_file():
        warnings.append(f"no config at {config_path}")
    else:
        shutil.copy2(config_path, dest_dir / config_path.name)
    for path in extra_files:
        if not path.is_file():
            warnings.append(f"no results file at {path}")
            continue
        shutil.copy2(path, dest_dir / path.name)
    run_json = checkpoint_dir / "run.json"
    if run_json.is_file():
        shutil.copy2(run_json, dest_dir / "run.json")
    else:
        warnings.append(f"no config snapshot at {run_json}")
    for name in CHECKPOINT_NAMES:
        src = checkpoint_dir / name
        if not src.is_file():
            warnings.append(f"no checkpoint at {src}")
            continue
        size = src.stat().st_size
        if size > max_bytes:
            warnings.append(
                f"{src} is {size} bytes, over the {max_bytes} byte copy limit; left on scratch"
            )
            continue
        shutil.copy2(src, dest_dir / name)
    return warnings


def _run_name(config_path: Path) -> str:
    """Read run.name from a YAML config so the archive folder matches the run.

    Args:
        config_path: Path to the training YAML.

    Returns:
        The run name string.

    Raises:
        SystemExit: If the file is not a mapping with run.name.
    """
    import yaml

    data = yaml.safe_load(config_path.read_text())
    name = (data.get("run") or {}).get("name") if isinstance(data, dict) else None
    if not name:
        raise SystemExit(f"{config_path} has no run.name")
    return str(name)


def main() -> None:
    """Parse CLI flags and archive one Phase 2 run.

    Destination defaults to $LSS_RESULTS_DIR, then $HOME/lss-results. The
    run folder is named from the config's run.name. Warnings go to stderr;
    a skipped checkpoint does not fail the process.

    Returns:
        None. Prints the destination path and any warnings.
    """
    parser = argparse.ArgumentParser(description="Archive a Phase 2 run off scratch")
    parser.add_argument("--dest-root", default=None, help="Defaults to $HOME/lss-results")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--json", action="append", default=[], dest="jsons")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args()
    config_path = Path(args.config)
    root = Path(args.dest_root or os.environ.get("LSS_RESULTS_DIR") or (Path.home() / "lss-results"))
    dest = root / _run_name(config_path)
    warnings = archive_run(
        Path(args.checkpoint_dir),
        dest,
        config_path,
        [Path(item) for item in args.jsons],
        int(args.max_bytes),
    )
    print(f"archived run to {dest}")
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
