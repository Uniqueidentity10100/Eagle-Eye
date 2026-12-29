"""Copy one run off scratch onto a persistent directory.

The destination folder is a filesystem-safe slug of run.slug, or of
run.name when no slug is set. Simple names such as phase3-lss-resnet18
stay unchanged.

Checkpoints are copied only when they are at or under the size limit.
A missing best.pt, or a file over the limit, is a warning. The config and
the results JSON are still copied.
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
    """Copy the run. Returns warning strings. Does not raise for a skipped file."""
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
    import yaml

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from utils.results import run_file_slug

    data = yaml.safe_load(config_path.read_text())
    run = (data.get("run") or {}) if isinstance(data, dict) else {}
    name = run.get("name") if isinstance(run, dict) else None
    slug = run.get("slug") if isinstance(run, dict) else None
    if not name and not slug:
        raise SystemExit(f"{config_path} has no run.name")
    return run_file_slug(None if name is None else str(name), None if slug is None else str(slug))


def main() -> None:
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
