"""Print which nuScenes pieces are on disk. Exit 1 when required metadata is missing.

Camera folders and map expansion are reported as PRESENT or MISSING. LiDAR
folders are optional for this camera-only project. The process exits non-zero
only when the requested split's required JSON tables are absent.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.layout import OPTIONAL_CAMERA_ONLY, layout_rows, missing_metadata


def default_root() -> str:
    """Dataroot from NUSCENES_ROOT, else /scratch/$USER/nuscenes.

    Returns:
        Path string. Does not check that the directory exists.
    """
    override = os.environ.get("NUSCENES_ROOT")
    if override:
        return override
    user = os.environ.get("USER") or "user"
    return f"/scratch/{user}/nuscenes"


def main() -> int:
    """Print PRESENT/MISSING rows for one dataroot and version.

    Returns:
        1 if any required metadata table is missing, else 0. Missing camera
        folders do not change the exit code.
    """
    parser = argparse.ArgumentParser(description="Check a nuScenes dataroot layout")
    parser.add_argument("--root", default=default_root())
    parser.add_argument("--version", default="v1.0-mini")
    args = parser.parse_args()
    root = Path(args.root)
    print(f"root: {root}")
    print(f"version: {args.version}")
    for label, path, present in layout_rows(root, args.version):
        if present:
            state = "PRESENT"
        elif label in OPTIONAL_CAMERA_ONLY:
            state = "optional (camera-only)"
        else:
            state = "MISSING"
        print(f"{state}\t{label}\t{path}")
    missing = missing_metadata(root, args.version)
    if missing:
        print(f"required {args.version} metadata: ABSENT ({len(missing)} missing)")
        return 1
    print(f"required {args.version} metadata: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
