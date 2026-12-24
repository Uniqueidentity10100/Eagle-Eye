"""Download ImageNet backbones into TORCH_HOME and verify the filename hash.

GPU nodes on Explorer have no outbound internet. torchvision then hangs on
the pretrained-weight URL and dies. Cache the files on a CPU compute node
before submitting training:

    export TORCH_HOME=/scratch/$USER/torch
    python tools/cache_weights.py

`--check` only looks at the cache. The login-node launchers do not call this
Python check: the weight check is bash-only (`scripts/check_pretrained_weights.sh`)
so the login node never starts Python. The filenames are the torchvision 0.20.1
ImageNet weights that encoder.py loads.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# encoder.py requests ResNet18_Weights.IMAGENET1K_V1 and
# EfficientNet_B0_Weights.IMAGENET1K_V1. The hash prefix is part of the filename.
WEIGHTS = (
    {
        "name": "resnet18",
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "filename": "resnet18-f37072fd.pth",
        "sha256_prefix": "f37072fd",
    },
    {
        "name": "efficientnet_b0",
        "url": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
        "filename": "efficientnet_b0_rwightman-7f5810bc.pth",
        "sha256_prefix": "7f5810bc",
    },
)
BACKBONES = tuple(spec["name"] for spec in WEIGHTS)


def torch_home() -> Path:
    """Resolve the torchvision cache root used for ImageNet weights.

    Prefers TORCH_HOME, then LSS_TORCH_HOME, then /scratch/$USER/torch so a
    GPU job finds the files that were cached on a CPU compute node.

    Returns:
        Directory that will contain hub/checkpoints/<filename>.
    """
    raw = os.environ.get("TORCH_HOME") or os.environ.get("LSS_TORCH_HOME")
    if raw:
        return Path(raw)
    user = os.environ.get("USER") or "user"
    return Path(f"/scratch/{user}/torch")


def weight_specs() -> list[dict]:
    """Return a copy of the known ImageNet weight records.

    Returns:
        List of dicts with name, url, filename, and sha256_prefix.
    """
    return [dict(spec) for spec in WEIGHTS]


def checkpoint_path(home: Path, filename: str) -> Path:
    """Path torchvision uses for a hub checkpoint under TORCH_HOME.

    Args:
        home: TORCH_HOME directory.
        filename: Weight filename, including the sha256 prefix.

    Returns:
        home/hub/checkpoints/filename.
    """
    return home / "hub" / "checkpoints" / filename


def file_sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks.

    Args:
        path: File to hash.

    Returns:
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weight(path: Path, sha256_prefix: str) -> None:
    """Fail unless the file exists and its SHA-256 starts with the filename hash.

    torchvision names the official weights with that prefix, so a truncated
    or swapped file is rejected before training starts.

    Args:
        path: Cached .pth file.
        sha256_prefix: Expected leading hex digits of the digest.

    Raises:
        FileNotFoundError: If path is not a file.
        RuntimeError: If the digest does not start with sha256_prefix.
    """
    if not path.is_file():
        raise FileNotFoundError(f"missing weight file {path}")
    digest = file_sha256(path)
    if not digest.startswith(sha256_prefix):
        raise RuntimeError(
            f"{path} sha256 {digest} does not start with the filename hash {sha256_prefix}"
        )


def cache_one(spec: dict, home: Path, download: bool) -> Path:
    """Ensure one backbone file is present and hash-checked.

    An existing file is verified in place. A missing file is downloaded to a
    .partial sibling and renamed, so a killed download cannot look complete.

    Args:
        spec: One WEIGHTS record.
        home: TORCH_HOME directory.
        download: If False, a missing file is an error and nothing is fetched.

    Returns:
        Path of the verified checkpoint.

    Raises:
        FileNotFoundError: If the file is missing and download is False.
        RuntimeError: If the hash prefix does not match.
        OSError: If the download or rename fails.
    """
    path = checkpoint_path(home, spec["filename"])
    if path.is_file():
        verify_weight(path, spec["sha256_prefix"])
        return path
    if not download:
        raise FileNotFoundError(f"missing {spec['name']} weights at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    urlretrieve(spec["url"], tmp)
    tmp.replace(path)
    verify_weight(path, spec["sha256_prefix"])
    return path


def needed_backbones(configs: list[str]) -> list[str]:
    """Backbones that the given configs will load as pretrained weights.

    With no configs, both known backbones are required. A config with
    model.pretrained false is skipped, so a debug run does not demand a cache.

    Args:
        configs: YAML paths. Empty means every known backbone.

    Returns:
        Unique backbone names in first-seen order.
    """
    if not configs:
        return list(BACKBONES)
    from utils.config import load_config

    names = []
    for config in configs:
        cfg = load_config(config)
        if not bool(cfg.get("model", {}).get("pretrained", False)):
            continue
        backbone = str(cfg.get("model", {}).get("backbone", "resnet18"))
        if backbone in BACKBONES and backbone not in names:
            names.append(backbone)
    return names


def cache_command(home: Path) -> str:
    """Paste-ready CPU-node commands that download the missing weights.

    GPU nodes have no internet, so the message points at srun on the short
    partition rather than a login-node Python download.

    Args:
        home: TORCH_HOME to export in the printed commands.

    Returns:
        Multi-line help text.
    """
    return (
        "GPU nodes have no internet. Cache them on a CPU compute node:\n"
        "  srun --partition=short --nodes=1 --cpus-per-task=2 --mem=8G --time=00:30:00 --pty /bin/bash\n"
        "  module load anaconda3/2024.06\n"
        f"  export PYTHONNOUSERSITE=1\n"
        f"  export TORCH_HOME={home}\n"
        '  "${CONDA_PREFIX_LSS:-/scratch/$USER/envs/lss}/bin/python" tools/cache_weights.py'
    )


def main() -> int:
    """Cache or check the ImageNet files this process was asked for.

    --check refuses to download. Missing or mismatched files print the CPU-node
    cache command and return 1. Launchers still use the bash-only weight check
    on the login node; this tool is the compute-node download.

    Returns:
        0 when every needed file is present and hash-checked, else 1.
    """
    parser = argparse.ArgumentParser(description="Cache or check ImageNet backbone weights")
    parser.add_argument("--check", action="store_true", help="Do not download; fail if a needed file is missing")
    parser.add_argument("--config", action="append", default=[], help="Limit the check to this config's backbone")
    parser.add_argument("--torch-home", default=None)
    args = parser.parse_args()
    home = Path(args.torch_home) if args.torch_home else torch_home()
    wanted = needed_backbones(args.config)
    specs = [spec for spec in weight_specs() if spec["name"] in wanted]
    missing = []
    for spec in specs:
        try:
            path = cache_one(spec, home, download=not args.check)
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            missing.append(f"{spec['name']}: {exc}")
            continue
        print(f"{spec['name']} {path} sha256 prefix {spec['sha256_prefix']} OK")
    if missing:
        print("Pretrained weights are not ready:", file=sys.stderr)
        for line in missing:
            print(f"  {line}", file=sys.stderr)
        print(cache_command(home), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
