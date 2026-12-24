#!/bin/bash
# Purpose: refuse to launch training if ImageNet weights are not already
# cached. GPU nodes have no outbound internet.
#
# Inputs / env:
#   argv: zero or more YAML configs. No args means check both resnet18 and
#         efficientnet_b0.
#   TORCH_HOME (default /scratch/$USER/torch)
#
# Outputs: one OK line per required file, or a missing/hash-mismatch message
# and exit 1. Does not download.
#
# Chain: Phase 2 and Phase 3 launchers call this before any sbatch.
# Login node must not start Python for this check: the script is bash-only.
# It reads model.pretrained and model.backbone with awk, then hashes the
# cached .pth with sha256sum or shasum.
#
# Refuse to launch training if the ImageNet weights are not already cached.
# GPU nodes have no outbound internet. This script is bash-only so the login
# node does not start Python. It checks the file and the sha256 prefix in the
# filename. It does not download.
#
#   bash scripts/check_pretrained_weights.sh configs/phase3_lss.yaml
#
# Phase 2 and Phase 3 launchers call this before sbatch.

set -euo pipefail
cd "$(dirname "$0")/.."

TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
# torchvision stores hub weights under hub/checkpoints.
CHECKPOINT_DIR="${TORCH_HOME}/hub/checkpoints"

sha256_hex() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${path}" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${path}" | awk '{print $1}'
  else
    echo "Neither sha256sum nor shasum is available." >&2
    exit 1
  fi
}

# Tiny YAML reader so this stays bash-only. Only the model: block is scanned.
# A key is taken from the first matching line; nested maps are not parsed.
yaml_model_field() {
  local file="$1"
  local key="$2"
  awk -v key="${key}" '
    $0 ~ /^model:[[:space:]]*$/ { in_model=1; next }
    in_model && $0 ~ /^[^[:space:]#]/ { in_model=0 }
    in_model && $1 == key ":" { print $2; exit }
  ' "${file}"
}

need_resnet=0
need_efficientnet=0
if [[ $# -eq 0 ]]; then
  need_resnet=1
  need_efficientnet=1
else
  for config in "$@"; do
    if [[ ! -f "${config}" ]]; then
      echo "Missing config ${config}." >&2
      exit 1
    fi
    pretrained="$(yaml_model_field "${config}" pretrained)"
    backbone="$(yaml_model_field "${config}" backbone)"
    # pretrained: false (or a missing key) skips the weight files.
    if [[ "${pretrained}" != "true" ]]; then
      continue
    fi
    case "${backbone}" in
      efficientnet_b0) need_efficientnet=1 ;;
      # tiny is the untrained Phase 1 CNN; no ImageNet file is required.
      tiny) ;;
      # Empty backbone is treated as resnet18, matching the later-phase default.
      ""|resnet18) need_resnet=1 ;;
      *)
        echo "Unknown backbone ${backbone} in ${config}." >&2
        exit 1
        ;;
    esac
  done
fi

missing=0
check_one() {
  local name="$1"
  local filename="$2"
  local prefix="$3"
  local path="${CHECKPOINT_DIR}/${filename}"
  if [[ ! -f "${path}" ]]; then
    echo "missing ${name} weights at ${path}" >&2
    missing=1
    return
  fi
  local digest
  digest="$(sha256_hex "${path}")"
  # torchvision names the file with the first 8 hex digits of the sha256.
  if [[ "${digest}" != "${prefix}"* ]]; then
    echo "${path} sha256 ${digest} does not start with the filename hash ${prefix}" >&2
    missing=1
    return
  fi
  echo "${name} ${path} sha256 prefix ${prefix} OK"
}

if [[ "${need_resnet}" -eq 1 ]]; then
  check_one resnet18 resnet18-f37072fd.pth f37072fd
fi
if [[ "${need_efficientnet}" -eq 1 ]]; then
  check_one efficientnet_b0 efficientnet_b0_rwightman-7f5810bc.pth 7f5810bc
fi

if [[ "${missing}" -ne 0 ]]; then
  echo "Pretrained weights are not ready." >&2
  echo "GPU nodes have no internet. Cache them on a CPU compute node:" >&2
  echo "  srun --partition=short --nodes=1 --cpus-per-task=2 --mem=8G --time=00:30:00 --pty /bin/bash" >&2
  echo "  module load anaconda3/2024.06" >&2
  echo "  export PYTHONNOUSERSITE=1" >&2
  echo "  export TORCH_HOME=${TORCH_HOME}" >&2
  echo '  "${CONDA_PREFIX_LSS:-/scratch/$USER/envs/lss}/bin/python" tools/cache_weights.py' >&2
  exit 1
fi
