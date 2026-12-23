#!/bin/bash
# Refuse to launch training if the ImageNet weights are not already cached.
# GPU nodes have no outbound internet. This script only hashes files that
# should already be under TORCH_HOME. It does not download.
#
#   bash scripts/check_pretrained_weights.sh configs/phase2_front.yaml configs/phase2_view.yaml
#
# Phase 3 should call this same script before sbatch.

set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONNOUSERSITE=1
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export TORCH_HOME

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing interpreter ${PYTHON}." >&2
  echo "Create the env on a CPU compute node; see requirements/README.md." >&2
  exit 1
fi

args=(tools/cache_weights.py --check --torch-home "${TORCH_HOME}")
for config in "$@"; do
  args+=(--config "${config}")
done
if [[ $# -eq 0 ]]; then
  args+=(--config configs/phase2_front.yaml --config configs/phase2_view.yaml)
fi

"${PYTHON}" "${args[@]}"
