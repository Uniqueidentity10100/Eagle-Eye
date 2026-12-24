#!/bin/bash
# Purpose: submit the Phase 3 four-sample overfit from an Explorer login node.
#
# Inputs / env:
#   NUSCENES_ROOT, TORCH_HOME, LSS_MAIL_USER
#   Requires configs/phase3_overfit.yaml, v1.0-mini metadata, sbatch, and
#   cached ImageNet weights
#
# Outputs: one gpu-short job id. Logs: outputs/slurm/lss-phase3-overfit-<id>.out
#
# Chain: login-node launcher only. The job itself is scripts/overfit_phase3.sbatch.
# Mini labels live under lss-bev-cache/v1.0-mini, not the trainval cache.
#
# Submit the Phase 3 four-sample overfit from an Explorer login node.
#
#   bash scripts/run_phase3_overfit.sh
#
# This script only checks files and calls sbatch. The weight check is bash
# only, because the login node kills heavy Python. Training runs on gpu-short.

set -euo pipefail
cd "$(dirname "$0")/.."

NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
CONFIG="configs/phase3_overfit.yaml"
CKPT="/scratch/${USER}/lss-phase3-overfit"

echo "Phase 3 overfit"
echo "  4 v1.0-mini samples, 2000 steps, six cameras"
echo "  This script only submits jobs. It does not train on this node."
echo

if [[ ! -f "${CONFIG}" ]]; then
  echo "Run this from the Eagle Eye repo root. Missing ${CONFIG}." >&2
  exit 1
fi
if [[ ! -d "${NUSCENES_ROOT}/v1.0-mini" ]]; then
  echo "v1.0-mini metadata is missing under ${NUSCENES_ROOT}." >&2
  echo "No jobs were submitted." >&2
  exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch was not found. Run this on an Explorer login node." >&2
  exit 1
fi

mkdir -p outputs/slurm
export TORCH_HOME
# Bash-only: login node must not start Python for the weight check.
if ! bash scripts/check_pretrained_weights.sh "${CONFIG}"; then
  echo "No jobs were submitted." >&2
  exit 1
fi

JOB="$(sbatch --parsable \
  --job-name=lss-phase3-overfit \
  --mail-user="${MAIL_USER}" \
  --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${CONFIG}",CHECKPOINT_DIR="${CKPT}" \
  scripts/overfit_phase3.sbatch)"
JOB="${JOB%%;*}"

echo "Submitted overfit ${JOB}"
echo "  tail -f outputs/slurm/lss-phase3-overfit-${JOB}.out"
echo "The job prints frustum coverage, trains 2000 steps, then scores the 4 samples."
echo "Mini labels live under /scratch/${USER}/lss-bev-cache/v1.0-mini, not the trainval cache."
