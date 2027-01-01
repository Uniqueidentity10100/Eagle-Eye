#!/bin/bash
# Submit the Phase 3 cell-center rescore from an Explorer login node.
#
#   bash scripts/run_phase3_rescore.sh
#
# This script only checks files and calls sbatch. It does not score and it
# does not rasterize labels. The Phase 4 cache must already be complete.

set -euo pipefail
cd "$(dirname "$0")/.."

NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
LSS_CONFIG="configs/phase3_rescore_cell.yaml"
if [[ -z "${CHECKPOINT:-}" ]]; then
  if [[ -f "${HOME}/lss-results/phase3-lss-resnet18/last.pt" ]]; then
    CHECKPOINT="${HOME}/lss-results/phase3-lss-resnet18/last.pt"
  else
    CHECKPOINT="/scratch/${USER}/lss-phase3/last.pt"
  fi
fi
LSS_RUNS_ROOT="${LSS_RUNS_ROOT:-/scratch/${USER}}"
RESCORE_DIR="${RESCORE_DIR:-${LSS_RUNS_ROOT}/lss-phase3-rescore-cell}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"

echo "Phase 3 rescore on cell-center labels"
echo "  checkpoint ${CHECKPOINT}"
echo "  cache from ${LSS_CONFIG}"
echo "  writes ${RESCORE_DIR}/eval.json"
echo "  leaves /scratch/${USER}/lss-phase3/eval.json and the phase3-lss-resnet18 row in place"
echo "  This script only submits jobs. It does not score on this node."
echo

# shellcheck disable=SC1091
source scripts/check_runs_root.sh
if ! check_runs_root; then
  exit 1
fi

if [[ ! -f "${LSS_CONFIG}" ]]; then
  echo "Run this from the Eagle Eye repo root. Missing ${LSS_CONFIG}." >&2
  exit 1
fi
if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Phase 3 checkpoint is missing: ${CHECKPOINT}" >&2
  echo "No jobs were submitted." >&2
  exit 1
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Conda env is missing at ${CONDA} (no bin/python)." >&2
  echo "No jobs were submitted." >&2
  exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch was not found. Run this on an Explorer login node." >&2
  exit 1
fi

mkdir -p outputs/slurm
export NUSCENES_ROOT
export PYTHONNOUSERSITE=1
export LSS_RUNS_ROOT

# shellcheck disable=SC1091
source scripts/label_cache_check.sh
set +e
run_label_cache_check "${PYTHON}" "${LSS_CONFIG}"
cache_rc=$?
set -e
if [[ "${cache_rc}" -eq 2 ]]; then
  echo "Phase 4 cell-center cache is not complete. Build it with bash scripts/run_phase4_full.sh first." >&2
  echo "No jobs were submitted. Labels are not rasterized on the fly." >&2
  exit 1
elif [[ "${cache_rc}" -eq 1 ]]; then
  echo "Phase 4 cell-center cache manifest does not match this config. No jobs were submitted." >&2
  exit 1
elif [[ "${cache_rc}" -ne 0 ]]; then
  echo "Phase 4 cell-center cache check failed. No jobs were submitted." >&2
  exit 1
fi

EVAL_JOB="$(sbatch --parsable \
  --job-name=lss-phase3-rescore \
  --mail-user="${MAIL_USER}" \
  --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT="${CHECKPOINT}",CHECKPOINT_DIR="${RESCORE_DIR}",RESCORE_DIR="${RESCORE_DIR}",EVAL_JSON="${RESCORE_DIR}/eval.json",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}" \
  scripts/rescore_phase3.sbatch)"
EVAL_JOB="${EVAL_JOB%%;*}"
COLLECT_JOB="$(sbatch --parsable \
  --dependency=afterok:"${EVAL_JOB}" \
  --job-name=lss-phase3-rescore-collect \
  --export=ALL,LSS_EVAL_JSON="${RESCORE_DIR}/eval.json",LSS_CONFIG="${LSS_CONFIG}" \
  scripts/collect_phase3_rescore.sbatch)"
COLLECT_JOB="${COLLECT_JOB%%;*}"

echo
echo "Submitted:"
echo "  eval       ${EVAL_JOB}    gpu-short, Phase 3 checkpoint, cell-center labels, fp32 geometry"
echo "  collect    ${COLLECT_JOB}    appends 'phase3-lss-resnet18 rescored, cell-center labels'"
echo "  squeue -u ${USER}"
