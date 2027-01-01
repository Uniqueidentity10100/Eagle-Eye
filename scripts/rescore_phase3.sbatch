#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-phase3-rescore
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Rescore the Phase 3 checkpoint on the Phase 4 cell-center labels.
# gpu-short, not the login node. Writes a separate eval.json. Does not
# touch /scratch/$USER/lss-phase3/eval.json.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to rescore outside SLURM. Submit with: bash scripts/run_phase3_rescore.sh" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_RUNS_ROOT="${LSS_RUNS_ROOT:-/scratch/${USER}}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase3_rescore_cell.yaml}"
if [[ -z "${CHECKPOINT:-}" ]]; then
  if [[ -f "${HOME}/lss-results/phase3-lss-resnet18/last.pt" ]]; then
    CHECKPOINT="${HOME}/lss-results/phase3-lss-resnet18/last.pt"
  else
    CHECKPOINT="/scratch/${USER}/lss-phase3/last.pt"
  fi
fi
export CHECKPOINT
export RESCORE_DIR="${RESCORE_DIR:-${LSS_RUNS_ROOT}/lss-phase3-rescore-cell}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RESCORE_DIR}}"
export EVAL_JSON="${EVAL_JSON:-${RESCORE_DIR}/eval.json}"
mkdir -p "${TORCH_HOME}" outputs/slurm "${RESCORE_DIR}" "$(dirname "${EVAL_JSON}")"

if [[ "${EVAL_JSON}" == "/scratch/${USER}/lss-phase3/eval.json" || "${EVAL_JSON}" == "$(dirname "${CHECKPOINT}")/eval.json" ]]; then
  echo "Refusing to write the rescore over the original Phase 3 eval.json (${EVAL_JSON})." >&2
  exit 1
fi
if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Phase 3 checkpoint is missing: ${CHECKPOINT}" >&2
  exit 1
fi

# shellcheck disable=SC1091
source scripts/label_cache_check.sh
set +e
run_label_cache_check "${LSS_PYTHON}" "${LSS_CONFIG}"
cache_rc=$?
set -e
if [[ "${cache_rc}" -eq 2 ]]; then
  echo "Phase 4 cell-center cache is not complete. Not scoring, and not rasterizing on the fly." >&2
  exit 1
elif [[ "${cache_rc}" -eq 1 ]]; then
  echo "Phase 4 cell-center cache manifest does not match this config. Not scoring." >&2
  exit 1
elif [[ "${cache_rc}" -ne 0 ]]; then
  echo "Phase 4 cell-center cache check failed. Not scoring." >&2
  exit 1
fi

"${LSS_PYTHON}" eval.py --config "${LSS_CONFIG}" --checkpoint "${CHECKPOINT}"
