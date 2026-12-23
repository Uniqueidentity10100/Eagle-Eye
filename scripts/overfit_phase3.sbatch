#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-phase3-overfit
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Four-sample Phase 3 overfit. gpu-short, not the login node.
# scripts/run_phase3_overfit.sh submits this file.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to overfit outside SLURM. Submit with: bash scripts/run_phase3_overfit.sh" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/scratch/${USER}/lss-phase3-overfit}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase3_overfit.yaml}"
mkdir -p "${CHECKPOINT_DIR}" "${TORCH_HOME}" outputs/slurm

"${LSS_PYTHON}" tools/frustum_coverage.py --config "${LSS_CONFIG}"
"${LSS_PYTHON}" train.py --config "${LSS_CONFIG}" --max-steps 2000 --no-resume
"${LSS_PYTHON}" eval.py --config "${LSS_CONFIG}" --checkpoint "${CHECKPOINT_DIR}/last.pt"
