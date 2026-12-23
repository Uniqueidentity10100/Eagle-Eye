#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-phase2-eval
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Val-split IoU for a Phase 2 checkpoint. gpu-short, so this does not run on
# a login node. From the repo root, after training has written last.pt:
#   mkdir -p outputs/slurm
#   sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/eval_phase2.sbatch
# View transformer instead of IPM:
#   LSS_CONFIG=configs/phase2_view.yaml \
#   CHECKPOINT=/scratch/$USER/lss-phase2-view/last.pt \
#     sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/eval_phase2.sbatch

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to evaluate outside SLURM. Submit with: sbatch scripts/eval_phase2.sbatch" >&2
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
export LSS_CONFIG="${LSS_CONFIG:-configs/phase2_front.yaml}"
export CHECKPOINT="${CHECKPOINT:-/scratch/${USER}/lss-phase2-ipm/last.pt}"
export EVAL_JSON="${EVAL_JSON:-$(dirname "${CHECKPOINT}")/eval.json}"
mkdir -p "${TORCH_HOME}" outputs/slurm "$(dirname "${EVAL_JSON}")"

"${LSS_PYTHON}" eval.py --config "${LSS_CONFIG}" --checkpoint "${CHECKPOINT}"
