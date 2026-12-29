#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-profile-step
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Time one six-camera training step on gpu-short. Does not train a run and
# does not write checkpoints. Batches are preloaded so the clock excludes
# the DataLoader. Uses configs/phase4_lss.yaml when the cell-center cache
# is complete, otherwise configs/phase3_lss.yaml. Host memory matches
# training (64G) because this job opens trainval nuScenes and preloads
# 4 batches of 16. gpu-short allows 2 h; torch.compile can take several
# minutes on the first candidate.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to profile outside SLURM. Submit with: sbatch scripts/profile_train_step.sbatch" >&2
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
mkdir -p outputs/slurm "${TORCH_HOME}"

echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"
ARGS=(--steps 8 --warmup 3 --preload 4 --workers 0 --speedups)
if [[ -n "${LSS_CONFIG:-}" ]]; then
  ARGS+=(--config "${LSS_CONFIG}")
fi
"${LSS_PYTHON}" tools/profile_train_step.py "${ARGS[@]}"
