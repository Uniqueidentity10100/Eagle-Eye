#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=lss-phase2
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=YOUR_EMAIL@northeastern.edu
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Phase 2 front-camera training on the same auto-resume chain as Phase 1.
# One H200, 8 hour chunks. From the repo root, after labels are cached:
#   mkdir -p outputs/slurm
#   sbatch scripts/train_phase2.sbatch
# View transformer instead of IPM:
#   LSS_CONFIG=configs/phase2_view.yaml CHECKPOINT_DIR=/scratch/$USER/lss-phase2-view \
#     sbatch scripts/train_phase2.sbatch
# Stop the chain with scancel on CHAIN_JOB, or touch $CHECKPOINT_DIR/STOP.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to train outside SLURM. Submit with: sbatch scripts/train_phase2.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source activate "${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/scratch/${USER}/lss-phase2-ipm}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase2_front.yaml}"
mkdir -p "${CHECKPOINT_DIR}" "${TORCH_HOME}" outputs/slurm

if [[ -f "${CHECKPOINT_DIR}/STOP" ]]; then
  echo "Found ${CHECKPOINT_DIR}/STOP. Not training and not resubmitting."
  exit 0
fi

if NEXT=$(sbatch --dependency=afterany:"${SLURM_JOB_ID}" --parsable "$0"); then
  echo "CHAIN_JOB=${NEXT}"
  echo "Stop the chain with: scancel ${NEXT}"
  echo "Or: touch ${CHECKPOINT_DIR}/STOP"
else
  echo "Could not submit the successor. This chunk will still train. Resubmit scripts/train_phase2.sbatch after it exits." >&2
fi

python train.py --config "${LSS_CONFIG}"
