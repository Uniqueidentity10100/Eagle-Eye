#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-debug
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# gpu-short is the 2-hour, higher-priority debug partition (Explorer default
# walltime is 1 hour, maximum is 2). One H200. Mail goes to LSS_MAIL_USER, or
# ${USER}@northeastern.edu, passed as --mail-user at submit time. From the
# repo root, create the log directory first:
#   mkdir -p outputs/slurm
#   sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/debug_gpu_short.sbatch
# Do not execute this on a login node. The guard below refuses a bare bash run.
#
# LSS_DUMMY=1 runs five synthetic steps when nuScenes is not on disk yet.
# Without it, the job checks v1.0-mini metadata and runs 20 debug steps.
# A last.pt in the checkpoint dir is resumed automatically.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to run outside SLURM. Submit with: sbatch scripts/debug_gpu_short.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/scratch/${USER}/lss-checkpoints-debug}"
mkdir -p "${CHECKPOINT_DIR}" outputs/slurm

if [[ "${LSS_DUMMY:-0}" == "1" ]]; then
  "${LSS_PYTHON}" train.py --config configs/debug.yaml --dummy --steps 5
else
  "${LSS_PYTHON}" tools/check_layout.py --root "${NUSCENES_ROOT}" --version v1.0-mini
  "${LSS_PYTHON}" train.py --config configs/debug.yaml --max-steps 20
fi
