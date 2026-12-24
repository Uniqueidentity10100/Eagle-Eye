#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=lss-train
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Purpose: Phase 1 training on the gpu partition. One H200, 8 hour chunks
# that resubmit themselves so walltime does not end the run.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_SUBMIT_DIR
#   NUSCENES_ROOT (default /scratch/$USER/nuscenes)
#   CHECKPOINT_DIR (default /scratch/$USER/lss-checkpoints)
#   LSS_CONFIG (default configs/default.yaml)
#   LSS_MAIL_USER (default $USER@northeastern.edu), passed as --mail-user
#   CONDA_PREFIX_LSS via scripts/use_lss_python.sh
#
# Outputs: last.pt under CHECKPOINT_DIR; CHAIN_JOB printed for the successor
#
# Chain: standalone Phase 1 chain. At start, unless STOP exists, this queues
# another copy of itself with --dependency=afterany. afterany starts the
# successor after this job exits for any reason, including walltime.
# Phase 2 and Phase 3 use train_phase2.sbatch / train_phase3.sbatch instead.
#
# gpu partition: 1 GPU, 8 hour maximum (Explorer default walltime is 4 hours).
# One H200. Mail goes to LSS_MAIL_USER, or ${USER}@northeastern.edu, passed
# as --mail-user at submit time. From the repo root:
#   mkdir -p outputs/slurm
#   sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/train_gpu.sbatch
# Do not run training on a login node.
#
# The 8 hour limit does not end the run. At start, unless STOP exists, this
# script queues another copy of itself with --dependency=afterany so the
# successor starts after this job exits, succeeds, or hits the walltime.
# train.py auto-resumes from last.pt and also saves on SIGTERM.
#
# Stop the chain:
#   scancel the pending job id printed as CHAIN_JOB
#   or: touch /scratch/$USER/lss-checkpoints/STOP
# A job that sees STOP exits immediately and does not submit a further job.
# If you touch STOP while a job is already running, that job finishes its
# current work; the successor starts, sees STOP, and does not continue.
# scancel CHAIN_JOB if the successor should not start at all.
# Leave last.pt in place if you still want the checkpoint.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to train outside SLURM. Submit with: sbatch scripts/train_gpu.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# Absolute lss interpreter, PYTHONNOUSERSITE=1, and a sys.prefix check.
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/scratch/${USER}/lss-checkpoints}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
mkdir -p "${CHECKPOINT_DIR}" outputs/slurm

# STOP is the operator halt. Exit 0 and do not queue another successor.
if [[ -f "${CHECKPOINT_DIR}/STOP" ]]; then
  echo "Found ${CHECKPOINT_DIR}/STOP. Not training and not resubmitting."
  exit 0
fi

# afterany: successor starts even if this chunk hits walltime or fails.
if NEXT=$(sbatch --dependency=afterany:"${SLURM_JOB_ID}" --mail-user="${MAIL_USER}" --parsable "$0"); then
  echo "CHAIN_JOB=${NEXT}"
  echo "Stop the chain with: scancel ${NEXT}"
  echo "Or: touch ${CHECKPOINT_DIR}/STOP"
else
  echo "Could not submit the successor. This chunk will still train. Resubmit scripts/train_gpu.sbatch after it exits." >&2
fi

"${LSS_PYTHON}" train.py --config "${LSS_CONFIG:-configs/default.yaml}"
