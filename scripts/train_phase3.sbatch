#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=lss-phase3
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Phase 3 six-camera training. One H200, 8 hour chunks.
# scripts/run_phase3_full.sh and scripts/run_phase3_debug.sh submit a fixed
# chain and set PHASE3_EXTERNAL_CHAIN=1, so this file does not submit a
# further successor. Mail goes to LSS_MAIL_USER, or ${USER}@northeastern.edu.
#
# Walltime sends SIGTERM. train.py saves last.pt and exits 2. DONE means the
# step count is finished. The chunk that writes DONE calls
# scripts/phase2_release_eval.sh, which retargets eval onto this chunk and
# cancels the spare chunks. STOP keeps eval from starting.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to train outside SLURM. Submit with: bash scripts/run_phase3_full.sh" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/scratch/${USER}/lss-phase3}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase3_lss.yaml}"
JOBS_FILE="${PHASE3_JOBS_FILE:-outputs/slurm/phase3-jobs.txt}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
mkdir -p "${CHECKPOINT_DIR}" "${TORCH_HOME}" outputs/slurm

export WANDB_DIR="${CHECKPOINT_DIR}"
if [[ "${WANDB_MODE:-}" != "offline" && "${WANDB_MODE:-}" != "disabled" && "${WANDB_MODE:-}" != "dryrun" ]]; then
  if "${LSS_PYTHON}" -c 'import socket; socket.create_connection(("api.wandb.ai", 443), 5)'; then
    echo "api.wandb.ai is reachable. wandb will log online."
  else
    echo "api.wandb.ai is not reachable from this compute node. Setting WANDB_MODE=offline."
    echo "Upload the offline run from the login node: bash scripts/sync_wandb.sh"
    export WANDB_MODE=offline
  fi
fi

cancel_later_chunks() {
  if [[ ! -f "${JOBS_FILE}" ]]; then
    return 0
  fi
  local line ids part seen
  while IFS= read -r line; do
    case "${line}" in
      LSS_JOBS=*) ;;
      *) continue ;;
    esac
    ids="${line#*=}"
    seen=0
    local IFS=','
    for part in ${ids}; do
      if [[ "${seen}" -eq 1 && -n "${part}" ]]; then
        scancel "${part}" || true
      fi
      if [[ "${part}" == "${SLURM_JOB_ID}" ]]; then
        seen=1
      fi
    done
  done < "${JOBS_FILE}"
}

release_eval() {
  bash scripts/phase2_release_eval.sh "${JOBS_FILE}" "${CHECKPOINT_DIR}" "${SLURM_JOB_ID}"
}

if [[ -f "${CHECKPOINT_DIR}/STOP" ]]; then
  echo "Found ${CHECKPOINT_DIR}/STOP. Not training. The chain stops here."
  cancel_later_chunks
  exit 1
fi

if [[ -f "${CHECKPOINT_DIR}/DONE" ]]; then
  echo "Found ${CHECKPOINT_DIR}/DONE. Training already finished."
  release_eval
  exit 0
fi

CHAIN_JOB=""
if [[ "${PHASE3_EXTERNAL_CHAIN:-0}" != "1" ]]; then
  if NEXT=$(sbatch --dependency=afterany:"${SLURM_JOB_ID}" \
      --job-name="${SLURM_JOB_NAME}" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${CHECKPOINT_DIR}",NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=0,PHASE3_JOBS_FILE="${JOBS_FILE}" \
      --parsable "$0"); then
    CHAIN_JOB="${NEXT}"
    echo "CHAIN_JOB=${CHAIN_JOB}"
  else
    echo "Could not submit the successor. This chunk will still train." >&2
  fi
fi

set +e
"${LSS_PYTHON}" train.py --config "${LSS_CONFIG}"
code=$?
set -e

if [[ -f "${CHECKPOINT_DIR}/DONE" ]]; then
  echo "Reached the configured step count."
  if [[ -n "${CHAIN_JOB}" ]]; then
    scancel "${CHAIN_JOB}" || true
  fi
  release_eval
  exit 0
fi

if [[ "${code}" -eq 0 || "${code}" -eq 2 ]]; then
  echo "Chunk exit ${code} without DONE. The next job resumes from last.pt."
  exit "${code}"
fi

echo "Training failed with exit ${code}. Writing ${CHECKPOINT_DIR}/STOP and stopping the chain."
touch "${CHECKPOINT_DIR}/STOP"
if [[ -n "${CHAIN_JOB}" ]]; then
  scancel "${CHAIN_JOB}" || true
fi
cancel_later_chunks
exit "${code}"
