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
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Purpose: one 8-hour Phase 2 front-camera training chunk on one H200.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_JOB_NAME, SLURM_SUBMIT_DIR
#   NUSCENES_ROOT, TORCH_HOME, CHECKPOINT_DIR, LSS_CONFIG
#   PHASE2_EXTERNAL_CHAIN=1 when the launcher already queued the spare chunks
#   WANDB_MODE (offline/disabled/dryrun are left alone)
#   LSS_MAIL_USER, CONDA_PREFIX_LSS
#
# Outputs: last.pt, progress.json, optional DONE or STOP under CHECKPOINT_DIR;
#   wandb runs under CHECKPOINT_DIR/wandb
#
# Chain: scripts/run_phase2_full.sh submits three chunks per run. Later
# chunks are afterany the previous one. A direct sbatch of this file still
# chains its own successor with afterany.
#
# Phase 2 front-camera training. One H200, 8 hour chunks.
# scripts/run_phase2_full.sh submits a fixed chain and sets
# PHASE2_EXTERNAL_CHAIN=1, so this file does not submit a further successor.
# A direct sbatch of this file still chains its own successor.
# Mail goes to LSS_MAIL_USER, or ${USER}@northeastern.edu. Pass --mail-user
# at submit time; #SBATCH lines do not expand shell variables.
#
# Walltime and an external cancel send SIGTERM. train.py saves last.pt and
# exits 2. That is a resume, not a failure: the next chunk starts. A hard
# kill leaves the last save_every checkpoint and also resumes. Any other
# non-zero exit writes STOP and cancels a self-submitted successor. DONE
# means the step count (or the epoch cap) is finished. The chunk that writes
# DONE retargets that run's eval onto itself and cancels the spare chunks.
#
# Stop a direct chain with scancel on CHAIN_JOB, or: touch $CHECKPOINT_DIR/STOP

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to train outside SLURM. Submit with: bash scripts/run_phase2_full.sh" >&2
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
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/scratch/${USER}/lss-phase2-ipm}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase2_front.yaml}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
mkdir -p "${CHECKPOINT_DIR}" "${TORCH_HOME}" outputs/slurm

# Compute nodes often cannot reach the wandb API. Offline runs are written
# under ${CHECKPOINT_DIR}/wandb. Upload them from the login node with
# bash scripts/sync_wandb.sh.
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

# The launcher writes every chunk id before the first one starts. On a real
# failure, cancel the chunks that were queued after this job so they do not
# start. A walltime (exit 2) does not call this; those chunks have to resume.
cancel_later_chunks() {
  local jobs_file="outputs/slurm/phase2-jobs.txt"
  if [[ ! -f "${jobs_file}" ]]; then
    return 0
  fi
  local line ids part seen
  while IFS= read -r line; do
    case "${line}" in
      IPM_JOBS=*|VIEW_JOBS=*) ;;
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
  done < "${jobs_file}"
}

release_eval() {
  bash scripts/phase2_release_eval.sh outputs/slurm/phase2-jobs.txt "${CHECKPOINT_DIR}" "${SLURM_JOB_ID}"
}

# STOP from a previous real failure. Exit 1, cancel later chunks, do not train.
# Eval stays blocked because release_eval refuses to run while STOP exists.
if [[ -f "${CHECKPOINT_DIR}/STOP" ]]; then
  echo "Found ${CHECKPOINT_DIR}/STOP. Not training. The chain stops here."
  cancel_later_chunks
  exit 1
fi

# DONE from an earlier chunk. Spare slots still start because of afterany;
# they release eval again and exit 0 without training.
if [[ -f "${CHECKPOINT_DIR}/DONE" ]]; then
  echo "Found ${CHECKPOINT_DIR}/DONE. Training already finished."
  release_eval
  exit 0
fi

CHAIN_JOB=""
if [[ "${PHASE2_EXTERNAL_CHAIN:-0}" != "1" ]]; then
  # afterany: successor starts after this job ends for any reason.
  if NEXT=$(sbatch --dependency=afterany:"${SLURM_JOB_ID}" \
      --job-name="${SLURM_JOB_NAME}" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${CHECKPOINT_DIR}",NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE2_EXTERNAL_CHAIN=0 \
      --parsable "$0"); then
    CHAIN_JOB="${NEXT}"
    echo "CHAIN_JOB=${CHAIN_JOB}"
    echo "Stop the chain with: scancel ${CHAIN_JOB}"
    echo "Or: touch ${CHECKPOINT_DIR}/STOP"
  else
    echo "Could not submit the successor. This chunk will still train." >&2
  fi
fi

# SLURM cancel sends SIGTERM to the job. Keep the shell alive so train.py can
# finish the current step, save last.pt, and exit 2. A hard kill still leaves
# the last save_every checkpoint, and the next chunk must resume from that.
# The trap forwards TERM/INT to train.py; it does not save from the shell.
train_pid=""
trap 'if [[ -n "${train_pid}" ]]; then kill -TERM "${train_pid}" 2>/dev/null || true; fi' TERM INT

set +e
"${LSS_PYTHON}" train.py --config "${LSS_CONFIG}" &
train_pid=$!
code=0
while true; do
  wait "${train_pid}"
  code=$?
  # wait returns 128+signal when the shell trap interrupts it. Keep waiting
  # until train.py has exited, so a cancel can finish the last.pt save.
  if kill -0 "${train_pid}" 2>/dev/null; then
    continue
  fi
  break
done
set -e
trap - TERM INT

if [[ -f "${CHECKPOINT_DIR}/DONE" ]]; then
  echo "Reached the configured step count."
  if [[ -n "${CHAIN_JOB}" ]]; then
    scancel "${CHAIN_JOB}" || true
  fi
  release_eval
  exit 0
fi

# 0 without DONE should not happen. 2 is the handled walltime or cancel signal.
# 130, 137, and 143 are SIGINT, SIGKILL, and SIGTERM. An external cancel is a
# resume, not a failed run: do not write STOP.
if [[ "${code}" -eq 0 || "${code}" -eq 2 || "${code}" -eq 130 || "${code}" -eq 137 || "${code}" -eq 143 ]]; then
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
