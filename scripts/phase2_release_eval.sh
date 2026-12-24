#!/bin/bash
# Purpose: when a Phase 2 or Phase 3 run writes DONE, point that run's eval
# at this chunk and cancel the spare chunks. Eval must not start after STOP.
#
# Inputs / env:
#   $1 JOBS_FILE  $2 CHECKPOINT_DIR  $3 JOB_ID (the chunk that just finished)
#   scontrol and scancel come from PATH so a unit test can stub them
#
# Outputs: scontrol update of the eval job's Dependency to afterok:JOB_ID;
#   scancel of later chunk ids. Exit 0 even when it refuses to release, so a
#   missing marker does not fail the training chunk.
#
# Chain: train_phase2.sbatch and train_phase3.sbatch call this after DONE.
# The launcher first submits eval afterok the last spare chunk. Without this
# retarget, eval would wait for those empty walltime slots.
#
# When a Phase 2 or Phase 3 run writes DONE, point that run's eval at this
# chunk and cancel the spare chunks. Eval must not start after STOP.
#
#   bash scripts/phase2_release_eval.sh JOBS_FILE CHECKPOINT_DIR JOB_ID
#
# Phase 2 jobs files name IPM_DIR / VIEW_DIR. Phase 3 names LSS_DIR.
#
# The launcher writes JOBS_FILE before training can finish. scontrol and
# scancel are taken from PATH so a test can stub them.

set -euo pipefail

jobs_file="${1:?jobs file is required}"
ckpt="${2:?checkpoint dir is required}"
job_id="${3:?job id is required}"

# STOP means a real failure. Do not let eval start, and do not cancel spares
# here (the failing chunk already cancelled later chunks).
if [[ -f "${ckpt}/STOP" ]]; then
  echo "STOP is present in ${ckpt}. Not releasing eval."
  exit 0
fi
# DONE is the only success marker. A walltime resume has neither STOP nor DONE.
if [[ ! -f "${ckpt}/DONE" ]]; then
  echo "DONE is missing in ${ckpt}. Not releasing eval."
  exit 0
fi
if [[ ! -f "${jobs_file}" ]]; then
  echo "No jobs file at ${jobs_file}. Spare chunks cannot be named." >&2
  exit 0
fi

field() {
  local key="$1"
  local line
  while IFS= read -r line; do
    case "${line}" in
      "${key}="*)
        printf '%s\n' "${line#*=}"
        return 0
        ;;
    esac
  done < "${jobs_file}"
  printf '\n'
}

ipm_dir="$(field IPM_DIR)"
view_dir="$(field VIEW_DIR)"
lss_dir="$(field LSS_DIR)"
run=""
if [[ -n "${ipm_dir}" && "${ckpt}" == "${ipm_dir}" ]]; then
  run="ipm"
  chunk_ids="$(field IPM_JOBS)"
  eval_id="$(field EVAL_IPM_JOB)"
elif [[ -n "${view_dir}" && "${ckpt}" == "${view_dir}" ]]; then
  run="view"
  chunk_ids="$(field VIEW_JOBS)"
  eval_id="$(field EVAL_VIEW_JOB)"
elif [[ -n "${lss_dir}" && "${ckpt}" == "${lss_dir}" ]]; then
  run="lss"
  chunk_ids="$(field LSS_JOBS)"
  eval_id="$(field EVAL_LSS_JOB)"
else
  echo "Checkpoint dir ${ckpt} is not a run named in ${jobs_file}." >&2
  exit 0
fi

updated=0
if [[ -n "${eval_id}" ]]; then
  # afterok this finished chunk, not the last spare. Eval can start as soon
  # as this job exits 0.
  if scontrol update "JobId=${eval_id}" "Dependency=afterok:${job_id}"; then
    echo "Eval ${eval_id} now depends on finished ${run} chunk ${job_id}."
    updated=1
  else
    echo "Could not retarget eval ${eval_id} onto chunk ${job_id}. Leaving spare chunks in place so the original afterok dependency can still fire." >&2
  fi
else
  echo "No eval job id for ${run} in ${jobs_file}."
  updated=1
fi

# If retarget failed, leave the spare chunks so the original afterok last
# chunk dependency can still start eval.
if [[ "${updated}" -ne 1 ]]; then
  exit 0
fi

IFS=',' read -r -a chunks <<< "${chunk_ids}"
seen=0
for part in "${chunks[@]}"; do
  # Cancel only chunks queued after this job. Earlier chunks already ran.
  if [[ "${seen}" -eq 1 && -n "${part}" ]]; then
    echo "Cancel spare ${run} chunk ${part}."
    scancel "${part}" || true
  fi
  if [[ "${part}" == "${job_id}" ]]; then
    seen=1
  fi
done
