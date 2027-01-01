#!/bin/bash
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

if [[ -f "${ckpt}/STOP" ]]; then
  echo "STOP is present in ${ckpt}. Not releasing eval."
  exit 0
fi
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
  if scontrol update "JobId=${eval_id}" "Dependency=afterok:${job_id}"; then
    echo "Eval ${eval_id} now depends on finished ${run} chunk ${job_id}."
    updated=1
  else
    echo "Could not retarget eval ${eval_id} onto chunk ${job_id}. Leaving spare chunks in place so the original afterok dependency can still fire." >&2
  fi
else
  # A partial jobs file can name the chunks and leave EVAL_LSS_JOB empty.
  # That is not a training failure. Spare chunks can still be cancelled.
  echo "No eval job id for ${run} in ${jobs_file}."
  updated=1
fi

if [[ "${updated}" -ne 1 ]]; then
  exit 0
fi

IFS=',' read -r -a chunks <<< "${chunk_ids}"
seen=0
for part in "${chunks[@]}"; do
  if [[ "${seen}" -eq 1 && -n "${part}" ]]; then
    echo "Cancel spare ${run} chunk ${part}."
    scancel "${part}" || true
  fi
  if [[ "${part}" == "${job_id}" ]]; then
    seen=1
  fi
done
