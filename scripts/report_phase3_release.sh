#!/bin/bash
# Purpose: print the real SLURM state of a Phase 3 debug chain so a person
# can confirm eval-release fired. Unit tests stub scontrol; this asks sacct.
#
# Inputs / env:
#   $1 jobs file (default outputs/slurm/phase3-debug-jobs.txt)
#   Needs LSS_JOBS and EVAL_LSS_JOB in that file
#
# Outputs: sacct tables on stdout. Exit 1 if the jobs file or those keys
#   are missing.
#
# Chain: run after scripts/run_phase3_debug.sh, once the first chunk log
# says it reached the step count. Expect spare chunks CANCELLED and eval
# Start shortly after the DONE chunk End.
#
# Print the real SLURM state of a Phase 3 debug chain.
# Fake scontrol was used in the unit tests. This asks sacct.
#
#   bash scripts/report_phase3_release.sh outputs/slurm/phase3-debug-jobs.txt
#
# Expect the spare chunks to be CANCELLED, and the eval Start time to fall
# just after the chunk that wrote DONE, not after the last spare slot.

set -euo pipefail
cd "$(dirname "$0")/.."

jobs_file="${1:-outputs/slurm/phase3-debug-jobs.txt}"
if [[ ! -f "${jobs_file}" ]]; then
  echo "Missing ${jobs_file}. Submit the debug chain first." >&2
  exit 1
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

chunk_ids="$(field LSS_JOBS)"
eval_id="$(field EVAL_LSS_JOB)"
if [[ -z "${chunk_ids}" || -z "${eval_id}" ]]; then
  echo "${jobs_file} is missing LSS_JOBS or EVAL_LSS_JOB." >&2
  exit 1
fi

IFS=',' read -r -a chunks <<< "${chunk_ids}"
echo "Phase 3 eval-release check"
echo "  jobs file  ${jobs_file}"
echo "  chunks     ${chunk_ids}"
echo "  eval       ${eval_id}"
echo
echo "sacct state of every chunk, including the spare chunks:"
sacct -j "${chunk_ids}" --format=JobID,JobName%20,State,ExitCode,Start,End,Elapsed -P
echo
echo "eval start time:"
sacct -j "${eval_id}" --format=JobID,JobName%20,State,ExitCode,Start,End,Elapsed -P
echo
echo "Read it like this:"
echo "  The chunk that wrote DONE is COMPLETED."
echo "  Later spare chunks are CANCELLED, not COMPLETED after an empty 8-hour slot."
echo "  Eval Start is shortly after that DONE chunk End, and eval State is not PENDING on the last spare."
