#!/bin/bash
# Confirm LSS_RUNS_ROOT can hold new run files. Existing scratch files can
# still be readable when the quota rejects a new file or directory.
#
#   source scripts/check_runs_root.sh
#   check_runs_root
#
# Dry-run launchers skip this check so a login-node preview does not write.

check_runs_root() {
  local root="${LSS_RUNS_ROOT:-/scratch/${USER}}"
  local probe_dir="${root}/.lss-runs-preflight-$$"
  local probe_file="${probe_dir}/probe"
  if ! mkdir -p "${root}"; then
    echo "Cannot write run outputs under ${root}. Disk quota exceeded or the directory is not writable." >&2
    echo "No jobs were submitted." >&2
    return 1
  fi
  if ! mkdir "${probe_dir}"; then
    echo "Cannot write run outputs under ${root}. Disk quota exceeded or the directory is not writable." >&2
    echo "No jobs were submitted." >&2
    return 1
  fi
  if ! touch "${probe_file}"; then
    rmdir "${probe_dir}" 2>/dev/null || true
    echo "Cannot write run outputs under ${root}. Disk quota exceeded or the directory is not writable." >&2
    echo "No jobs were submitted." >&2
    return 1
  fi
  if ! rm -f "${probe_file}" || ! rmdir "${probe_dir}"; then
    echo "Wrote a quota probe under ${root} but could not remove it." >&2
    echo "No jobs were submitted." >&2
    return 1
  fi
  echo "Run-output root ${root} is writable."
}
