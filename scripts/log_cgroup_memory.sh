#!/bin/bash
# Print the job cgroup peak memory and MaxRSS. MaxRSS over-counts shared pages.
# Prefer memory.peak (cgroup v2). Fall back to memory.max_usage_in_bytes (cgroup v1).
# LSS_CGROUP_DIR overrides the search path, which the unit test uses.

set -euo pipefail

bytes_from() {
  local path="$1"
  local raw
  raw="$(tr -d '[:space:]' < "${path}")"
  if [[ "${raw}" =~ ^[0-9]+$ ]]; then
    printf '%s' "${raw}"
    return 0
  fi
  return 1
}

print_cgroup_peak() {
  local dir="$1"
  local value=""
  if [[ -r "${dir}/memory.peak" ]] && value="$(bytes_from "${dir}/memory.peak")"; then
    echo "cgroup memory.peak ${value} bytes from ${dir}/memory.peak"
    return 0
  fi
  if [[ -r "${dir}/memory.max_usage_in_bytes" ]] && value="$(bytes_from "${dir}/memory.max_usage_in_bytes")"; then
    echo "cgroup memory.max_usage_in_bytes ${value} bytes from ${dir}/memory.max_usage_in_bytes"
    return 0
  fi
  return 1
}

cgroup_dirs=()
if [[ -n "${LSS_CGROUP_DIR:-}" ]]; then
  cgroup_dirs+=("${LSS_CGROUP_DIR}")
else
  if [[ -r /proc/self/cgroup ]]; then
    while IFS= read -r line; do
      # cgroup v2: 0::/path
      if [[ "${line}" == 0::* ]]; then
        rel="${line#0::}"
        if [[ "${rel}" == "/" ]]; then
          cgroup_dirs+=("/sys/fs/cgroup")
        else
          cgroup_dirs+=("/sys/fs/cgroup${rel}")
        fi
      fi
      # cgroup v1: hierarchy:memory:/path
      case "${line}" in
        *:memory:*)
          rel="${line##*:}"
          cgroup_dirs+=("/sys/fs/cgroup/memory${rel}")
          ;;
      esac
    done < /proc/self/cgroup
  fi
  cgroup_dirs+=("/sys/fs/cgroup" "/sys/fs/cgroup/memory")
fi

found=0
seen=""
for dir in "${cgroup_dirs[@]}"; do
  case " ${seen} " in
    *" ${dir} "*) continue ;;
  esac
  seen="${seen} ${dir}"
  if print_cgroup_peak "${dir}"; then
    found=1
    break
  fi
done
if [[ "${found}" -eq 0 ]]; then
  echo "cgroup peak memory is not available: neither memory.peak nor memory.max_usage_in_bytes is present."
fi

if command -v sstat >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
  rss="$(sstat -j "${SLURM_JOB_ID}.batch" --format=MaxRSS -n -P 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ -n "${rss}" && "${rss}" != "MaxRSS" ]]; then
    echo "MaxRSS ${rss} from sstat (shared pages counted in each process)"
  else
    echo "MaxRSS from sstat is not available yet. sacct MaxRSS after the job ends still over-counts shared pages."
  fi
elif [[ -r /proc/self/status ]]; then
  hwm="$(awk '/^VmHWM:/ {print $2 " " $3}' /proc/self/status)"
  echo "MaxRSS VmHWM ${hwm} from /proc/self/status (this process only; shared pages over-count across workers)"
else
  echo "MaxRSS is not available on this machine."
fi
