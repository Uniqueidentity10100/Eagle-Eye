# Run the login-node label-cache check and classify the exit code.
# Source this file, then:
#   run_label_cache_check "${PYTHON}" "${CONFIG}"
#   cache_rc=$?
# 0 complete, 1 manifest mismatch, 2 incomplete, 3 check killed or errored.
# Only exit 2 may start a cache build.

run_label_cache_check() {
  local python="$1"
  local config="$2"
  local rc=0
  local errexit=0
  case $- in
    *e*) errexit=1 ;;
  esac
  set +e
  "${python}" tools/check_label_cache.py --config "${config}"
  rc=$?
  if [[ "${errexit}" -eq 1 ]]; then
    set -e
  fi
  if [[ "${rc}" -eq 0 || "${rc}" -eq 1 || "${rc}" -eq 2 ]]; then
    return "${rc}"
  fi
  echo "Label cache check failed (exit ${rc}). This is not an incomplete cache." >&2
  if [[ "${rc}" -eq 137 || "${rc}" -eq 143 ]]; then
    echo "The check was killed. Do not treat that as a missing cache, and do not start a cache build." >&2
  fi
  return 3
}
