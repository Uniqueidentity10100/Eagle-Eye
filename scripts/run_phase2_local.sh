#!/bin/bash
# Local Phase 2 run. No SLURM. Label cache, IPM, view transformer, eval, results.
#
#   bash scripts/run_phase2_local.sh
#
# Defaults to configs/phase2_local.yaml and configs/phase2_local_view.yaml
# on v1.0-mini. Training resumes from last.pt. Ctrl+C saves last.pt and stops
# the chain; run the same command again to continue.
#
# Optional:
#   NUSCENES_ROOT=/path/to/nuscenes
#   LSS_LOCAL_BLOBS=1-2          # trainval subset; needs metadata + those blobs
#   LSS_MAX_VAL_SAMPLES=200      # fixed val subset
#   LSS_LOCAL_STEPS=4000

set -euo pipefail
cd "$(dirname "$0")/.."

IPM_CONFIG="configs/phase2_local.yaml"
VIEW_CONFIG="configs/phase2_local_view.yaml"
IPM_DIR="outputs/local/ipm"
VIEW_DIR="outputs/local/view"
LOG_DIR="outputs/local/logs"
CACHE_DIR="outputs/local/bev-cache"

if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PY="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PY="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "python was not found. Create the Mac env first:" >&2
  echo "  conda env create -f requirements/environment-mac.yml" >&2
  echo "  conda activate lss-mac" >&2
  exit 1
fi

find_root() {
  if [[ -n "${NUSCENES_ROOT:-}" ]]; then
    printf '%s\n' "${NUSCENES_ROOT}"
    return
  fi
  local candidate
  for candidate in \
    "${HOME}/nuscenes" \
    "$(pwd)/../nuscenes-data" \
    "$(pwd)/data/nuscenes"
  do
    if [[ -d "${candidate}/v1.0-mini" || -d "${candidate}/v1.0-trainval" ]]; then
      printf '%s\n' "${candidate}"
      return
    fi
  done
  printf '%s\n' "${HOME}/nuscenes"
}

NUSCENES_ROOT="$(find_root)"
export NUSCENES_ROOT
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1

mkdir -p "${LOG_DIR}" "${IPM_DIR}" "${VIEW_DIR}" "${CACHE_DIR}" outputs/local

echo "Phase 2 local run"
echo "  disk"
df -h . "${NUSCENES_ROOT}" 2>/dev/null || df -h .
if command -v sysctl >/dev/null 2>&1; then
  mem_bytes="$(sysctl -n hw.memsize 2>/dev/null || true)"
  if [[ -n "${mem_bytes}" ]]; then
    echo "  memory $((mem_bytes / 1024 / 1024 / 1024)) GB"
  fi
fi
echo "  python ${PY}"
echo "  data   ${NUSCENES_ROOT}"
echo "  cache  ${CACHE_DIR}"
echo "  ipm    ${IPM_CONFIG} -> ${IPM_DIR}"
echo "  view   ${VIEW_CONFIG} -> ${VIEW_DIR}"
echo "  SLURM scripts are not used."
echo

if ! "${PY}" -c 'import torch, cv2, nuscenes, yaml, tqdm' >/dev/null 2>&1; then
  echo "This Python cannot import torch, OpenCV, nuscenes-devkit, PyYAML, and tqdm." >&2
  echo "Create and activate the Mac env, then rerun:" >&2
  echo "  conda env create -f requirements/environment-mac.yml" >&2
  echo "  conda activate lss-mac" >&2
  echo "  bash scripts/run_phase2_local.sh" >&2
  exit 1
fi

"${PY}" tools/local_preflight.py --config "${IPM_CONFIG}" --root "${NUSCENES_ROOT}"

set +e
"${PY}" tools/check_label_cache.py --config "${IPM_CONFIG}"
cache_rc=$?
set -e
if [[ "${cache_rc}" -eq 0 ]]; then
  echo "Label cache is already complete."
elif [[ "${cache_rc}" -eq 2 ]]; then
  echo "Writing the label cache."
  "${PY}" tools/precompute_labels.py --config "${IPM_CONFIG}" --split train | tee "${LOG_DIR}/cache-train.log"
  "${PY}" tools/precompute_labels.py --config "${IPM_CONFIG}" --split val | tee "${LOG_DIR}/cache-val.log"
  "${PY}" tools/finalize_label_cache.py --config "${IPM_CONFIG}" | tee "${LOG_DIR}/cache-finalize.log"
else
  echo "Label cache manifest does not match this config. Delete ${CACHE_DIR} and rerun." >&2
  exit 1
fi

run_train() {
  local name="$1"
  local config="$2"
  local ckpt="$3"
  if [[ -f "${ckpt}/DONE" ]]; then
    echo "${name} already has ${ckpt}/DONE. Skipping training."
    return 0
  fi
  echo "Training ${name}. Resume is automatic from ${ckpt}/last.pt."
  echo "Ctrl+C saves last.pt. Closing the lid pauses the process; if it dies, rerun this script."
  set +e
  CHECKPOINT_DIR="${ckpt}" "${PY}" train.py --config "${config}" 2>&1 | tee -a "${LOG_DIR}/${name}.log"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ "${rc}" -eq 2 ]]; then
    echo "${name} stopped after saving ${ckpt}/last.pt. Rerun bash scripts/run_phase2_local.sh to resume." >&2
    exit 2
  fi
  if [[ "${rc}" -ne 0 ]]; then
    echo "${name} training failed with exit ${rc}. See ${LOG_DIR}/${name}.log" >&2
    exit "${rc}"
  fi
}

run_eval() {
  local name="$1"
  local config="$2"
  local ckpt="$3"
  echo "Evaluating ${name}."
  CHECKPOINT_DIR="${ckpt}" EVAL_JSON="${ckpt}/eval.json" \
    "${PY}" eval.py --config "${config}" --checkpoint "${ckpt}/last.pt" | tee "${LOG_DIR}/eval-${name}.log"
}

run_train ipm "${IPM_CONFIG}" "${IPM_DIR}"
run_train view "${VIEW_CONFIG}" "${VIEW_DIR}"
run_eval ipm "${IPM_CONFIG}" "${IPM_DIR}"
run_eval view "${VIEW_CONFIG}" "${VIEW_DIR}"

"${PY}" tools/collect_phase2_results.py \
  --ipm "${IPM_DIR}/eval.json" \
  --view "${VIEW_DIR}/eval.json" \
  --output results/results.md

echo
echo "Local Phase 2 finished."
echo "  results table  results/results.md"
echo "  ipm eval       ${IPM_DIR}/eval.json"
echo "  view eval      ${VIEW_DIR}/eval.json"
echo "Rows are marked [local <device> <subset>] so they are not full-dataset scores."
echo "Progress: bash scripts/status_phase2_local.sh"
