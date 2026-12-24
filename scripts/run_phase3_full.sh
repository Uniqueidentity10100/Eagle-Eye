#!/bin/bash
# Purpose: submit the Phase 3 six-camera trainval chain from an Explorer
# login node. Checks files and calls sbatch. Does not train on this node.
#
# Inputs / env:
#   NUSCENES_ROOT, CONDA_PREFIX_LSS, TORCH_HOME, LSS_MAIL_USER
#   Requires configs/phase3_lss.yaml, CAM_FRONT and CAM_BACK, the lss env,
#   sbatch, cached ImageNet weights, and a matching label manifest
#
# Outputs: job ids on stdout and in outputs/slurm/phase3-jobs.txt
#
# Chain:
#   optional cache array -> finalize afterok (same Phase 2 label cache) ->
#   three 8 h gpu chunks (later chunks afterany) -> eval afterok the last
#   chunk (DONE retargets eval and cancels spares) -> collect afterok eval.
#
# Submit the Phase 3 six-camera trainval chain from an Explorer login node.
#
#   bash scripts/run_phase3_full.sh
#
# This script only checks files and calls sbatch. It does not train.
# Cached ImageNet weights are required before any submit.

set -euo pipefail
cd "$(dirname "$0")/.."

CHUNKS=3
NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
LSS_DIR="/scratch/${USER}/lss-phase3"
LSS_CONFIG="configs/phase3_lss.yaml"
JOBS_FILE="outputs/slurm/phase3-jobs.txt"

echo "Phase 3 trainval"
echo "  six cameras, batch 16, 35180 steps, lr 2e-4, one H200"
echo "  Queuing ${CHUNKS} chained 8-hour jobs so a walltime or cancel can resume."
echo "  This script only submits jobs. It does not train on this node."
echo "  Mail: ${MAIL_USER}"
echo

if [[ ! -f "${LSS_CONFIG}" ]]; then
  echo "Run this from the Eagle Eye repo root. Missing ${LSS_CONFIG}." >&2
  exit 1
fi

if [[ ! -d "${NUSCENES_ROOT}/samples/CAM_FRONT" || ! -d "${NUSCENES_ROOT}/samples/CAM_BACK" ]]; then
  echo "nuScenes surround cameras are missing under ${NUSCENES_ROOT}." >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "Conda env is missing at ${CONDA} (no bin/python)." >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

mkdir -p outputs/slurm

# STOP blocks relaunch until the operator removes it. DONE skips training.
if [[ -f "${LSS_DIR}/STOP" ]]; then
  echo "Found ${LSS_DIR}/STOP from a failed job. Remove it before relaunch:" >&2
  echo "  rm ${LSS_DIR}/STOP" >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch was not found. Run this on an Explorer login node." >&2
  exit 1
fi

export NUSCENES_ROOT
export PYTHONNOUSERSITE=1
export TORCH_HOME
# Bash-only weight preflight. Login node must not start Python for this check.
if ! bash scripts/check_pretrained_weights.sh "${LSS_CONFIG}"; then
  echo "No jobs were submitted." >&2
  exit 1
fi

# Reuses the Phase 2 trainval cache. 0 = complete, 2 = submit the array,
# 1 = manifest disagrees with this config.
set +e
"${PYTHON}" tools/check_label_cache.py --config "${LSS_CONFIG}"
cache_rc=$?
set -e
if [[ "${cache_rc}" -eq 0 ]]; then
  CACHE_JOB=""
  FINALIZE_JOB=""
  echo "Label cache is already complete. Not submitting the cache array."
elif [[ "${cache_rc}" -eq 2 ]]; then
  echo "Label cache is not complete. Submitting the cache array."
  CACHE_JOB="$(sbatch --parsable --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",NUM_SHARDS=16 scripts/cache_phase2.sbatch)"
  CACHE_JOB="${CACHE_JOB%%;*}"
  # afterok the array: finalize runs only if every shard exits 0.
  FINALIZE_JOB="$(sbatch --parsable --dependency=afterok:"${CACHE_JOB}" --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}" scripts/finalize_phase2_cache.sbatch)"
  FINALIZE_JOB="${FINALIZE_JOB%%;*}"
else
  echo "Label cache manifest does not match this config. No jobs were submitted." >&2
  exit 1
fi

first_dep=""
if [[ -n "${FINALIZE_JOB}" ]]; then
  first_dep="afterok:${FINALIZE_JOB}"
fi

LSS_IDS=()
if [[ -f "${LSS_DIR}/DONE" ]]; then
  echo "Phase 3 already has ${LSS_DIR}/DONE. Not submitting training."
else
  prev=""
  for ((i = 1; i <= CHUNKS; i++)); do
    if [[ "${i}" -eq 1 && -n "${first_dep}" ]]; then
      id="$(sbatch --parsable --dependency="${first_dep}" \
        --job-name=lss-phase3 \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
        scripts/train_phase3.sbatch)"
    elif [[ "${i}" -gt 1 ]]; then
      # afterany: walltime, cancel, or a hard kill still starts the next
      # chunk, which resumes from last.pt. STOP makes it exit without training.
      id="$(sbatch --parsable --dependency=afterany:"${prev}" \
        --job-name=lss-phase3 \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
        scripts/train_phase3.sbatch)"
    else
      id="$(sbatch --parsable \
        --job-name=lss-phase3 \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
        scripts/train_phase3.sbatch)"
    fi
    id="${id%%;*}"
    LSS_IDS+=("${id}")
    prev="${id}"
  done
fi

join_ids() {
  local IFS=","
  printf '%s' "$*"
}

EVAL_LSS=""
COLLECT_JOB=""
write_jobs_file() {
  cat > "${JOBS_FILE}" <<EOF
CACHE_JOB=${CACHE_JOB}
FINALIZE_JOB=${FINALIZE_JOB}
LSS_JOBS=$(join_ids ${LSS_IDS[@]+"${LSS_IDS[@]}"})
EVAL_LSS_JOB=${EVAL_LSS}
COLLECT_JOB=${COLLECT_JOB}
LSS_DIR=${LSS_DIR}
NUSCENES_ROOT=${NUSCENES_ROOT}
EOF
}

# Chunk ids first, so a fast DONE can name the spare jobs.
write_jobs_file

if [[ ${#LSS_IDS[@]} -gt 0 ]]; then
  last_index=$(( ${#LSS_IDS[@]} - 1 ))
  # Fallback afterok the last spare. DONE retargets eval onto the finishing chunk.
  EVAL_LSS="$(sbatch --parsable --dependency=afterok:"${LSS_IDS[${last_index}]}" \
    --job-name=lss-eval-phase3 \
    --mail-user="${MAIL_USER}" \
    --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT="${LSS_DIR}/last.pt",EVAL_JSON="${LSS_DIR}/eval.json" \
    scripts/eval_phase3.sbatch)"
else
  # Training already DONE: eval can start immediately.
  EVAL_LSS="$(sbatch --parsable \
    --job-name=lss-eval-phase3 \
    --mail-user="${MAIL_USER}" \
    --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT="${LSS_DIR}/last.pt",EVAL_JSON="${LSS_DIR}/eval.json" \
    scripts/eval_phase3.sbatch)"
fi
EVAL_LSS="${EVAL_LSS%%;*}"
COLLECT_JOB="$(sbatch --parsable \
  --dependency=afterok:"${EVAL_LSS}" \
  --job-name=lss-phase3-collect \
  --export=ALL,LSS_EVAL_JSON="${LSS_DIR}/eval.json" \
  scripts/collect_phase3.sbatch)"
COLLECT_JOB="${COLLECT_JOB%%;*}"
write_jobs_file

echo
echo "Submitted:"
if [[ ${#LSS_IDS[@]} -gt 0 ]]; then
  echo "  lss        $(join_ids "${LSS_IDS[@]}")    ${LSS_CONFIG} -> ${LSS_DIR}"
else
  echo "  lss        skipped (DONE)"
fi
echo "  eval       ${EVAL_LSS}    gpu-short, afterok the last chunk until DONE retargets it"
echo "  collect    ${COLLECT_JOB}"
echo
echo "When a chunk writes DONE it points eval at that chunk and cancels the spare chunks."
echo "Job ids are in ${JOBS_FILE}"
echo "  squeue -u ${USER}"
