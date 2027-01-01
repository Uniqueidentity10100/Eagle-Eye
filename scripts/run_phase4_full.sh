#!/bin/bash
# Submit the Phase 4 reference chain from an Explorer login node.
#
#   bash scripts/run_phase4_full.sh
#
# This script only checks files and calls sbatch. It does not train and it
# does not rasterize labels. If the cell-center cache is incomplete, it
# submits the 16-shard cache array and the finalize job, then chains training
# after that finalize job. The Phase 2/3 cache is not touched.

set -euo pipefail
cd "$(dirname "$0")/.."

# Phase 4 is about 0.24 s/step, about 2.4 h. Two 8 h slots are enough.
# CHUNKS=5 remains available for a long run: CHUNKS=5 bash scripts/run_phase4_full.sh
CHUNKS="${CHUNKS:-2}"
NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
LSS_RUNS_ROOT="${LSS_RUNS_ROOT:-/scratch/${USER}}"
export LSS_RUNS_ROOT
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
LSS_DIR="${LSS_RUNS_ROOT}/lss-phase4"
LSS_CONFIG="configs/phase4_lss.yaml"
JOBS_FILE="outputs/slurm/phase4-jobs.txt"

echo "Phase 4 reference"
echo "  six cameras, batch 16, 35180 steps, fp32 geometry, cell-center labels"
echo "  Queuing ${CHUNKS} chained 8-hour jobs so a walltime or cancel can resume."
echo "  This script only submits jobs. It does not train on this node."
echo "  Mail: ${MAIL_USER}"
echo "  Run outputs: ${LSS_DIR}"
echo

# shellcheck disable=SC1091
source scripts/check_runs_root.sh
if ! check_runs_root; then
  exit 1
fi

if [[ ! -f "${LSS_CONFIG}" ]]; then
  echo "Run this from the Eagle Eye repo root. Missing ${LSS_CONFIG}." >&2
  exit 1
fi

for camera in CAM_FRONT CAM_FRONT_RIGHT CAM_FRONT_LEFT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT; do
  if [[ ! -d "${NUSCENES_ROOT}/samples/${camera}" ]]; then
    echo "nuScenes camera ${camera} is missing under ${NUSCENES_ROOT}." >&2
    echo "No jobs were submitted." >&2
    exit 1
  fi
done

if [[ ! -x "${PYTHON}" ]]; then
  echo "Conda env is missing at ${CONDA} (no bin/python)." >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

mkdir -p outputs/slurm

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
export LSS_RUNS_ROOT
if ! bash scripts/check_pretrained_weights.sh "${LSS_CONFIG}"; then
  echo "No jobs were submitted." >&2
  exit 1
fi

# shellcheck disable=SC1091
source scripts/label_cache_check.sh
set +e
run_label_cache_check "${PYTHON}" "${LSS_CONFIG}"
cache_rc=$?
set -e
CACHE_JOB=""
FINALIZE_JOB=""
if [[ "${cache_rc}" -eq 0 ]]; then
  echo "Phase 4 label cache is already complete. Not submitting the cache array."
elif [[ "${cache_rc}" -eq 2 ]]; then
  echo "Phase 4 label cache is not complete. Submitting the cache array."
  CACHE_JOB="$(sbatch --parsable --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",NUM_SHARDS=16,LSS_CONFIG="${LSS_CONFIG}" scripts/cache_phase4.sbatch)"
  CACHE_JOB="${CACHE_JOB%%;*}"
  FINALIZE_JOB="$(sbatch --parsable --dependency=afterok:"${CACHE_JOB}" --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${LSS_CONFIG}" scripts/finalize_phase4_cache.sbatch)"
  FINALIZE_JOB="${FINALIZE_JOB%%;*}"
elif [[ "${cache_rc}" -eq 1 ]]; then
  echo "Phase 4 label cache manifest does not match this config. No jobs were submitted." >&2
  exit 1
else
  echo "Phase 4 label cache check failed. No jobs were submitted." >&2
  exit 1
fi

first_dep=""
if [[ -n "${FINALIZE_JOB}" ]]; then
  first_dep="afterok:${FINALIZE_JOB}"
fi

LSS_IDS=()
if [[ -f "${LSS_DIR}/DONE" ]]; then
  echo "Phase 4 already has ${LSS_DIR}/DONE. Not submitting training."
else
  prev=""
  for ((i = 1; i <= CHUNKS; i++)); do
    # Phase 4 uses 8 loader workers. Command-line --cpus-per-task overrides
    # the Phase 3 sbatch default of 8 CPUs. Phase 3 launches stay at 8.
    if [[ "${i}" -eq 1 && -n "${first_dep}" ]]; then
      id="$(sbatch --parsable --dependency="${first_dep}" \
        --job-name=lss-phase4 \
        --cpus-per-task=16 \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
        scripts/train_phase3.sbatch)"
    elif [[ "${i}" -gt 1 ]]; then
      id="$(sbatch --parsable --dependency=afterany:"${prev}" \
        --job-name=lss-phase4 \
        --cpus-per-task=16 \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
        scripts/train_phase3.sbatch)"
    else
      id="$(sbatch --parsable \
        --job-name=lss-phase4 \
        --cpus-per-task=16 \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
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
LSS_RUNS_ROOT=${LSS_RUNS_ROOT}
NUSCENES_ROOT=${NUSCENES_ROOT}
EOF
}

write_jobs_file

if [[ ${#LSS_IDS[@]} -gt 0 ]]; then
  last_index=$(( ${#LSS_IDS[@]} - 1 ))
  EVAL_LSS="$(sbatch --parsable --dependency=afterok:"${LSS_IDS[${last_index}]}" \
    --job-name=lss-eval-phase4 \
    --mail-user="${MAIL_USER}" \
    --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}",CHECKPOINT="${LSS_DIR}/last.pt",EVAL_JSON="${LSS_DIR}/eval.json" \
    scripts/eval_phase3.sbatch)"
else
  EVAL_LSS="$(sbatch --parsable \
    --job-name=lss-eval-phase4 \
    --mail-user="${MAIL_USER}" \
    --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}",CHECKPOINT="${LSS_DIR}/last.pt",EVAL_JSON="${LSS_DIR}/eval.json" \
    scripts/eval_phase3.sbatch)"
fi
EVAL_LSS="${EVAL_LSS%%;*}"
COLLECT_JOB="$(sbatch --parsable \
  --dependency=afterok:"${EVAL_LSS}" \
  --job-name=lss-phase4-collect \
  --export=ALL,LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_EVAL_JSON="${LSS_DIR}/eval.json",LSS_CONFIG="${LSS_CONFIG}" \
  scripts/collect_phase3.sbatch)"
COLLECT_JOB="${COLLECT_JOB%%;*}"
write_jobs_file

echo
echo "Submitted:"
if [[ -n "${CACHE_JOB}" ]]; then
  echo "  cache      ${CACHE_JOB}    16 shards, then finalize ${FINALIZE_JOB}"
fi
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
