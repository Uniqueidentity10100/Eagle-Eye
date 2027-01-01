#!/bin/bash
# Submit Phase 4 seed and ablation chains. Independent dirs and jobs files.
#   bash scripts/run_phase4_ablations.sh all
#   bash scripts/run_phase4_ablations.sh --chunks 2 seed43 a1
#   bash scripts/run_phase4_ablations.sh --dry-run seed43 a1
# Default 2 chunks: Phase 4 is about 2.4 h. gpu MaxSubmitPU 8 MaxJobsPU 4.
# gpu-short MaxSubmitPU 8 MaxJobsPU 2. short MaxJobsPU 50, no submit limit.
# Dry-run does not call sbatch or squeue.

set -euo pipefail
cd "$(dirname "$0")/.."

# CHUNKS stays configurable. Phase 4 defaults to 2.
# A long run can still pass CHUNKS=5 or --chunks 5.
CHUNKS="${CHUNKS:-2}"
NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
LSS_RUNS_ROOT="${LSS_RUNS_ROOT:-/scratch/${USER}}"
export LSS_RUNS_ROOT
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
CACHE_CONFIG="configs/phase4_lss.yaml"
GPU_SUBMIT_CAP="${LSS_MAX_GPU_SUBMIT:-8}"
GPU_SHORT_SUBMIT_CAP="${LSS_MAX_GPU_SHORT_SUBMIT:-8}"
DRY_RUN=0
SELECTED=()

usage() {
  echo "Usage: bash scripts/run_phase4_ablations.sh [--dry-run] [--chunks N] [all|seed43|seed44|a1|a2|b|c|d|e|f ...]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --chunks)
      shift
      CHUNKS="${1:-}"
      ;;
    --chunks=*) CHUNKS="${1#*=}" ;;
    -h|--help) usage; exit 0 ;;
    all) SELECTED+=(seed43 seed44 a1 a2 b c d e f) ;;
    seed43|seed44|a1|a2|b|c|d|e|f) SELECTED+=("$1") ;;
    *)
      echo "Unknown run '$1'." >&2
      usage
      exit 1
      ;;
  esac
  shift
done

if [[ ${#SELECTED[@]} -eq 0 ]]; then
  usage
  exit 1
fi
if ! [[ "${CHUNKS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CHUNKS must be a positive integer, got '${CHUNKS}'." >&2
  exit 1
fi
if ! [[ "${GPU_SUBMIT_CAP}" =~ ^[1-9][0-9]*$ ]]; then
  echo "LSS_MAX_GPU_SUBMIT must be a positive integer, got '${GPU_SUBMIT_CAP}'." >&2
  exit 1
fi
if ! [[ "${GPU_SHORT_SUBMIT_CAP}" =~ ^[1-9][0-9]*$ ]]; then
  echo "LSS_MAX_GPU_SHORT_SUBMIT must be a positive integer, got '${GPU_SHORT_SUBMIT_CAP}'." >&2
  exit 1
fi

UNIQ=()
for name in "${SELECTED[@]}"; do
  seen=0
  for have in "${UNIQ[@]+"${UNIQ[@]}"}"; do
    if [[ "${have}" == "${name}" ]]; then
      seen=1
      break
    fi
  done
  if [[ "${seen}" -eq 0 ]]; then
    UNIQ+=("${name}")
  fi
done
SELECTED=("${UNIQ[@]}")

run_config() {
  case "$1" in
    seed43) echo "configs/phase4_lss_seed43.yaml" ;;
    seed44) echo "configs/phase4_lss_seed44.yaml" ;;
    a1) echo "configs/phase4_resnet18_deep.yaml" ;;
    a2) echo "configs/phase4_efficientnet_deep.yaml" ;;
    b) echo "configs/phase4_depth_4_45.yaml" ;;
    c) echo "configs/phase4_depth_1_60.yaml" ;;
    d) echo "configs/phase4_image_128x352.yaml" ;;
    e) echo "configs/phase4_efficientnet_deep_depth_1_60.yaml" ;;
    f) echo "configs/phase4_efficientnet_deep_paper.yaml" ;;
  esac
}

run_dir() {
  case "$1" in
    seed43) echo "${LSS_RUNS_ROOT}/lss-phase4-seed43" ;;
    seed44) echo "${LSS_RUNS_ROOT}/lss-phase4-seed44" ;;
    a1) echo "${LSS_RUNS_ROOT}/lss-phase4-resnet18-deep" ;;
    a2) echo "${LSS_RUNS_ROOT}/lss-phase4-efficientnet-b0-deep" ;;
    b) echo "${LSS_RUNS_ROOT}/lss-phase4-depth-4-45" ;;
    c) echo "${LSS_RUNS_ROOT}/lss-phase4-depth-1-60" ;;
    d) echo "${LSS_RUNS_ROOT}/lss-phase4-image-128x352" ;;
    e) echo "${LSS_RUNS_ROOT}/lss-phase4-efficientnet-b0-deep-depth-1-60" ;;
    f) echo "${LSS_RUNS_ROOT}/lss-phase4-efficientnet-b0-deep-paper" ;;
  esac
}

run_job() {
  case "$1" in
    seed43) echo "lss-phase4-seed43" ;;
    seed44) echo "lss-phase4-seed44" ;;
    a1) echo "lss-phase4-r18deep" ;;
    a2) echo "lss-phase4-effdeep" ;;
    b) echo "lss-phase4-d445" ;;
    c) echo "lss-phase4-d160" ;;
    d) echo "lss-phase4-128x352" ;;
    e) echo "lss-phase4-effd60" ;;
    f) echo "lss-phase4-effpaper" ;;
  esac
}

partition_job_count() {
  local partition="$1"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo 0
    return 0
  fi
  squeue -h -u "${USER}" -p "${partition}" | wc -l | tr -d ' '
}

echo "Phase 4 seed and ablation chains"
echo "  selected: ${SELECTED[*]}"
echo "  ${CHUNKS} chunks each, independent checkpoint dirs and jobs files"
echo "  gpu submit cap ${GPU_SUBMIT_CAP} (MaxSubmitPU). MaxJobsPU 4 means at most 4 chunks run at once."
echo "  gpu-short submit cap ${GPU_SHORT_SUBMIT_CAP}. Each run adds 1 eval. Collect stays on short."
echo "  This script only submits jobs. It does not train on this node."
echo "  Run outputs: ${LSS_RUNS_ROOT}"
echo

if [[ "${DRY_RUN}" -eq 0 ]]; then
  # shellcheck disable=SC1091
  source scripts/check_runs_root.sh
  if ! check_runs_root; then
    exit 1
  fi
fi

if [[ "${DRY_RUN}" -eq 0 && "${LSS_SKIP_PREFLIGHT:-0}" != "1" ]]; then
  if [[ ! -f "${CACHE_CONFIG}" ]]; then
    echo "Run this from the Eagle Eye repo root. Missing ${CACHE_CONFIG}." >&2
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
  if ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch was not found. Run this on an Explorer login node." >&2
    exit 1
  fi
  mkdir -p outputs/slurm
  export NUSCENES_ROOT
  export PYTHONNOUSERSITE=1
  export TORCH_HOME
  export LSS_RUNS_ROOT
  weight_configs=()
  for name in "${SELECTED[@]}"; do
    weight_configs+=("$(run_config "${name}")")
  done
  if ! bash scripts/check_pretrained_weights.sh "${weight_configs[@]}"; then
    echo "No jobs were submitted." >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source scripts/label_cache_check.sh
  set +e
  run_label_cache_check "${PYTHON}" "${CACHE_CONFIG}"
  cache_rc=$?
  set -e
elif [[ "${DRY_RUN}" -eq 1 ]]; then
  cache_rc=0
else
  cache_rc=0
  mkdir -p outputs/slurm
fi

CACHE_JOB=""
FINALIZE_JOB=""
if [[ "${cache_rc}" -eq 0 ]]; then
  echo "Phase 4 label cache is already complete. Not submitting the cache array."
elif [[ "${cache_rc}" -eq 2 ]]; then
  echo "Phase 4 label cache is not complete. Submitting the cache array once for every selected run."
  CACHE_JOB="$(sbatch --parsable --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",NUM_SHARDS=16,LSS_CONFIG="${CACHE_CONFIG}" scripts/cache_phase4.sbatch)"
  CACHE_JOB="${CACHE_JOB%%;*}"
  FINALIZE_JOB="$(sbatch --parsable --dependency=afterok:"${CACHE_JOB}" --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${CACHE_CONFIG}" scripts/finalize_phase4_cache.sbatch)"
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

join_ids() {
  local IFS=","
  printf '%s' "$*"
}

SUBMITTED_RUNS=()
SKIPPED_RUNS=()
FAILED_RUNS=()

rollback_run() {
  local jobs_file="$1"
  shift
  local id
  for id in "$@"; do
    if [[ -n "${id}" ]]; then
      scancel "${id}" || true
    fi
  done
  rm -f "${jobs_file}"
}

sbatch_id() {
  local out=""
  set +e
  out="$(sbatch --parsable "$@")"
  local rc=$?
  set -e
  if [[ "${rc}" -ne 0 || -z "${out}" ]]; then
    return 1
  fi
  printf '%s\n' "${out%%;*}"
}

submit_one() {
  local name="$1"
  local config dir job jobs_file
  config="$(run_config "${name}")"
  dir="$(run_dir "${name}")"
  job="$(run_job "${name}")"
  jobs_file="outputs/slurm/phase4-${name}-jobs.txt"
  if [[ "${dir}" == "${LSS_RUNS_ROOT}/lss-phase4" ]]; then
    echo "Refusing to reuse the reference checkpoint dir for ${name}." >&2
    exit 1
  fi
  if [[ "${DRY_RUN}" -eq 0 && -f "${dir}/STOP" ]]; then
    echo "Found ${dir}/STOP from a failed job. Remove it before relaunch:" >&2
    echo "  rm ${dir}/STOP" >&2
    echo "Skipping ${name}." >&2
    FAILED_RUNS+=("${name}")
    return 0
  fi

  local train=1
  if [[ "${DRY_RUN}" -eq 0 && -f "${dir}/DONE" ]]; then
    train=0
    echo "Run ${name} already has ${dir}/DONE. Not submitting training."
  fi

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    local gpu_now short_now
    gpu_now="$(partition_job_count gpu)"
    short_now="$(partition_job_count gpu-short)"
    if [[ "${train}" -eq 1 ]] && (( gpu_now + CHUNKS > GPU_SUBMIT_CAP )); then
      echo "Skipping ${name}: ${gpu_now} gpu jobs already queued, and ${CHUNKS} more chunks would exceed the gpu submit cap of ${GPU_SUBMIT_CAP}."
      SKIPPED_RUNS+=("${name}")
      return 0
    fi
    if (( short_now + 1 > GPU_SHORT_SUBMIT_CAP )); then
      echo "Skipping ${name}: ${short_now} gpu-short jobs already queued, and 1 eval would exceed the gpu-short submit cap of ${GPU_SHORT_SUBMIT_CAP}."
      SKIPPED_RUNS+=("${name}")
      return 0
    fi
  fi

  local ids=()
  local submitted=()
  local prev=""
  local i id
  if [[ "${train}" -eq 1 ]]; then
    for ((i = 1; i <= CHUNKS; i++)); do
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        id="DRY-${name}-chunk-${i}"
      elif [[ "${i}" -eq 1 && -n "${first_dep}" ]]; then
        if ! id="$(sbatch_id --dependency="${first_dep}" \
          --job-name="${job}" \
          --cpus-per-task=16 \
          --mail-user="${MAIL_USER}" \
          --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${jobs_file}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}" \
          scripts/train_phase3.sbatch)"; then
          echo "sbatch failed for ${name} chunk ${i}. Cancelling this run's jobs from this invocation." >&2
          rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
          FAILED_RUNS+=("${name}")
          return 0
        fi
      elif [[ "${i}" -gt 1 ]]; then
        if ! id="$(sbatch_id --dependency=afterany:"${prev}" \
          --job-name="${job}" \
          --cpus-per-task=16 \
          --mail-user="${MAIL_USER}" \
          --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${jobs_file}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}" \
          scripts/train_phase3.sbatch)"; then
          echo "sbatch failed for ${name} chunk ${i}. Cancelling this run's jobs from this invocation." >&2
          rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
          FAILED_RUNS+=("${name}")
          return 0
        fi
      else
        if ! id="$(sbatch_id \
          --job-name="${job}" \
          --cpus-per-task=16 \
          --mail-user="${MAIL_USER}" \
          --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${jobs_file}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}" \
          scripts/train_phase3.sbatch)"; then
          echo "sbatch failed for ${name} chunk ${i}. Cancelling this run's jobs from this invocation." >&2
          rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
          FAILED_RUNS+=("${name}")
          return 0
        fi
      fi
      ids+=("${id}")
      submitted+=("${id}")
      prev="${id}"
    done
  fi

  local eval_id collect_id
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    eval_id="DRY-${name}-eval"
    collect_id="DRY-${name}-collect"
  elif [[ ${#ids[@]} -gt 0 ]]; then
    local last_index=$(( ${#ids[@]} - 1 ))
    if ! eval_id="$(sbatch_id --dependency=afterok:"${ids[${last_index}]}" \
      --job-name="${job}-eval" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}",CHECKPOINT="${dir}/last.pt",EVAL_JSON="${dir}/eval.json" \
      scripts/eval_phase3.sbatch)"; then
      echo "sbatch failed for ${name} eval. Cancelling this run's jobs from this invocation." >&2
      rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
      FAILED_RUNS+=("${name}")
      return 0
    fi
    submitted+=("${eval_id}")
    if ! collect_id="$(sbatch_id --dependency=afterok:"${eval_id}" \
      --job-name="${job}-collect" \
      --export=ALL,LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_EVAL_JSON="${dir}/eval.json",LSS_CONFIG="${config}" \
      scripts/collect_phase3.sbatch)"; then
      echo "sbatch failed for ${name} collect. Cancelling this run's jobs from this invocation." >&2
      rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
      FAILED_RUNS+=("${name}")
      return 0
    fi
    submitted+=("${collect_id}")
  else
    if ! eval_id="$(sbatch_id \
      --job-name="${job}-eval" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}",CHECKPOINT="${dir}/last.pt",EVAL_JSON="${dir}/eval.json" \
      scripts/eval_phase3.sbatch)"; then
      echo "sbatch failed for ${name} eval. Cancelling this run's jobs from this invocation." >&2
      rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
      FAILED_RUNS+=("${name}")
      return 0
    fi
    submitted+=("${eval_id}")
    if ! collect_id="$(sbatch_id --dependency=afterok:"${eval_id}" \
      --job-name="${job}-collect" \
      --export=ALL,LSS_RUNS_ROOT="${LSS_RUNS_ROOT}",LSS_EVAL_JSON="${dir}/eval.json",LSS_CONFIG="${config}" \
      scripts/collect_phase3.sbatch)"; then
      echo "sbatch failed for ${name} collect. Cancelling this run's jobs from this invocation." >&2
      rollback_run "${jobs_file}" "${submitted[@]+"${submitted[@]}"}"
      FAILED_RUNS+=("${name}")
      return 0
    fi
    submitted+=("${collect_id}")
  fi

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p outputs/slurm
    cat > "${jobs_file}" <<EOF
CACHE_JOB=${CACHE_JOB}
FINALIZE_JOB=${FINALIZE_JOB}
LSS_JOBS=$(join_ids ${ids[@]+"${ids[@]}"})
EVAL_LSS_JOB=${eval_id}
COLLECT_JOB=${collect_id}
LSS_DIR=${dir}
LSS_RUNS_ROOT=${LSS_RUNS_ROOT}
NUSCENES_ROOT=${NUSCENES_ROOT}
EOF
  fi

  echo "run ${name}"
  echo "  config     ${config}"
  echo "  ckpt       ${dir}"
  echo "  jobs file  ${jobs_file}"
  if [[ ${#ids[@]} -gt 0 ]]; then
    echo "  lss        $(join_ids "${ids[@]}")"
  else
    echo "  lss        skipped (DONE)"
  fi
  echo "  eval       ${eval_id}"
  echo "  collect    ${collect_id}"
  SUBMITTED_RUNS+=("${name}")
}

if [[ -n "${CACHE_JOB}" ]]; then
  echo "shared cache ${CACHE_JOB} finalize ${FINALIZE_JOB}"
fi

for name in "${SELECTED[@]}"; do
  submit_one "${name}"
done

echo
echo "Each chain cancels only its own spare chunks. Job ids are printed above."
if [[ ${#SUBMITTED_RUNS[@]} -gt 0 ]]; then
  echo "Submitted: ${SUBMITTED_RUNS[*]}"
else
  echo "Submitted: none"
fi
if [[ ${#SKIPPED_RUNS[@]} -gt 0 ]]; then
  echo "Skipped for the gpu submit cap: ${SKIPPED_RUNS[*]}"
  echo "Resubmit after other gpu jobs finish:"
  echo "  bash scripts/run_phase4_ablations.sh --chunks ${CHUNKS} ${SKIPPED_RUNS[*]}"
else
  echo "Skipped for the gpu submit cap: none"
fi
if [[ ${#FAILED_RUNS[@]} -gt 0 ]]; then
  echo "Failed and rolled back: ${FAILED_RUNS[*]}"
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Dry run: no jobs were submitted."
fi
