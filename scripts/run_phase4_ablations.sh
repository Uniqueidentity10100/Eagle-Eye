#!/bin/bash
# Submit any subset of the Phase 4 seed and ablation chains from an Explorer
# login node. Each selected run is independent: its own checkpoint dir, jobs
# file, eval, and collect. This script only checks files and calls sbatch.
#
#   bash scripts/run_phase4_ablations.sh all
#   bash scripts/run_phase4_ablations.sh seed43 seed44 a b c d
#   bash scripts/run_phase4_ablations.sh --dry-run seed43 a
#
# --dry-run prints the plan and job-id placeholders. It does not call sbatch.

set -euo pipefail
cd "$(dirname "$0")/.."

CHUNKS=5
NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
CACHE_CONFIG="configs/phase4_lss.yaml"
DRY_RUN=0
SELECTED=()

usage() {
  echo "Usage: bash scripts/run_phase4_ablations.sh [--dry-run] [all|seed43|seed44|a|b|c|d ...]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    all) SELECTED+=(seed43 seed44 a b c d) ;;
    seed43|seed44|a|b|c|d) SELECTED+=("$1") ;;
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

# Deduplicate while keeping order.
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
    a) echo "configs/phase4_efficientnet.yaml" ;;
    b) echo "configs/phase4_depth_4_45.yaml" ;;
    c) echo "configs/phase4_depth_1_60.yaml" ;;
    d) echo "configs/phase4_image_128x352.yaml" ;;
  esac
}

run_dir() {
  case "$1" in
    seed43) echo "/scratch/${USER}/lss-phase4-seed43" ;;
    seed44) echo "/scratch/${USER}/lss-phase4-seed44" ;;
    a) echo "/scratch/${USER}/lss-phase4-efficientnet-b0" ;;
    b) echo "/scratch/${USER}/lss-phase4-depth-4-45" ;;
    c) echo "/scratch/${USER}/lss-phase4-depth-1-60" ;;
    d) echo "/scratch/${USER}/lss-phase4-image-128x352" ;;
  esac
}

run_job() {
  case "$1" in
    seed43) echo "lss-phase4-seed43" ;;
    seed44) echo "lss-phase4-seed44" ;;
    a) echo "lss-phase4-effb0" ;;
    b) echo "lss-phase4-d445" ;;
    c) echo "lss-phase4-d160" ;;
    d) echo "lss-phase4-128x352" ;;
  esac
}

echo "Phase 4 seed and ablation chains"
echo "  selected: ${SELECTED[*]}"
echo "  ${CHUNKS} chunks each, independent checkpoint dirs and jobs files"
echo "  This script only submits jobs. It does not train on this node."
echo

if [[ "${DRY_RUN}" -eq 0 ]]; then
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
else
  cache_rc=0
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

submit_one() {
  local name="$1"
  local config dir job jobs_file
  config="$(run_config "${name}")"
  dir="$(run_dir "${name}")"
  job="$(run_job "${name}")"
  jobs_file="outputs/slurm/phase4-${name}-jobs.txt"
  if [[ "${dir}" == "/scratch/${USER}/lss-phase4" ]]; then
    echo "Refusing to reuse the reference checkpoint dir for ${name}." >&2
    exit 1
  fi
  if [[ "${DRY_RUN}" -eq 0 && -f "${dir}/STOP" ]]; then
    echo "Found ${dir}/STOP from a failed job. Remove it before relaunch:" >&2
    echo "  rm ${dir}/STOP" >&2
    echo "No further jobs were submitted for ${name}." >&2
    return 1
  fi

  local ids=()
  local prev=""
  local i id
  if [[ "${DRY_RUN}" -eq 0 && -f "${dir}/DONE" ]]; then
    echo "Run ${name} already has ${dir}/DONE. Not submitting training."
  else
    for ((i = 1; i <= CHUNKS; i++)); do
      if [[ "${DRY_RUN}" -eq 1 ]]; then
        id="DRY-${name}-chunk-${i}"
      elif [[ "${i}" -eq 1 && -n "${first_dep}" ]]; then
        id="$(sbatch --parsable --dependency="${first_dep}" \
          --job-name="${job}" \
          --cpus-per-task=16 \
          --mail-user="${MAIL_USER}" \
          --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${jobs_file}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}" \
          scripts/train_phase3.sbatch)"
        id="${id%%;*}"
      elif [[ "${i}" -gt 1 ]]; then
        id="$(sbatch --parsable --dependency=afterany:"${prev}" \
          --job-name="${job}" \
          --cpus-per-task=16 \
          --mail-user="${MAIL_USER}" \
          --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${jobs_file}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}" \
          scripts/train_phase3.sbatch)"
        id="${id%%;*}"
      else
        id="$(sbatch --parsable \
          --job-name="${job}" \
          --cpus-per-task=16 \
          --mail-user="${MAIL_USER}" \
          --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${jobs_file}",LSS_CONFIG="${config}",CHECKPOINT_DIR="${dir}" \
          scripts/train_phase3.sbatch)"
        id="${id%%;*}"
      fi
      ids+=("${id}")
      prev="${id}"
    done
  fi

  local eval_id collect_id
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    eval_id="DRY-${name}-eval"
    collect_id="DRY-${name}-collect"
  elif [[ ${#ids[@]} -gt 0 ]]; then
    local last_index=$(( ${#ids[@]} - 1 ))
    eval_id="$(sbatch --parsable --dependency=afterok:"${ids[${last_index}]}" \
      --job-name="${job}-eval" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${config}",CHECKPOINT="${dir}/last.pt",EVAL_JSON="${dir}/eval.json" \
      scripts/eval_phase3.sbatch)"
    eval_id="${eval_id%%;*}"
    collect_id="$(sbatch --parsable --dependency=afterok:"${eval_id}" \
      --job-name="${job}-collect" \
      --export=ALL,LSS_EVAL_JSON="${dir}/eval.json",LSS_CONFIG="${config}" \
      scripts/collect_phase3.sbatch)"
    collect_id="${collect_id%%;*}"
  else
    eval_id="$(sbatch --parsable \
      --job-name="${job}-eval" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${config}",CHECKPOINT="${dir}/last.pt",EVAL_JSON="${dir}/eval.json" \
      scripts/eval_phase3.sbatch)"
    eval_id="${eval_id%%;*}"
    collect_id="$(sbatch --parsable --dependency=afterok:"${eval_id}" \
      --job-name="${job}-collect" \
      --export=ALL,LSS_EVAL_JSON="${dir}/eval.json",LSS_CONFIG="${config}" \
      scripts/collect_phase3.sbatch)"
    collect_id="${collect_id%%;*}"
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
}

if [[ -n "${CACHE_JOB}" ]]; then
  echo "shared cache ${CACHE_JOB} finalize ${FINALIZE_JOB}"
fi

for name in "${SELECTED[@]}"; do
  submit_one "${name}"
done

echo
echo "Each chain cancels only its own spare chunks. Job ids are printed above."
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Dry run: no jobs were submitted."
fi
