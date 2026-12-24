#!/bin/bash
# Purpose: submit the Phase 2 trainval chain from an Explorer login node.
# Checks files and calls sbatch. Does not train, cache labels, or import
# nuScenes on this node.
#
# Inputs / env:
#   NUSCENES_ROOT, CONDA_PREFIX_LSS, TORCH_HOME, LSS_MAIL_USER
#   LSS_RESULTS_DIR, LSS_CHECKPOINT_COPY_MAX_BYTES (printed for the collect job)
#   Requires both Phase 2 configs, v1.0-trainval metadata, map expansion,
#   CAM_FRONT, the lss env, sbatch, and cached ImageNet weights
#
# Outputs: job ids on stdout and in outputs/slurm/phase2-jobs.txt
#
# Chain:
#   cache array (short) -> finalize afterok -> IPM and view training in
#   parallel (3 x 8 h gpu chunks, later chunks afterany) -> eval afterok
#   the last chunk (DONE retargets eval and cancels spares) -> collect
#   afterok both evals.
#
# Submit the Phase 2 trainval chain from an Explorer login node.
#
#   bash scripts/run_phase2_full.sh
#
# This script only checks files and calls sbatch. It does not train, cache
# labels, or import nuScenes. Training runs on the gpu partition (one H200,
# 8 hour chunks). Label caching runs on the short CPU partition.
#
# Budget, per run: batch 16, 35180 steps, lr 2e-4, 6 workers.
# 28130 train keyframes / 16 = 1759 steps/epoch, times 20 epochs = 35180.
# Measured on one H200: about 0.2 s/step, about 2 h 07 min (IPM) and
# 2 h 10 min (view). Three chunks are queued so a walltime signal resumes
# instead of ending the run. The spare chunks exit as soon as DONE exists.
#
# A failed chunk (any exit other than 0 or the walltime's 2) writes STOP.
# Later chunks see STOP and exit. Eval is submitted afterok the last chunk
# as a fallback. When a chunk writes DONE it retargets that eval onto itself
# and cancels the spare chunks, so eval does not wait for empty walltime
# slots. A walltime exits 2, does not write STOP, and the next afterany
# chunk resumes from last.pt.
# Cancel and hard-kill exits 130/137/143 are also treated as resume by
# train_phase2.sbatch; they do not write STOP.

set -euo pipefail
cd "$(dirname "$0")/.."

CHUNKS=3
NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
IPM_DIR="/scratch/${USER}/lss-phase2-ipm"
VIEW_DIR="/scratch/${USER}/lss-phase2-view"
IPM_CONFIG="configs/phase2_front.yaml"
VIEW_CONFIG="configs/phase2_view.yaml"
JOBS_FILE="outputs/slurm/phase2-jobs.txt"

echo "Phase 2 trainval"
echo "  batch 16, 35180 steps, lr 2e-4, 6 workers, one H200 per run"
echo "  Measured: about 0.2 s/step, about 2 h 07 min (IPM) and 2 h 10 min (view)."
echo "  Queuing ${CHUNKS} chained 8-hour jobs per run so a walltime can resume."
echo "  This script only submits jobs. It does not train on this node."
echo "  Mail: ${MAIL_USER}"
echo

if [[ ! -f "${IPM_CONFIG}" || ! -f "${VIEW_CONFIG}" ]]; then
  echo "Run this from the Eagle Eye repo root. Missing ${IPM_CONFIG}." >&2
  exit 1
fi

missing=()
meta_files=(
  attribute.json
  calibrated_sensor.json
  category.json
  ego_pose.json
  instance.json
  log.json
  map.json
  sample.json
  sample_annotation.json
  sample_data.json
  scene.json
  sensor.json
  visibility.json
)
for name in "${meta_files[@]}"; do
  path="${NUSCENES_ROOT}/v1.0-trainval/${name}"
  if [[ ! -f "${path}" ]]; then
    missing+=("${path}")
  fi
done
map_files=(
  boston-seaport
  singapore-hollandvillage
  singapore-onenorth
  singapore-queenstown
)
for name in "${map_files[@]}"; do
  path="${NUSCENES_ROOT}/maps/expansion/${name}.json"
  if [[ ! -f "${path}" ]]; then
    missing+=("${path}")
  fi
done
if [[ ! -d "${NUSCENES_ROOT}/samples/CAM_FRONT" ]]; then
  missing+=("${NUSCENES_ROOT}/samples/CAM_FRONT")
fi
if [[ ${#missing[@]} -gt 0 ]]; then
  echo "nuScenes v1.0-trainval or the map expansion is missing under ${NUSCENES_ROOT}." >&2
  printf '  missing %s\n' "${missing[@]}" >&2
  echo "Extract trainval and Map expansion v1.3 so those paths exist. No jobs were submitted." >&2
  exit 1
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "Conda env is missing at ${CONDA} (no bin/python)." >&2
  echo "Create it on a CPU compute node, not this login node:" >&2
  echo "  srun --partition=short --nodes=1 --cpus-per-task=4 --mem=16G --time=02:00:00 --pty /bin/bash" >&2
  echo "  module load anaconda3/2024.06" >&2
  echo "  conda create --prefix ${CONDA} python=3.11 -c conda-forge" >&2
  echo "  source activate ${CONDA}" >&2
  echo "  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121" >&2
  echo "  pip install numpy matplotlib pyyaml tqdm pytest opencv-python-headless nuscenes-devkit wandb" >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

mkdir -p outputs/slurm

# STOP blocks relaunch until the operator removes it.
for dir in "${IPM_DIR}" "${VIEW_DIR}"; do
  if [[ -f "${dir}/STOP" ]]; then
    echo "Found ${dir}/STOP from a failed job. The chain will not resume until you remove it:" >&2
    echo "  rm ${dir}/STOP" >&2
    echo "No jobs were submitted." >&2
    exit 1
  fi
done

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch was not found. Run this on an Explorer login node." >&2
  exit 1
fi

export NUSCENES_ROOT
export PYTHONNOUSERSITE=1
export TORCH_HOME
# Bash-only weight preflight. Login node must not start Python for this check.
if ! bash scripts/check_pretrained_weights.sh "${IPM_CONFIG}" "${VIEW_CONFIG}"; then
  echo "No jobs were submitted." >&2
  exit 1
fi

# check_label_cache.py reads one JSON manifest. 0 = complete, 2 = submit
# the cache array, 1 = manifest disagrees with this config.
set +e
"${PYTHON}" tools/check_label_cache.py --config "${IPM_CONFIG}"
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

submit_chain() {
  local job_name="$1"
  local config="$2"
  local ckpt="$3"
  local first_dep="$4"
  CHAIN_IDS=()
  local i prev id
  prev=""
  for ((i = 1; i <= CHUNKS; i++)); do
    if [[ "${i}" -eq 1 && -n "${first_dep}" ]]; then
      # First chunk waits afterok finalize when the cache was submitted.
      id="$(sbatch --parsable --dependency="${first_dep}" \
        --job-name="${job_name}" \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE2_EXTERNAL_CHAIN=1,LSS_CONFIG="${config}",CHECKPOINT_DIR="${ckpt}" \
        scripts/train_phase2.sbatch)"
    elif [[ "${i}" -gt 1 ]]; then
      # afterany: a walltime or cancel still starts the next chunk, which
      # resumes from last.pt. STOP makes that next chunk exit without training.
      id="$(sbatch --parsable --dependency=afterany:"${prev}" \
        --job-name="${job_name}" \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE2_EXTERNAL_CHAIN=1,LSS_CONFIG="${config}",CHECKPOINT_DIR="${ckpt}" \
        scripts/train_phase2.sbatch)"
    else
      id="$(sbatch --parsable \
        --job-name="${job_name}" \
        --mail-user="${MAIL_USER}" \
        --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE2_EXTERNAL_CHAIN=1,LSS_CONFIG="${config}",CHECKPOINT_DIR="${ckpt}" \
        scripts/train_phase2.sbatch)"
    fi
    id="${id%%;*}"
    CHAIN_IDS+=("${id}")
    prev="${id}"
  done
}

first_dep=""
if [[ -n "${FINALIZE_JOB}" ]]; then
  first_dep="afterok:${FINALIZE_JOB}"
fi

IPM_IDS=()
if [[ -f "${IPM_DIR}/DONE" ]]; then
  echo "IPM already has ${IPM_DIR}/DONE. Not submitting IPM training."
else
  submit_chain lss-ipm "${IPM_CONFIG}" "${IPM_DIR}" "${first_dep}"
  IPM_IDS=("${CHAIN_IDS[@]}")
fi

VIEW_IDS=()
if [[ -f "${VIEW_DIR}/DONE" ]]; then
  echo "View transformer already has ${VIEW_DIR}/DONE. Not submitting view training."
else
  submit_chain lss-view "${VIEW_CONFIG}" "${VIEW_DIR}" "${first_dep}"
  VIEW_IDS=("${CHAIN_IDS[@]}")
fi

join_ids() {
  local IFS=","
  printf '%s' "$*"
}

write_jobs_file() {
  cat > "${JOBS_FILE}" <<EOF
CACHE_JOB=${CACHE_JOB}
FINALIZE_JOB=${FINALIZE_JOB}
IPM_JOBS=$(join_ids ${IPM_IDS[@]+"${IPM_IDS[@]}"})
VIEW_JOBS=$(join_ids ${VIEW_IDS[@]+"${VIEW_IDS[@]}"})
EVAL_IPM_JOB=${EVAL_IPM:-}
EVAL_VIEW_JOB=${EVAL_VIEW:-}
COLLECT_JOB=${COLLECT_JOB:-}
IPM_DIR=${IPM_DIR}
VIEW_DIR=${VIEW_DIR}
NUSCENES_ROOT=${NUSCENES_ROOT}
EOF
}

# Write chunk ids before eval is submitted. A chunk that finishes later
# reads this file to cancel its spare jobs and retarget eval.
write_jobs_file

eval_dep() {
  local count="$1"
  shift
  if [[ "${count}" -eq 0 ]]; then
    return
  fi
  local last_index=$((count - 1))
  local ids=("$@")
  printf 'afterok:%s' "${ids[${last_index}]}"
}

IPM_EVAL_DEP="$(eval_dep "${#IPM_IDS[@]}" "${IPM_IDS[@]+"${IPM_IDS[@]}"}")"
VIEW_EVAL_DEP="$(eval_dep "${#VIEW_IDS[@]}" "${VIEW_IDS[@]+"${VIEW_IDS[@]}"}")"

submit_eval() {
  local job_name="$1"
  local config="$2"
  local ckpt="$3"
  local dep="$4"
  local id
  if [[ -n "${dep}" ]]; then
    id="$(sbatch --parsable --dependency="${dep}" \
      --job-name="${job_name}" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${config}",CHECKPOINT="${ckpt}/last.pt",EVAL_JSON="${ckpt}/eval.json" \
      scripts/eval_phase2.sbatch)"
  else
    id="$(sbatch --parsable \
      --job-name="${job_name}" \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${config}",CHECKPOINT="${ckpt}/last.pt",EVAL_JSON="${ckpt}/eval.json" \
      scripts/eval_phase2.sbatch)"
  fi
  printf '%s\n' "${id%%;*}"
}

# Fallback afterok the last spare. DONE retargets eval onto the finishing
# chunk. If training was skipped because DONE already exists, eval has no dep.
EVAL_IPM="$(submit_eval lss-eval-ipm "${IPM_CONFIG}" "${IPM_DIR}" "${IPM_EVAL_DEP}")"
EVAL_VIEW="$(submit_eval lss-eval-view "${VIEW_CONFIG}" "${VIEW_DIR}" "${VIEW_EVAL_DEP}")"
# Collect waits afterok both evals. A failed eval leaves collect pending.
COLLECT_JOB="$(sbatch --parsable \
  --dependency=afterok:"${EVAL_IPM}":"${EVAL_VIEW}" \
  --job-name=lss-collect \
  --export=ALL,IPM_EVAL_JSON="${IPM_DIR}/eval.json",VIEW_EVAL_JSON="${VIEW_DIR}/eval.json" \
  scripts/collect_phase2.sbatch)"
COLLECT_JOB="${COLLECT_JOB%%;*}"

write_jobs_file

echo
echo "Submitted:"
if [[ -n "${CACHE_JOB}" ]]; then
  echo "  cache      ${CACHE_JOB}    array 0-15 on short (at most 8 at a time)"
  echo "  finalize   ${FINALIZE_JOB}    afterok:${CACHE_JOB}"
else
  echo "  cache      skipped (manifest already complete)"
fi
if [[ ${#IPM_IDS[@]} -gt 0 ]]; then
  echo "  ipm        $(join_ids "${IPM_IDS[@]}")    ${IPM_CONFIG} -> ${IPM_DIR}"
else
  echo "  ipm        skipped (DONE)"
fi
if [[ ${#VIEW_IDS[@]} -gt 0 ]]; then
  echo "  view       $(join_ids "${VIEW_IDS[@]}")    ${VIEW_CONFIG} -> ${VIEW_DIR}"
else
  echo "  view       skipped (DONE)"
fi
echo "  eval-ipm   ${EVAL_IPM}    gpu-short, afterok the last IPM chunk until DONE retargets it"
echo "  eval-view  ${EVAL_VIEW}    gpu-short, afterok the last view chunk until DONE retargets it"
echo "  collect    ${COLLECT_JOB}    writes results/results.md after both evals"
echo
echo "IPM and view train at the same time. Each run's later chunks are afterany,"
echo "so a walltime resumes. A real failure writes STOP and the eval does not start."
echo "When a chunk writes DONE it points eval at that chunk and cancels the spare chunks."
echo
echo "Monitor:"
echo "  bash scripts/status_phase2.sh"
echo "  squeue -u ${USER}"
if [[ ${#IPM_IDS[@]} -gt 0 ]]; then
  echo "  tail -f outputs/slurm/lss-ipm-${IPM_IDS[0]}.out"
fi
if [[ ${#VIEW_IDS[@]} -gt 0 ]]; then
  echo "  tail -f outputs/slurm/lss-view-${VIEW_IDS[0]}.out"
fi
echo
echo "wandb is on for both runs (project lss-nuscenes). Run wandb login once if this account has not."
echo "If a compute node cannot reach api.wandb.ai, that job logs offline. Upload from this login node:"
echo "  bash scripts/sync_wandb.sh"
echo "Job ids are also in outputs/slurm/phase2-jobs.txt"
echo
echo "Scratch on Explorer is purged. These paths are not permanent:"
echo "  conda env          ${CONDA}"
echo "  ImageNet weights   ${TORCH_HOME}"
echo "  label cache        /scratch/${USER}/lss-bev-cache"
echo "  ipm checkpoints    ${IPM_DIR}"
echo "  view checkpoints   ${VIEW_DIR}"
echo "The collect job copies last.pt, best.pt when that file exists, the config, and the results"
echo "into ${LSS_RESULTS_DIR:-${HOME}/lss-results}/<run-name>."
echo "A checkpoint larger than ${LSS_CHECKPOINT_COPY_MAX_BYTES:-536870912} bytes is left on scratch with a warning."
