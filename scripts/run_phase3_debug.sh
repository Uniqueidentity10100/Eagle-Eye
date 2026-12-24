#!/bin/bash
# Purpose: submit the short Phase 3 chain that verifies eval-release on real
# SLURM. Chunk 1 trains 20 steps and writes DONE. Chunks 2 and 3 are spares.
#
# Inputs / env:
#   NUSCENES_ROOT, TORCH_HOME, CONDA_PREFIX_LSS, LSS_MAIL_USER
#   Requires configs/phase3_debug.yaml, the lss env, sbatch, cached weights,
#   and a complete trainval label manifest
#
# Outputs: three gpu-short training jobs, one eval job, and
#   outputs/slurm/phase3-debug-jobs.txt
#
# Chain: login-node launcher only. After chunk 1 finishes, run
#   bash scripts/report_phase3_release.sh
# Clear STOP and DONE in /scratch/$USER/lss-phase3-debug before a resubmit.
#
# Submit the short Phase 3 chain that verifies eval-release on real SLURM.
#
#   bash scripts/run_phase3_debug.sh
#
# Chunk 1 trains 20 steps and writes DONE. Chunks 2 and 3 are spares.
# The finishing chunk must cancel those spares and retarget eval.
# After the first chunk log shows DONE, run:
#   bash scripts/report_phase3_release.sh

set -euo pipefail
cd "$(dirname "$0")/.."

CHUNKS=3
NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
PYTHON="${CONDA}/bin/python"
TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
MAIL_USER="${LSS_MAIL_USER:-${USER}@northeastern.edu}"
LSS_DIR="/scratch/${USER}/lss-phase3-debug"
LSS_CONFIG="configs/phase3_debug.yaml"
JOBS_FILE="outputs/slurm/phase3-debug-jobs.txt"

echo "Phase 3 debug chain"
echo "  20 steps, then DONE. Spare chunks must be cancelled so eval can start."
echo "  This script only submits jobs."
echo

if [[ ! -f "${LSS_CONFIG}" ]]; then
  echo "Missing ${LSS_CONFIG}." >&2
  exit 1
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing ${PYTHON}." >&2
  exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch was not found. Run this on an Explorer login node." >&2
  exit 1
fi

mkdir -p outputs/slurm
# A leftover DONE would make chunk 1 skip training. STOP would block it.
if [[ -f "${LSS_DIR}/STOP" || -f "${LSS_DIR}/DONE" ]]; then
  echo "Clear the previous debug markers before resubmitting:" >&2
  echo "  rm -f ${LSS_DIR}/STOP ${LSS_DIR}/DONE" >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

export NUSCENES_ROOT
export PYTHONNOUSERSITE=1
export TORCH_HOME
# Bash-only weight preflight. Do not start a training Python on the login node.
if ! bash scripts/check_pretrained_weights.sh "${LSS_CONFIG}"; then
  echo "No jobs were submitted." >&2
  exit 1
fi

# check_label_cache.py reads one JSON manifest. Exit 0 means complete.
# This debug launcher requires that complete cache; it does not submit one.
set +e
"${PYTHON}" tools/check_label_cache.py --config "${LSS_CONFIG}"
cache_rc=$?
set -e
if [[ "${cache_rc}" -ne 0 ]]; then
  echo "Label cache is not ready for ${LSS_CONFIG}. Finish the Phase 2 cache first." >&2
  echo "No jobs were submitted." >&2
  exit 1
fi

LSS_IDS=()
prev=""
for ((i = 1; i <= CHUNKS; i++)); do
  if [[ "${i}" -gt 1 ]]; then
    # afterany: the next chunk starts even if this one exits 2 (walltime/cancel)
    # or is cancelled. STOP still makes the later chunk exit without training.
    id="$(sbatch --parsable --dependency=afterany:"${prev}" \
      --partition=gpu-short --time=02:00:00 \
      --job-name=lss-phase3-debug \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
      scripts/train_phase3.sbatch)"
  else
    id="$(sbatch --parsable \
      --partition=gpu-short --time=02:00:00 \
      --job-name=lss-phase3-debug \
      --mail-user="${MAIL_USER}" \
      --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",PHASE3_EXTERNAL_CHAIN=1,PHASE3_JOBS_FILE="${JOBS_FILE}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT_DIR="${LSS_DIR}" \
      scripts/train_phase3.sbatch)"
  fi
  # --parsable can print jobid;cluster. Keep the numeric id.
  id="${id%%;*}"
  LSS_IDS+=("${id}")
  prev="${id}"
done

join_ids() {
  local IFS=","
  printf '%s' "$*"
}

EVAL_LSS=""
write_jobs_file() {
  cat > "${JOBS_FILE}" <<EOF
LSS_JOBS=$(join_ids "${LSS_IDS[@]}")
EVAL_LSS_JOB=${EVAL_LSS}
LSS_DIR=${LSS_DIR}
NUSCENES_ROOT=${NUSCENES_ROOT}
EOF
}
# Write chunk ids before eval exists so a fast DONE can still name the spares.
write_jobs_file

last_index=$(( ${#LSS_IDS[@]} - 1 ))
# Fallback: eval waits afterok the last spare. DONE retargets it onto the
# finishing chunk and cancels the spares.
EVAL_LSS="$(sbatch --parsable --dependency=afterok:"${LSS_IDS[${last_index}]}" \
  --job-name=lss-eval-phase3-debug \
  --mail-user="${MAIL_USER}" \
  --export=ALL,NUSCENES_ROOT="${NUSCENES_ROOT}",LSS_CONFIG="${LSS_CONFIG}",CHECKPOINT="${LSS_DIR}/last.pt",EVAL_JSON="${LSS_DIR}/eval.json" \
  scripts/eval_phase3.sbatch)"
EVAL_LSS="${EVAL_LSS%%;*}"
write_jobs_file

echo "Submitted debug chain:"
echo "  chunks  $(join_ids "${LSS_IDS[@]}")"
echo "  eval    ${EVAL_LSS}    afterok the last spare until DONE retargets it"
echo
echo "Watch the first chunk:"
echo "  tail -f outputs/slurm/lss-phase3-debug-${LSS_IDS[0]}.out"
echo
echo "When that log says it reached the step count, print the real SLURM state:"
echo "  bash scripts/report_phase3_release.sh ${JOBS_FILE}"
echo
echo "That report prints sacct for the spare chunks and the eval start time."
echo "Spare chunks should be CANCELLED. Eval Start should follow the DONE chunk,"
echo "not an empty spare slot."
