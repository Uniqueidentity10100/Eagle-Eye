#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-phase4-throughput
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# End-to-end Phase 4 throughput, before (9c45dbc) and after the cheap-metrics
# change. gpu-short, 8 workers, 16 CPUs. Throwaway dirs only. Does not touch
# /scratch/$USER/lss-phase4, results/results.md, or ~/lss-results.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to measure throughput outside SLURM. Submit with: sbatch scripts/throughput_phase4.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export WANDB_MODE=disabled
REAL_PHASE4="/scratch/${USER}/lss-phase4"
WORK="${THROUGHPUT_DIR:-/scratch/${USER}/lss-phase4-throughput-${SLURM_JOB_ID}}"
BEFORE_SRC="${WORK}/before-src"
WARMUP="${THROUGHPUT_WARMUP:-30}"
STEPS="${THROUGHPUT_STEPS:-300}"
BEFORE_COMMIT="${THROUGHPUT_BEFORE_COMMIT:-9c45dbc}"

if [[ "${WORK}" == "${REAL_PHASE4}" ]]; then
  echo "Refusing to write the real Phase 4 checkpoint dir ${REAL_PHASE4}." >&2
  exit 1
fi
case "${WORK}" in
  "${HOME}/lss-results"|"${HOME}/lss-results/"*|"${SLURM_SUBMIT_DIR}/results"|"${SLURM_SUBMIT_DIR}/results/"*)
    echo "Refusing to write results.md or ~/lss-results." >&2
    exit 1
    ;;
esac

cleanup() {
  if git -C "${SLURM_SUBMIT_DIR}" worktree list --porcelain | grep -q "worktree ${BEFORE_SRC}"; then
    git -C "${SLURM_SUBMIT_DIR}" worktree remove --force "${BEFORE_SRC}" || true
  fi
  rm -rf "${WORK}"
}
trap cleanup EXIT

mkdir -p "${WORK}" "${TORCH_HOME}" outputs/slurm
echo "throughput work dir ${WORK}"
echo "real Phase 4 dir ${REAL_PHASE4} is not used"

git worktree add --detach "${BEFORE_SRC}" "${BEFORE_COMMIT}"

write_config() {
  local dest="$1"
  local ckpt="$2"
  "${LSS_PYTHON}" - "${SLURM_SUBMIT_DIR}/configs/phase4_lss.yaml" "${dest}" "${ckpt}" <<'PY'
import sys
from pathlib import Path
import yaml
src, dest, ckpt = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(Path(src).read_text())
cfg["train"]["checkpoint_dir"] = ckpt
cfg["wandb"]["enabled"] = False
cfg["data"]["num_workers"] = 8
Path(dest).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
}

run_leg() {
  local label="$1"
  local root="$2"
  local ckpt="$3"
  local total="$4"
  local config="${WORK}/${label}.yaml"
  mkdir -p "${ckpt}"
  write_config "${config}" "${ckpt}"
  echo "=== ${label} max-steps ${total} root ${root} ckpt ${ckpt} ===" >&2
  (
    cd "${root}"
    export CHECKPOINT_DIR="${ckpt}"
    export WANDB_MODE=disabled
    "${LSS_PYTHON}" -c "from pathlib import Path; import os, sys; sys.path.insert(0, '${SLURM_SUBMIT_DIR}'); from tools.measure_train_throughput import refuse_real_run; refuse_real_run(Path(os.environ['CHECKPOINT_DIR']))"
    "${LSS_PYTHON}" train.py --config "${config}" --max-steps "${total}" --no-resume
  ) >&2
}

time_leg() {
  local label="$1"
  local root="$2"
  local warm_ckpt="${WORK}/${label}-warm"
  local full_ckpt="${WORK}/${label}-full"
  local t0 t1 warm_s full_s
  t0="$(date +%s.%N)"
  run_leg "${label}-warmup" "${root}" "${warm_ckpt}" "${WARMUP}"
  t1="$(date +%s.%N)"
  warm_s="$(awk -v a="${t0}" -v b="${t1}" 'BEGIN { printf "%.6f", b - a }')"
  t0="$(date +%s.%N)"
  run_leg "${label}-full" "${root}" "${full_ckpt}" "$((WARMUP + STEPS))"
  t1="$(date +%s.%N)"
  full_s="$(awk -v a="${t0}" -v b="${t1}" 'BEGIN { printf "%.6f", b - a }')"
  awk -v label="${label}" -v warm="${warm_s}" -v full="${full_s}" -v steps="${STEPS}" 'BEGIN {
    steady = full - warm
    rate = steady / steps
    printf "throughput %s warmup_s %.3f full_s %.3f steady_s %.3f steps %d s_per_step %.4f\n", label, warm, full, steady, steps, rate
  }'
}

BEFORE_LINE="$(time_leg before "${BEFORE_SRC}")"
echo "${BEFORE_LINE}"
AFTER_LINE="$(time_leg after "${SLURM_SUBMIT_DIR}")"
echo "${AFTER_LINE}"
BEFORE_RATE="$(awk '{ print $NF }' <<<"${BEFORE_LINE}")"
AFTER_RATE="$(awk '{ print $NF }' <<<"${AFTER_LINE}")"
awk -v before="${BEFORE_RATE}" -v after="${AFTER_RATE}" 'BEGIN {
  speedup = (after > 0) ? before / after : 0
  printf "throughput speedup %.3fx (before %.4f s/step, after %.4f s/step)\n", speedup, before, after
}'
echo "Expect two s_per_step lines and one speedup line. Throwaway dirs are removed on exit."
