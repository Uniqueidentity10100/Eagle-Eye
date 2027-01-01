#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --job-name=lss-phase3-rescore-collect
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Append the Phase 3 cell-center rescore row. Leaves the original
# phase3-lss-resnet18 row and /scratch/$USER/lss-phase3/eval.json in place.
# Archive copies go under ~/lss-results/<run.slug>, not the human-readable name.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to collect results outside SLURM." >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export LSS_RUNS_ROOT="${LSS_RUNS_ROOT:-/scratch/${USER}}"
export LSS_EVAL_JSON="${LSS_EVAL_JSON:-${LSS_RUNS_ROOT}/lss-phase3-rescore-cell/eval.json}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase3_rescore_cell.yaml}"
mkdir -p outputs/slurm results

if [[ "${LSS_EVAL_JSON}" == "/scratch/${USER}/lss-phase3/eval.json" ]]; then
  echo "Refusing to collect the original Phase 3 eval.json as the rescore." >&2
  exit 1
fi

"${LSS_PYTHON}" tools/collect_phase3_results.py \
  --lss "${LSS_EVAL_JSON}" \
  --output results/results.md

RESULTS_ROOT="${LSS_RESULTS_DIR:-${HOME}/lss-results}"
MAX_BYTES="${LSS_CHECKPOINT_COPY_MAX_BYTES:-536870912}"
"${LSS_PYTHON}" tools/archive_phase2.py \
  --dest-root "${RESULTS_ROOT}" \
  --checkpoint-dir "$(dirname "${LSS_EVAL_JSON}")" \
  --config "${LSS_CONFIG}" \
  --json "${LSS_EVAL_JSON}" \
  --json results/results.md \
  --max-bytes "${MAX_BYTES}"
echo "Persistent copies are under ${RESULTS_ROOT}. Scratch is not permanent."
