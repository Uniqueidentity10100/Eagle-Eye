#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --job-name=lss-collect
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Purpose: rewrite results/results.md from the two Phase 2 eval JSON files
# and copy each run off scratch. This job does not score models.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_SUBMIT_DIR
#   IPM_EVAL_JSON (default /scratch/$USER/lss-phase2-ipm/eval.json)
#   VIEW_EVAL_JSON (default /scratch/$USER/lss-phase2-view/eval.json)
#   LSS_RESULTS_DIR (default $HOME/lss-results)
#   LSS_CHECKPOINT_COPY_MAX_BYTES (default 536870912, 512 MiB)
#   CONDA_PREFIX_LSS via scripts/use_lss_python.sh
#
# Outputs: results/results.md; copies under $LSS_RESULTS_DIR/<run-name>
#
# Chain: scripts/run_phase2_full.sh submits this afterok both eval jobs.
#
# Copy the IPM and view eval JSON files into results/results.md.
# This does not score the models. The eval jobs already did that.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to collect results outside SLURM." >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# Absolute lss interpreter, PYTHONNOUSERSITE=1, and a sys.prefix check.
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export IPM_EVAL_JSON="${IPM_EVAL_JSON:-/scratch/${USER}/lss-phase2-ipm/eval.json}"
export VIEW_EVAL_JSON="${VIEW_EVAL_JSON:-/scratch/${USER}/lss-phase2-view/eval.json}"
mkdir -p outputs/slurm results

"${LSS_PYTHON}" tools/collect_phase2_results.py \
  --ipm "${IPM_EVAL_JSON}" \
  --view "${VIEW_EVAL_JSON}" \
  --output results/results.md

# /scratch is purged. Copy the checkpoints, config, and results off it.
# A checkpoint over the size limit is skipped with a warning.
RESULTS_ROOT="${LSS_RESULTS_DIR:-${HOME}/lss-results}"
MAX_BYTES="${LSS_CHECKPOINT_COPY_MAX_BYTES:-536870912}"
"${LSS_PYTHON}" tools/archive_phase2.py \
  --dest-root "${RESULTS_ROOT}" \
  --checkpoint-dir "$(dirname "${IPM_EVAL_JSON}")" \
  --config configs/phase2_front.yaml \
  --json "${IPM_EVAL_JSON}" \
  --json results/results.md \
  --max-bytes "${MAX_BYTES}"
"${LSS_PYTHON}" tools/archive_phase2.py \
  --dest-root "${RESULTS_ROOT}" \
  --checkpoint-dir "$(dirname "${VIEW_EVAL_JSON}")" \
  --config configs/phase2_view.yaml \
  --json "${VIEW_EVAL_JSON}" \
  --json results/results.md \
  --max-bytes "${MAX_BYTES}"
echo "Persistent copies are under ${RESULTS_ROOT}. Scratch is not permanent."
