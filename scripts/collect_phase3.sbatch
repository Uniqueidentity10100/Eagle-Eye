#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --job-name=lss-phase3-collect
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Purpose: append the Phase 3 eval JSON to results/results.md and copy the
# run off scratch. Phase 2 rows stay in the table.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_SUBMIT_DIR
#   LSS_EVAL_JSON (default /scratch/$USER/lss-phase3/eval.json)
#   LSS_RESULTS_DIR (default $HOME/lss-results)
#   LSS_CHECKPOINT_COPY_MAX_BYTES (default 536870912, 512 MiB)
#   CONDA_PREFIX_LSS via scripts/use_lss_python.sh
#
# Outputs: results/results.md with the Phase 3 row appended; copies under
#   $LSS_RESULTS_DIR/<run-name>
#
# Chain: scripts/run_phase3_full.sh submits this afterok the Phase 3 eval.
# The archive helper is still tools/archive_phase2.py.
#
# Append the Phase 3 eval JSON to results/results.md and copy the run off scratch.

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

export LSS_EVAL_JSON="${LSS_EVAL_JSON:-/scratch/${USER}/lss-phase3/eval.json}"
mkdir -p outputs/slurm results

"${LSS_PYTHON}" tools/collect_phase3_results.py \
  --lss "${LSS_EVAL_JSON}" \
  --output results/results.md

# Scratch is purged. Copy last.pt / best.pt when they fit the size limit.
RESULTS_ROOT="${LSS_RESULTS_DIR:-${HOME}/lss-results}"
MAX_BYTES="${LSS_CHECKPOINT_COPY_MAX_BYTES:-536870912}"
"${LSS_PYTHON}" tools/archive_phase2.py \
  --dest-root "${RESULTS_ROOT}" \
  --checkpoint-dir "$(dirname "${LSS_EVAL_JSON}")" \
  --config configs/phase3_lss.yaml \
  --json "${LSS_EVAL_JSON}" \
  --json results/results.md \
  --max-bytes "${MAX_BYTES}"
echo "Persistent copies are under ${RESULTS_ROOT}. Scratch is not permanent."
