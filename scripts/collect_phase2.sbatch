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
# shellcheck disable=SC1091
source activate "${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"

export IPM_EVAL_JSON="${IPM_EVAL_JSON:-/scratch/${USER}/lss-phase2-ipm/eval.json}"
export VIEW_EVAL_JSON="${VIEW_EVAL_JSON:-/scratch/${USER}/lss-phase2-view/eval.json}"
mkdir -p outputs/slurm results

python tools/collect_phase2_results.py \
  --ipm "${IPM_EVAL_JSON}" \
  --view "${VIEW_EVAL_JSON}" \
  --output results/results.md
