#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=lss-phase4-ablation-mem
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Batch-16 memory and a short steady forward/backward for the Phase 4
# reference and ablations a1, a2, b, c, d. Does not train a run. gpu-short,
# not the login node.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to measure memory outside SLURM. Submit with: sbatch scripts/check_phase4_ablation_memory.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
mkdir -p outputs/slurm "${TORCH_HOME}"

"${LSS_PYTHON}" tools/check_ablation_memory.py --device cuda --warmup 2 --steps 4
echo "Expect one estimate line and one measure line per config, including fits True or False."
