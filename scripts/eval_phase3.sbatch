#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=lss-phase3-eval
#SBATCH --mail-type=FAIL,END
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Purpose: val-split IoU for one Phase 3 checkpoint on gpu-short.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_SUBMIT_DIR
#   NUSCENES_ROOT, TORCH_HOME
#   LSS_CONFIG (default configs/phase3_lss.yaml)
#   CHECKPOINT (default /scratch/$USER/lss-phase3/last.pt)
#   EVAL_JSON (default <checkpoint-dir>/eval.json); eval.py reads this env
#   CONDA_PREFIX_LSS via scripts/use_lss_python.sh
#
# Outputs: eval.json next to the checkpoint; eval.py also appends
#   results/results.md. Logs: outputs/slurm/<job-name>-<job>.out
#
# Chain: scripts/run_phase3_full.sh and scripts/run_phase3_debug.sh submit
# this afterok the last training chunk as a fallback. The chunk that writes
# DONE retargets eval onto itself with scripts/phase2_release_eval.sh.
# A STOP file keeps that release from firing.
#
# Val-split IoU for a Phase 3 checkpoint. gpu-short, so this does not run on
# a login node.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to evaluate outside SLURM. Submit with: sbatch scripts/eval_phase3.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# Absolute lss interpreter, PYTHONNOUSERSITE=1, and a sys.prefix check.
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase3_lss.yaml}"
export CHECKPOINT="${CHECKPOINT:-/scratch/${USER}/lss-phase3/last.pt}"
# eval.py writes EVAL_JSON when that variable is set, else <checkpoint>/eval.json.
export EVAL_JSON="${EVAL_JSON:-$(dirname "${CHECKPOINT}")/eval.json}"
mkdir -p "${TORCH_HOME}" outputs/slurm "$(dirname "${EVAL_JSON}")"

"${LSS_PYTHON}" eval.py --config "${LSS_CONFIG}" --checkpoint "${CHECKPOINT}"
