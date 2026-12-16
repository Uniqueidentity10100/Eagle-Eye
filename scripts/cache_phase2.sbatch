#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-15%8
#SBATCH --job-name=lss-cache
#SBATCH --output=outputs/slurm/%x-%A_%a.out
#SBATCH --error=outputs/slurm/%x-%A_%a.err

# CPU label cache for Phase 2. Each array task writes the samples whose
# index modulo 16 equals the task id, for train and then val. `short` is the
# CPU partition used in the README; 2 hours matches that example. Eight tasks
# run at a time so the map expansion is not loaded everywhere at once.
# Existing npz files are skipped, so a timed-out array can be submitted again.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to cache labels outside SLURM. Submit with: bash scripts/run_phase2_full.sh" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# shellcheck disable=SC1091
source activate "${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
mkdir -p "${TORCH_HOME}" outputs/slurm

SHARD="${SLURM_ARRAY_TASK_ID:?array task id is required}"
NSHARDS="${NUM_SHARDS:-16}"

python tools/precompute_labels.py \
  --config configs/phase2_front.yaml \
  --split train \
  --shard-index "${SHARD}" \
  --num-shards "${NSHARDS}"
python tools/precompute_labels.py \
  --config configs/phase2_front.yaml \
  --split val \
  --shard-index "${SHARD}" \
  --num-shards "${NSHARDS}"
