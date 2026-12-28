#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-15%8
#SBATCH --job-name=lss-cache-phase4
#SBATCH --output=outputs/slurm/%x-%A_%a.out
#SBATCH --error=outputs/slurm/%x-%A_%a.err

# CPU label cache for Phase 4. Same shard layout as Phase 2, but the config
# defaults to configs/phase4_lss.yaml so the cell-center cache is written to
# labels.cache_dir and the Phase 2/3 cache is left alone.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to cache labels outside SLURM. Submit with: bash scripts/run_phase4_full.sh" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase4_lss.yaml}"
mkdir -p "${TORCH_HOME}" outputs/slurm

SHARD="${SLURM_ARRAY_TASK_ID:?array task id is required}"
NSHARDS="${NUM_SHARDS:-16}"

"${LSS_PYTHON}" tools/precompute_labels.py \
  --config "${LSS_CONFIG}" \
  --split train \
  --shard-index "${SHARD}" \
  --num-shards "${NSHARDS}"
"${LSS_PYTHON}" tools/precompute_labels.py \
  --config "${LSS_CONFIG}" \
  --split val \
  --shard-index "${SHARD}" \
  --num-shards "${NSHARDS}"
