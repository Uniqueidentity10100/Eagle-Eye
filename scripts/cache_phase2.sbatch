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

# Purpose: write the Phase 2 / Phase 3 BEV label npz files on the CPU
# partition. Each array task owns the samples whose index modulo 16 equals
# the task id, for train and then val.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_ARRAY_TASK_ID, SLURM_SUBMIT_DIR (set by SLURM)
#   NUSCENES_ROOT (default /scratch/$USER/nuscenes)
#   TORCH_HOME (default /scratch/$USER/torch; created, not used for labels)
#   NUM_SHARDS (default 16; must match --array=0-15)
#   CONDA_PREFIX_LSS via scripts/use_lss_python.sh
#
# Outputs: uint8 npz files under
#   /scratch/$USER/lss-bev-cache/v1.0-trainval/{train,val}/<token>.npz
#   plus meta.json in each split directory. Logs: outputs/slurm/lss-cache-<array>_<task>.out
#
# Chain: scripts/run_phase2_full.sh and scripts/run_phase3_full.sh submit
# this array when tools/check_label_cache.py exits 2. Finalize runs afterok
# the whole array. Training waits afterok the finalize job.
#
# CPU label cache for Phase 2. Each array task writes the samples whose
# index modulo 16 equals the task id, for train and then val. `short` is the
# CPU partition used in the README; 2 hours matches that example. Eight tasks
# run at a time so the map expansion is not loaded everywhere at once.
# Existing npz files are skipped, so a timed-out array can be submitted again.
# The config is configs/phase2_front.yaml because Phase 2 and Phase 3 share
# that label spec (grid, categories, visibility floor, trainval version).

set -euo pipefail
# Refuse a bare bash run: label rasterization is compute-node work.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to cache labels outside SLURM. Submit with: bash scripts/run_phase2_full.sh" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# Absolute lss interpreter, PYTHONNOUSERSITE=1, and a sys.prefix check.
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/torch}"
mkdir -p "${TORCH_HOME}" outputs/slurm

# Array id is required. NUM_SHARDS defaults to 16 to match --array=0-15.
SHARD="${SLURM_ARRAY_TASK_ID:?array task id is required}"
NSHARDS="${NUM_SHARDS:-16}"

# Train first, then val. A later finalize job checks that every token has an npz.
"${LSS_PYTHON}" tools/precompute_labels.py \
  --config configs/phase2_front.yaml \
  --split train \
  --shard-index "${SHARD}" \
  --num-shards "${NSHARDS}"
"${LSS_PYTHON}" tools/precompute_labels.py \
  --config configs/phase2_front.yaml \
  --split val \
  --shard-index "${SHARD}" \
  --num-shards "${NSHARDS}"
