#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=lss-cache-finalize
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Purpose: after every cache array task succeeds, confirm each train and val
# token has an npz and write the manifest.
#
# Inputs / env:
#   SLURM_JOB_ID, SLURM_SUBMIT_DIR
#   NUSCENES_ROOT (default /scratch/$USER/nuscenes)
#   CONDA_PREFIX_LSS via scripts/use_lss_python.sh
#   Config is configs/phase2_front.yaml (shared Phase 2 / Phase 3 label spec)
#
# Outputs: /scratch/$USER/lss-bev-cache/v1.0-trainval/manifest.json
#
# Chain: launchers submit this with --dependency=afterok:<cache-array>.
# afterok means every array task must exit 0. Training waits afterok this
# job. No manifest means the next launcher submit will not skip the cache.
#
# After every cache array task succeeds, check that each train and val token
# has an npz and write the manifest. No manifest means the launcher will
# not skip the cache on the next submit.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to finalize the cache outside SLURM." >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# Absolute lss interpreter, PYTHONNOUSERSITE=1, and a sys.prefix check.
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
mkdir -p outputs/slurm

"${LSS_PYTHON}" tools/finalize_label_cache.py --config configs/phase2_front.yaml
