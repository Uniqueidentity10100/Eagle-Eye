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
# shellcheck disable=SC1091
source activate "${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
mkdir -p outputs/slurm

python tools/finalize_label_cache.py --config configs/phase2_front.yaml
