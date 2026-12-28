#!/bin/bash
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=lss-cache-phase4-finalize
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# After every Phase 4 cache shard succeeds, write the manifest for
# configs/phase4_lss.yaml. Training waits on this job.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to finalize the cache outside SLURM." >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase4_lss.yaml}"
mkdir -p outputs/slurm

"${LSS_PYTHON}" tools/finalize_label_cache.py --config "${LSS_CONFIG}"
