#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=lss-profile-loader
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Time the six-camera loader on the same 8 CPUs as training. gpu-short,
# not the login node. Does not train. Measures steady-state throughput
# after warmup, host-to-device copy with and without pin_memory, and a
# half-resolution JPEG decode.

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Refusing to profile outside SLURM. Submit with: sbatch scripts/profile_loader.sbatch" >&2
  exit 1
fi
cd "${SLURM_SUBMIT_DIR}"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1
# shellcheck disable=SC1091
source scripts/use_lss_python.sh

export NUSCENES_ROOT="${NUSCENES_ROOT:-/scratch/${USER}/nuscenes}"
export LSS_CONFIG="${LSS_CONFIG:-configs/phase3_lss.yaml}"
mkdir -p outputs/slurm

echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"
"${LSS_PYTHON}" tools/profile_loader.py \
  --config "${LSS_CONFIG}" \
  --batches 40 \
  --workers 0,2,4,6,8 \
  --samples 32
