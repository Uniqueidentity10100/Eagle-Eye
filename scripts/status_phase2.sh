#!/bin/bash
# Purpose: print Phase 2 chain status from logs and SLURM. Does not train
# or evaluate.
#
# Inputs / env:
#   CONDA_PREFIX_LSS (default /scratch/$USER/envs/lss). Falls back to python3
#   because tools/phase2_status.py is written to run without OpenCV.
#
# Outputs: status text from tools/phase2_status.py (queue, step, IoU, FLAG)
#
# Chain: login-node monitor after scripts/run_phase2_full.sh.
#
# Phase 2 chain status. Safe on the login node: it reads logs and asks SLURM.
# It does not train or evaluate.
#
#   bash scripts/status_phase2.sh

set -euo pipefail
cd "$(dirname "$0")/.."

CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
if [[ -x "${CONDA}/bin/python" ]]; then
  PY="${CONDA}/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "python3 was not found, so the status report cannot be printed." >&2
  exit 1
fi
exec "${PY}" tools/phase2_status.py
