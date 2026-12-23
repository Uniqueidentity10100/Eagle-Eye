#!/bin/bash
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
