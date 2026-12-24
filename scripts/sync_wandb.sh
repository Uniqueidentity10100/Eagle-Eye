#!/bin/bash
# Purpose: upload offline wandb runs from the Explorer login node, where
# api.wandb.ai is reachable.
#
# Inputs / env:
#   argv: optional extra wandb directories
#   CONDA_PREFIX_LSS (default /scratch/$USER/envs/lss) for the wandb binary
#   Refuses to run when SLURM_JOB_ID is set
#
# Outputs: wandb sync of each found directory. Exit 0 if nothing to upload.
#
# Chain: after a compute job set WANDB_MODE=offline. Default dirs are
# ./wandb, lss-phase2-ipm/wandb, and lss-phase2-view/wandb. Phase 3 dirs
# are not in that default list; pass them as extra arguments.
#
# Upload offline wandb runs. Run this on the Explorer login node, where
# api.wandb.ai is reachable. Compute nodes that cannot reach wandb already
# set WANDB_MODE=offline and write runs under each checkpoint directory.
#
#   bash scripts/sync_wandb.sh
#   bash scripts/sync_wandb.sh /path/to/extra/wandb

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "Run bash scripts/sync_wandb.sh on the login node, not inside a batch job." >&2
  exit 1
fi

# Login-node reachability probe. This is python3, not the training interpreter.
if ! python3 -c 'import socket; socket.create_connection(("api.wandb.ai", 443), 10)'; then
  echo "api.wandb.ai is not reachable from this machine, so the upload cannot start." >&2
  exit 1
fi

CONDA="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
if [[ -x "${CONDA}/bin/wandb" ]]; then
  WANDB="${CONDA}/bin/wandb"
elif command -v wandb >/dev/null 2>&1; then
  WANDB="$(command -v wandb)"
else
  echo "wandb is not on PATH and not in ${CONDA}/bin." >&2
  echo "Activate the training env, or run this where that env is installed." >&2
  exit 1
fi

dirs=()
if [[ -d wandb ]]; then
  dirs+=(wandb)
fi
for run_dir in "/scratch/${USER}/lss-phase2-ipm/wandb" "/scratch/${USER}/lss-phase2-view/wandb"; do
  if [[ -d "${run_dir}" ]]; then
    dirs+=("${run_dir}")
  fi
done
if [[ $# -gt 0 ]]; then
  dirs+=("$@")
fi
if [[ ${#dirs[@]} -eq 0 ]]; then
  echo "No wandb directories found. Nothing to upload."
  exit 0
fi

shopt -s nullglob
for dir in "${dirs[@]}"; do
  runs=("${dir}/offline-run-"* "${dir}/run-"*)
  if [[ ${#runs[@]} -eq 0 ]]; then
    echo "No wandb runs in ${dir}"
    continue
  fi
  echo "Syncing ${dir}"
  "${WANDB}" sync "${dir}"
done
