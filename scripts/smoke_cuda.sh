#!/bin/bash
# Purpose: print whether torch can see a CUDA device, and the device name.
# Does not train.
#
# Inputs / env:
#   PYTHON (default python, else python3)
#   Environment Modules, when present, to load cuda/12.1.1
#
# Outputs: cuda_available True/False and device name (or cpu) on stdout
#
# Chain: manual probe inside a GPU allocation. Not submitted by the trainval
# launchers.
#
# CUDA visibility probe. Does not train.
#
# On Explorer, run this inside a GPU allocation (gpu-short, gpu, or an
# Open OnDemand gpu-interactive session), not on a login node:
#   module avail cuda
#   module load cuda/12.1.1
# cuda/12.1.1 matches pytorch-cuda=12.1 in requirements/environment.yml.
# module avail also lists cuda/12.3.0 and cuda/12.8.0; do not load those
# unless the env was built for that toolkit.
set -euo pipefail

if type module >/dev/null 2>&1; then
  module load cuda/12.1.1 || echo "module load cuda/12.1.1 failed. Run: module avail cuda"
else
  echo "No Environment Modules on this machine. On Explorer, inside a GPU job: module avail cuda && module load cuda/12.1.1"
fi

# This probe uses whatever python is on PATH. It does not source
# scripts/use_lss_python.sh.
PYTHON="${PYTHON:-python}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  PYTHON=python3
fi
"${PYTHON}" -c 'import torch; ok = torch.cuda.is_available(); print("cuda_available", ok); print("device", torch.cuda.get_device_name(0) if ok else "cpu")'
