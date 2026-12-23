# Environment

`environment.yml` is kept for reference. On Explorer the working env is built
with pip, because the `pytorch` and `nvidia` conda channels stopped publishing
after torch 2.5.

Build it on a CPU compute node, not the login node:

```bash
module load anaconda3/2024.06
module load cuda/12.1.1
export CONDA_PKGS_DIRS=/scratch/$USER/conda-pkgs
export PIP_CACHE_DIR=/scratch/$USER/pip-cache
conda create --prefix /scratch/$USER/envs/lss python=3.11 -c conda-forge
source activate /scratch/$USER/envs/lss
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy matplotlib pyyaml tqdm pytest opencv-python-headless nuscenes-devkit wandb
```

A pinned lock file will be added later from `pip freeze` on the cluster as
`requirements/lock-explorer.txt`.

GPU nodes have no internet. After the env exists, cache ImageNet weights on
the same kind of CPU compute node:

```bash
export PYTHONNOUSERSITE=1
export TORCH_HOME=/scratch/$USER/torch
/scratch/$USER/envs/lss/bin/python tools/cache_weights.py
```
