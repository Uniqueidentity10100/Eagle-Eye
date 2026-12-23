# Source this from an sbatch script after `module load`.
# Jobs inherit the launch shell. `source activate` can fail quietly, and
# plain `python` can then resolve to the module interpreter or ~/.local.
# Call "${LSS_PYTHON}" instead of python.

export PYTHONNOUSERSITE=1
LSS_ENV="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}"
LSS_PYTHON="${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}/bin/python"

if [[ ! -x "${LSS_PYTHON}" ]]; then
  echo "Missing interpreter ${LSS_PYTHON}." >&2
  echo "Create the env on a CPU compute node; see requirements/README.md." >&2
  exit 1
fi

if [[ -f "${LSS_ENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${LSS_ENV}/bin/activate" || true
elif command -v activate >/dev/null 2>&1; then
  # Older module layouts expose `activate` on PATH after `module load anaconda3`.
  # shellcheck disable=SC1091
  source activate "${LSS_ENV}" || true
fi

prefix="$("${LSS_PYTHON}" -c 'import sys; print(sys.prefix)')"
env_real="$(cd "${LSS_ENV}" && pwd -P)"
prefix_real="$(cd "${prefix}" && pwd -P)"
if [[ "${prefix_real}" != "${env_real}" ]]; then
  echo "Refusing to run: ${LSS_PYTHON} sys.prefix is ${prefix}, expected ${LSS_ENV}." >&2
  echo "The job did not enter the lss env. Do not use the module python or ~/.local." >&2
  exit 1
fi
