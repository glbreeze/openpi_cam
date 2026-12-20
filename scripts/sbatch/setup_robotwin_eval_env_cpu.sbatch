#!/bin/bash
#SBATCH --job-name=robotwin_env
#SBATCH --output=/scratch/yp2841/geometry-vla/openpi_cam/log/robotwin_env/slurm-%j.out
#SBATCH --error=/scratch/yp2841/geometry-vla/openpi_cam/log/robotwin_env/slurm-%j.err
#SBATCH --account=torch_pr_676_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail

GEO_ROOT=${GEO_ROOT:-/scratch/yp2841/geometry-vla}
REPO_ROOT=${REPO_ROOT:-${GEO_ROOT}/openpi_cam}
ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-${GEO_ROOT}/RoboTwin}
ROBOTWIN_ENV=${ROBOTWIN_ENV:-${GEO_ROOT}/.envs/robotwin2}
CUROBO_REF=${CUROBO_REF:-v0.7.8}
CUROBO_SRC=${CUROBO_SRC:-${ROBOTWIN_ROOT}/envs/curobo_${CUROBO_REF}}

JOB_TMP_ROOT=${JOB_TMP_ROOT:-/scratch/yp2841/tmp/robotwin_env_${SLURM_JOB_ID:-$$}}
export TMPDIR=${JOB_TMP_ROOT}/tmp
export HOME=${JOB_TMP_ROOT}/home
export XDG_CACHE_HOME=${JOB_TMP_ROOT}/xdg
export XDG_CONFIG_HOME=${JOB_TMP_ROOT}/xdg_config
export XDG_STATE_HOME=${JOB_TMP_ROOT}/xdg_state
export CONDA_PKGS_DIRS=${JOB_TMP_ROOT}/conda_pkgs
export PIP_CACHE_DIR=${GEO_ROOT}/.cache/pip
export TORCH_EXTENSIONS_DIR=${GEO_ROOT}/.cache/torch_extensions/robotwin_eval
export CUDA_HOME=${ROBOTWIN_ENV}
export PATH=${ROBOTWIN_ENV}/bin:${PATH}
export LD_LIBRARY_PATH=${ROBOTWIN_ENV}/lib64:${ROBOTWIN_ENV}/lib:${LD_LIBRARY_PATH:-}
export MAX_JOBS=${MAX_JOBS:-8}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;8.9;9.0"}

mkdir -p \
  "${TMPDIR}" "${HOME}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_STATE_HOME}" \
  "${CONDA_PKGS_DIRS}" "${PIP_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" \
  "${REPO_ROOT}/log/robotwin_env"

module load anaconda3/2025.06

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

if [[ -e "${ROBOTWIN_ENV}" && ! -x "${ROBOTWIN_ENV}/bin/python" ]]; then
  backup="${ROBOTWIN_ENV}.broken.${SLURM_JOB_ID:-$$}"
  echo "Existing incomplete env found; moving to ${backup}"
  mv "${ROBOTWIN_ENV}" "${backup}"
fi

if [[ ! -x "${ROBOTWIN_ENV}/bin/python" ]]; then
  conda create -p "${ROBOTWIN_ENV}" -y python=3.10 pip
fi

conda install -p "${ROBOTWIN_ENV}" -y --override-channels -c "nvidia/label/cuda-12.1.0" \
  cuda-nvcc cuda-cudart-dev cuda-cccl \
  libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev libcufft-dev cuda-libraries-dev

"${ROBOTWIN_ENV}/bin/python" -m pip install -U pip "setuptools<70" wheel ninja

cd "${ROBOTWIN_ROOT}"
"${ROBOTWIN_ENV}/bin/python" -m pip install -r script/requirements.txt
"${ROBOTWIN_ENV}/bin/python" -m pip install \
  "warp-lang==1.4.2" \
  "setuptools<70" \
  "websockets>=11.0" \
  numpy-quaternion \
  setuptools_scm \
  yourdfpy \
  importlib_resources
"${ROBOTWIN_ENV}/bin/python" -m pip install -e "${REPO_ROOT}/packages/openpi-client"

SAPIEN_LOC=$("${ROBOTWIN_ENV}/bin/python" -m pip show sapien | awk '/Location/{print $2}')/sapien
if [[ -f "${SAPIEN_LOC}/wrapper/urdf_loader.py" ]]; then
  sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "${SAPIEN_LOC}/wrapper/urdf_loader.py"
fi

MPLIB_LOC=$("${ROBOTWIN_ENV}/bin/python" -m pip show mplib | awk '/Location/{print $2}')/mplib
if [[ -f "${MPLIB_LOC}/planner.py" ]]; then
  sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "${MPLIB_LOC}/planner.py"
fi

if ! "${ROBOTWIN_ENV}/bin/python" - <<'PY'
import pytorch3d._C
PY
then
  "${ROBOTWIN_ENV}/bin/python" -m pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation
fi

mkdir -p "$(dirname -- "${CUROBO_SRC}")"
if [[ ! -d "${CUROBO_SRC}/.git" ]]; then
  if [[ -e "${CUROBO_SRC}" ]]; then
    backup="${CUROBO_SRC}.preinstall.${SLURM_JOB_ID:-$$}"
    echo "Existing non-git curobo path found; moving to ${backup}"
    mv "${CUROBO_SRC}" "${backup}"
  fi
  git clone --branch "${CUROBO_REF}" --depth 1 https://github.com/NVlabs/curobo.git "${CUROBO_SRC}"
else
  git -C "${CUROBO_SRC}" checkout "${CUROBO_REF}"
fi

"${ROBOTWIN_ENV}/bin/python" -m pip install -e "${CUROBO_SRC}" --no-build-isolation

"${ROBOTWIN_ENV}/bin/nvcc" --version
"${ROBOTWIN_ENV}/bin/ninja" --version

PYTHONPATH="${CUROBO_SRC}/src:${PYTHONPATH:-}" "${ROBOTWIN_ENV}/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
import sapien
print("sapien", sapien.__version__)
import mplib
print("mplib", getattr(mplib, "__version__", "?"))
import open3d
print("open3d", open3d.__version__)
import pytorch3d._C
print("pytorch3d", __import__("pytorch3d").__version__)
import warp
print("warp", warp.__version__)
import curobo
from curobo.types.math import Pose
print("curobo", getattr(curobo, "__file__", "<namespace>"), Pose)
PY

echo "RoboTwin eval environment is ready at ${ROBOTWIN_ENV}"
