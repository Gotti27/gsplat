#!/usr/bin/env bash
# Provision the portable wheel stack under PREFIX (default $HOME/gsplat-workspace):
# uv 0.13.8, Python 3.14.10, torch 2.14.1+cu126, gsplat v1.6.0+leo2 wheel,
# trainer/viewer dependencies, and a pinned gsplat checkout for examples/.
# Idempotent; run on a login node with internet access.
#
#   bash scripts/bootstrap_cluster.sh [--prefix DIR]
set -euo pipefail

PREFIX="${PREFIX:-$HOME/gsplat-workspace}"
while (($#)); do
    case "$1" in
        --prefix) PREFIX="${2:?missing directory}"; shift 2 ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) echo "bootstrap: unknown argument: $1" >&2; exit 2 ;;
    esac
done

UV_VERSION="${UV_VERSION:-0.13.8}"
PY_VERSION="${PY_VERSION:-3.14.10}"
TORCH_VERSION="${TORCH_VERSION:-2.14.1+cu126}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.29.1+cu126}"
WHEEL_URL="${WHEEL_URL:-https://github.com/Gotti27/gsplat/releases/download/v1.6.0+leo2/gsplat-1.6.0+leo2-cp314-cp314-linux_x86_64.whl}"
REPO_URL="${REPO_URL:-https://github.com/Gotti27/gsplat.git}"
REPO_REF="${REPO_REF:-ab31ab63e933c1bcd6aa0c551cc294e35f7e25e9}"

export UV_INSTALL_DIR="$PREFIX/local/bin"
export UV_PYTHON_INSTALL_DIR="$PREFIX/local/python"
export UV_CACHE_DIR="$PREFIX/local/cache/uv"
mkdir -p "$UV_INSTALL_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" \
         "$PREFIX/envs" "$PREFIX/logs" "$PREFIX/runs"

if [[ ! -x "$UV_INSTALL_DIR/uv" ]]; then
    curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
fi
UV="$UV_INSTALL_DIR/uv"
"$UV" --version

REPO="$PREFIX/original-gsplat"
if [[ ! -d "$REPO/.git" ]]; then
    git clone -q "$REPO_URL" "$REPO"
fi
git -C "$REPO" checkout -q "$REPO_REF"

PY="$PREFIX/envs/wheel214/bin/python"
if [[ ! -x "$PY" ]]; then
    "$UV" venv --python "$PY_VERSION" "$PREFIX/envs/wheel214"
fi

"$UV" pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu126 \
    "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
"$UV" pip install --python "$PY" "$WHEEL_URL"
"$UV" pip install --python "$PY" \
    "pycolmap>=3.10.0" "tyro>=0.8.8" viser \
    "nerfview @ git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787" \
    "imageio[ffmpeg]" "numpy>=2.0,<3" scipy scikit-learn tqdm torchmetrics==1.8.2 \
    opencv-python-headless piexif tensorboard tensorly pyyaml matplotlib splines Pillow \
    pytest pytest-check pytest-env

echo "== verify =="
"$PY" -c 'import gsplat, torch; print("gsplat", gsplat.__version__, "torch", torch.__version__)'

cat <<EOF

Bootstrap complete under $PREFIX
  repo: $REPO
  env:  $PREFIX/envs/wheel214
Stage a COLMAP scene at $PREFIX/data/mip360/<scene>, then from the repo:
  hpc submit -t 00:30:00 examples/smoke.sh
EOF
