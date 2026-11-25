#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export XDG_CACHE_HOME="$PWD/.cache"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$PWD/.cache/pip"
export TORCH_HOME="$PWD/.cache/torch"
export YOLO_CONFIG_DIR="$PWD/.runtime/ultralytics"
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export TMPDIR="$PWD/.cache/tmp"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TMPDIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "错误：未找到 python3（推荐 Python 3.10/3.11）" >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "错误：未找到 FFmpeg。Ubuntu/Debian: sudo apt install ffmpeg" >&2
  exit 1
fi

python3 -m venv .venv
. .venv/bin/activate

TORCH_CHANNEL=cpu
if command -v nvidia-smi >/dev/null 2>&1; then TORCH_CHANNEL=cu128; fi
echo "Testing package mirrors..."
MIRROR_JSON=$(python scripts/select_mirrors.py --torch-channel "$TORCH_CHANNEL")
PYPI_INDEX=$(python -c 'import json,sys; print(json.load(sys.stdin)["pypi"]["url"])' <<<"$MIRROR_JSON")
PYPI_NAME=$(python -c 'import json,sys; print(json.load(sys.stdin)["pypi"]["name"])' <<<"$MIRROR_JSON")
TORCH_INDEX=$(python -c 'import json,sys; print(json.load(sys.stdin)["torch"]["url"])' <<<"$MIRROR_JSON")
TORCH_NAME=$(python -c 'import json,sys; print(json.load(sys.stdin)["torch"]["name"])' <<<"$MIRROR_JSON")
echo "Selected PyPI mirror: $PYPI_NAME"
echo "Selected PyTorch mirror: $TORCH_NAME"

python -m pip install --upgrade pip -i "$PYPI_INDEX"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "检测到 NVIDIA GPU，安装 CUDA 12.8 版 PyTorch..."
  python -m pip install "torch==2.7.1" "torchvision==0.22.1" --index-url "$TORCH_INDEX"
else
  echo "未检测到 NVIDIA GPU，安装 CPU 版 PyTorch..."
  python -m pip install "torch==2.7.1" "torchvision==0.22.1" --index-url "$TORCH_INDEX"
fi
python -m pip install -r requirements-core.txt -i "$PYPI_INDEX"
python -m pip install -r requirements.txt -i "$PYPI_INDEX" --extra-index-url "$TORCH_INDEX"
python scripts/download_models.py
python scripts/verify_install.py

mkdir -p videos outputs templates weights
echo "安装完成。运行 scripts/run_linux.sh 启动应用。"
