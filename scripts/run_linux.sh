#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export XDG_CACHE_HOME="$PWD/.cache"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export TORCH_HOME="$PWD/.cache/torch"
export YOLO_CONFIG_DIR="$PWD/.runtime/ultralytics"
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export TMPDIR="$PWD/.cache/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TORCH_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TMPDIR"

if [[ ! -x .venv/bin/python ]]; then
  echo "错误：虚拟环境不存在，请先运行 scripts/setup_linux.sh" >&2
  exit 1
fi

exec .venv/bin/python app.py --host "${HOST:-127.0.0.1}" --port "${PORT:-5050}"
