#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_PARENT=""
NON_INTERACTIVE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-parent) INSTALL_PARENT="$2"; shift 2 ;;
    --non-interactive) NON_INTERACTIVE=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if command -v nvidia-smi >/dev/null 2>&1; then
  MODE="NVIDIA GPU (CUDA 12.8)"
  REQUIRED_GB=12
  RECOMMENDED_GB=20
else
  MODE="CPU"
  REQUIRED_GB=4
  RECOMMENDED_GB=10
fi

echo "Good Badminton - One-click installer"
echo "Compute mode: $MODE"
echo "Estimated installation space: ${REQUIRED_GB}GB"
echo "Recommended free space: ${RECOMMENDED_GB}GB"
echo "Videos and analysis outputs require additional space."
echo

if [[ -z "$INSTALL_PARENT" ]]; then
  read -r -p "Install parent directory [${HOME}]: " INSTALL_PARENT
  INSTALL_PARENT="${INSTALL_PARENT:-$HOME}"
fi
mkdir -p "$INSTALL_PARENT"
INSTALL_PARENT="$(cd "$INSTALL_PARENT" && pwd)"
TARGET="$INSTALL_PARENT/Good-Badminton"
FREE_GB=$(df -Pk "$INSTALL_PARENT" | awk 'NR==2 {print int($4/1024/1024)}')

echo "Installation directory: $TARGET"
echo "Available space: ${FREE_GB}GB"
if (( FREE_GB < REQUIRED_GB )); then
  echo "Error: insufficient space (${REQUIRED_GB}GB required)." >&2
  exit 1
fi
if (( FREE_GB < RECOMMENDED_GB )); then
  echo "Warning: less than the recommended ${RECOMMENDED_GB}GB is available."
fi
if (( NON_INTERACTIVE == 0 )); then
  read -r -p "Continue? [y/N]: " answer
  [[ "$answer" =~ ^[Yy]$ ]] || { echo "Installation cancelled."; exit 2; }
fi

if [[ "$TARGET" == "$SOURCE_DIR" ]]; then
  echo "Installing in the current directory."
elif [[ "$TARGET" == "$SOURCE_DIR"/* ]]; then
  echo "Error: install directory cannot be inside the source directory." >&2
  exit 1
else
  echo "Copying application files..."
  mkdir -p "$TARGET"
  tar -C "$SOURCE_DIR" \
    --exclude=.git --exclude=.venv --exclude=.cache --exclude=.runtime \
    --exclude=outputs --exclude=videos --exclude=weights --exclude='__pycache__' \
    --exclude='*.mp4' --exclude='*.mov' --exclude='*.avi' --exclude='*.mkv' \
    --exclude='*.webm' --exclude='*.pt' --exclude='*.pth' --exclude='*.onnx' \
    -cf - . | tar -C "$TARGET" -xf -
fi

mkdir -p "$TARGET"/{videos,outputs,templates,weights}
chmod +x "$TARGET"/install.sh "$TARGET"/start.sh "$TARGET"/scripts/*.sh
cd "$TARGET"
bash scripts/setup_linux.sh

python - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path
Path("installation.json").write_text(json.dumps({
    "installed_at": datetime.now(timezone.utc).isoformat(),
    "directory": str(Path.cwd()),
}, indent=2), encoding="utf-8")
PY

echo
echo "Installation completed: $TARGET"
echo "Start with: $TARGET/start.sh"
