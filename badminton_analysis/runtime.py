"""Cross-platform runtime helpers for local deployments."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def python_executable(project_root: Path) -> str:
    """Return the current interpreter, preferring a project virtualenv."""
    candidates = (
        project_root / ".venv" / "bin" / "python3",
        project_root / ".venv" / "bin" / "python",
        project_root / ".venv" / "Scripts" / "python.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def find_executable(name: str) -> str | None:
    """Find a media executable from PATH or common per-user locations."""
    path = shutil.which(name)
    if path:
        return path

    executable = f"{name}.exe" if os.name == "nt" else name
    for directory in (Path.home() / ".local" / "bin", Path.home() / "bin"):
        candidate = directory / executable
        if candidate.is_file():
            return str(candidate)
    return None


def require_executable(name: str) -> str:
    path = find_executable(name)
    if not path:
        raise RuntimeError(f"{name} not found; install it and add it to PATH")
    return path


def nvidia_gpu_available() -> bool:
    executable = find_executable("nvidia-smi")
    if not executable:
        return False
    try:
        result = subprocess.run([executable, "-L"], capture_output=True, timeout=5)
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ffmpeg_has_encoder(encoder: str) -> bool:
    executable = find_executable("ffmpeg")
    if not executable:
        return False
    try:
        result = subprocess.run([executable, "-hide_banner", "-encoders"],
                                capture_output=True, text=True, timeout=10)
        return result.returncode == 0 and encoder in result.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def preferred_h264_encoder() -> str:
    return "h264_nvenc" if nvidia_gpu_available() and ffmpeg_has_encoder("h264_nvenc") else "libx264"


def h264_encode_args(quality: int = 23):
    if preferred_h264_encoder() == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(quality), "-b:v", "0"]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", str(quality)]


def ai_compute_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
