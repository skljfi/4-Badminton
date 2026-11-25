"""Verify the local runtime, model files and CUDA availability."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    result = {
        "python": sys.executable,
        "ffmpeg": shutil.which("ffmpeg"),
        "models": {
            "ball": (ROOT / "weights" / "yolo11s-ball.pt").is_file(),
            "pose": (ROOT / "weights" / "yolo11n-pose.pt").is_file(),
        },
        "torch": None,
        "cuda": False,
        "gpu": None,
    }
    try:
        import torch

        result["torch"] = torch.__version__
        result["cuda"] = bool(torch.cuda.is_available())
        if result["cuda"]:
            result["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        result["torch_error"] = str(exc)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    ready = bool(result["ffmpeg"] and all(result["models"].values()) and result["torch"])
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
