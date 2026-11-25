"""Download and verify the models used by the default WebUI profile."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/yo-WASSUP/Good-Badminton/releases/download/v0.1.0"
MODELS = {
    "yolo11s-ball.pt": "c21113960fadce7f96b9f70f86802142482775405f60a9761328491868edf31b",
    "yolo11n-pose.pt": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> int:
    output = ROOT / "weights"
    output.mkdir(exist_ok=True)
    for filename, expected in MODELS.items():
        target = output / filename
        if target.is_file() and digest(target) == expected:
            print(f"Model ready: {filename}")
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(f"{RELEASE}/{filename}", temporary)
        if digest(temporary) != expected:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch: {filename}")
        temporary.replace(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
