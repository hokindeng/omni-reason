#!/usr/bin/env python3
"""Verify the pinned Pillow package and required FFmpeg tools."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import PIL


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.media import require_executable  # noqa: E402


def _version(command: list[str]) -> str:
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.splitlines()[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    if PIL.__version__ != config.PILLOW_VERSION:
        raise ValueError(
            f"Pillow identity mismatch: observed {PIL.__version__}, "
            f"expected {config.PILLOW_VERSION}"
        )
    ffmpeg = require_executable(args.ffmpeg)
    ffprobe = require_executable(args.ffprobe)
    result = {
        "schema": "task617-runtime-check/2",
        "python": sys.version.split()[0],
        "pillow": PIL.__version__,
        "ffmpeg": {"path": ffmpeg, "version": _version([ffmpeg, "-version"])},
        "ffprobe": {"path": ffprobe, "version": _version([ffprobe, "-version"])},
        "status": "PASS",
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
