#!/usr/bin/env python3
"""Install the pinned Task_450 renderer and run a textured smoke test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]


def run(*arguments: str) -> None:
    subprocess.run([sys.executable, *arguments], check=True)


def main() -> int:
    run(
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "-r",
        str(TASK_ROOT / "requirements.txt"),
    )
    # Pyrender 0.1.45 declares PyOpenGL==3.1.0. That old binding fails its
    # texture path on Python 3.13; 3.1.10 is API-compatible and is verified by
    # runtime_smoke.py rather than hidden behind a resolver override.
    run(
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-deps",
        "pyrender==0.1.45",
    )
    run(str(TASK_ROOT / "scripts" / "runtime_smoke.py"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
