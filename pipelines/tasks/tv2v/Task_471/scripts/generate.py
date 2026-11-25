#!/usr/bin/env python3
"""Standard entry point for Task 471 MovingCables generation."""

from __future__ import annotations

import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
