#!/usr/bin/env python3
"""Standard Task_31 Workflow 3.5 generation entry point."""
from __future__ import annotations

import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
