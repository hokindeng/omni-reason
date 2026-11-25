#!/usr/bin/env python3
"""Canonical Task_475 entry point."""

from __future__ import annotations

import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import main

if __name__ == "__main__":
    main()
