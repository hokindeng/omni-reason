#!/usr/bin/env python3
"""Canonical Task 502 TartanAir generation entry point."""

import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import main

if __name__ == "__main__":
    main()
