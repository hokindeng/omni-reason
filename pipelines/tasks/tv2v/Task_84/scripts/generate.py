#!/usr/bin/env python3
"""Stable command-line entry point for the Task 84 pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.generate import main


if __name__ == "__main__":
    main()
