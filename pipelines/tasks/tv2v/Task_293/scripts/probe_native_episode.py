#!/usr/bin/env python3
"""Run the Task 293 read-only native facts probe."""

from __future__ import annotations

import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.native_probe import cli  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(cli())
