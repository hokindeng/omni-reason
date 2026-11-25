#!/usr/bin/env python3
"""Bounded raw-to-final reproducibility verification entry point."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.verify import main


if __name__ == "__main__":
    raise SystemExit(main())
