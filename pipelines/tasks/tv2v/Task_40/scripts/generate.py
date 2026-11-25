#!/usr/bin/env python3
"""Generate or verify local Task 40 four-file samples."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
