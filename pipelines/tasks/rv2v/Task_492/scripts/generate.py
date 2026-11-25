#!/usr/bin/env python3
"""Run with PYTHONDONTWRITEBYTECODE=1 to preserve the clean producing checkout."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / 'src')]
from pipeline.pipeline import main
if __name__ == '__main__':
    raise SystemExit(main())
