#!/usr/bin/env python3
"""Standard deterministic Task_531 entry point."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import main

if __name__ == '__main__':
    main()
