#!/usr/bin/env python3
"""Standard Task 62 Gate B generation entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from src.pipeline.pipeline import build_parser, generate

    args = build_parser().parse_args()
    generate(args)


if __name__ == "__main__":
    main()
