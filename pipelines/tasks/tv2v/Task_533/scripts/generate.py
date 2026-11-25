#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import generate_window  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--basin", choices=("WP", "AU"), default="WP")
    parser.add_argument("--split", default="gate-b")
    parser.add_argument("--storm-id", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--sample-number", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(generate_window(**vars(args)))


if __name__ == "__main__":
    main()
