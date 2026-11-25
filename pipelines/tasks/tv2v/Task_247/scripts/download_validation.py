#!/usr/bin/env python3
"""Download the immutable sixteen-file Task 247 Gate B source set."""

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.config import SAMPLE_KEYS, source_url


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for key in SAMPLE_KEYS:
        for role, suffix in (("input", "current_map.csv.gz"), ("target", "voltage_map_regular.csv.gz")):
            destination = args.output / f"BeGAN_{key}_{suffix}"
            if destination.exists():
                continue
            with urllib.request.urlopen(source_url(key, role), timeout=60) as response:
                destination.write_bytes(response.read())
            print(destination)


if __name__ == "__main__":
    main()
