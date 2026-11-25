#!/usr/bin/env python3
"""Build the exact Task 455 HDF5 schema and deterministic candidate census."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.source import build_source_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_source_report(args.source_h5.resolve())
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            encoded = payload.encode("utf-8")
            written = 0
            while written < len(encoded):
                count = os.write(descriptor, encoded[written:])
                if count <= 0:
                    raise OSError("short write while creating source report")
                written += count
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
