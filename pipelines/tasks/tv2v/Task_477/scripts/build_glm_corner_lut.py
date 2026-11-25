#!/usr/bin/env python3
"""Convert the pinned glmtools GOES-16 corner LUT into a pickle-free NPZ asset."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np

EXPECTED_SOURCE_SHA256 = (
    "fed68bed3434bd16159818aea6b8db5f2348ef7d751f576820bc1d94b393d8b8"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-pickle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.source_pickle) != EXPECTED_SOURCE_SHA256:
        raise SystemExit("glmtools source LUT SHA-256 mismatch")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    with args.source_pickle.open("rb") as handle:
        data = pickle.load(handle)
    x_lut, y_lut, corner_lut = data
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        x=np.asarray(x_lut, dtype=np.float64),
        y=np.asarray(y_lut, dtype=np.float64),
        corners=np.asarray(corner_lut, dtype=np.float64),
    )
    print(f"created {args.output} sha256={sha256(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
