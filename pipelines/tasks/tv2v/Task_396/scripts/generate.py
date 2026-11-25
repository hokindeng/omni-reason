#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import generate


def candidates_from_census(path: Path, raw_root: Path) -> list[dict]:
    census = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for split in ("train", "val", "test") for row in census["windows"][split] if row["role"] == "primary"]
    result = []
    for index, row in enumerate(rows):
        result.append({"sample_id": f"Task_396_multiview_rgb_to_lidar_range_video_{index:09d}", "identity": row["identity"], "split": row["split"], "start_frame": row["start_frame"], "source_root": str(raw_root / Path(row["identity"]))})
    if len(result) != 10_000:
        raise ValueError("frozen primary census must contain exactly 10,000 candidates")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--census", type=Path, default=ROOT / "config" / "frozen-census.json")
    parser.add_argument("--raw-root", type=Path, default=os.environ.get("TASK396_RAW_ROOT"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    if args.manifest:
        candidates = json.loads(args.manifest.read_text(encoding="utf-8"))["candidates"]
    else:
        if args.raw_root is None:
            raise ValueError("--raw-root or TASK396_RAW_ROOT is required without --manifest")
        candidates = candidates_from_census(args.census, args.raw_root)
    if args.num_samples is not None:
        if args.num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        candidates = candidates[: args.num_samples]
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for candidate in candidates:
        print(generate(candidate, args.output_root, commit))


if __name__ == "__main__":
    main()
