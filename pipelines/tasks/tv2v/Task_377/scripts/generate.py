#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import generate_candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "task377-candidate-manifest/1":
        raise ValueError("candidate manifest schema drift")
    rows = manifest["candidates"]
    if args.num_samples is not None:
        if args.num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        rows = rows[: args.num_samples]
    commit = resolve_clean_commit(ROOT) if args.formal else subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row = dict(row)
        if "input_video_relative" in row:
            if args.raw_root is None:
                raise ValueError("--raw-root is required for frozen relative Raw paths")
            row["input_video"] = str(args.raw_root / row.pop("input_video_relative"))
            row["data_parquet"] = str(args.raw_root / row.pop("data_parquet_relative"))
        result = generate_candidate(row, args.output_root, commit)
        print(result if result is not None else f"SKIP visibility {row['source_sample_id']}")


if __name__ == "__main__":
    main()
