#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.full_generator import extract_full_clips, generate_full_samples  # noqa: E402


def write_create_only(path: Path, value: dict[str, object]) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise FileExistsError(f"manifest exists with different bytes: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("clips", "samples"), required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--clip-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=REPOSITORY, check=True, capture_output=True, text=True).stdout
    if head != args.pipeline_commit or status:
        raise ValueError("formal Full generation requires the checked-out clean exact commit")
    if args.phase == "clips":
        value = extract_full_clips(args.raw_root, args.clip_root, args.census, args.workers)
    else:
        if args.output_root is None:
            parser.error("--output-root is required for samples phase")
        value = generate_full_samples(args.census, args.clip_root, args.output_root, args.pipeline_commit, args.workers)
    value.setdefault("pipeline_commit", args.pipeline_commit)
    write_create_only(args.manifest, value)
    print(json.dumps({key: value[key] for key in value if key not in {"samples", "shards", "output_order"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
