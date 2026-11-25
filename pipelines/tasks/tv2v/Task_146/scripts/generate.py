#!/usr/bin/env python3
"""Standard Task_146 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task146Pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--source-ids", nargs="+")
    parser.add_argument("--manifest", type=Path, default=ROOT / ".cache" / "selected_1000_manifest.json")
    parser.add_argument("--annotations", type=Path, default=ROOT / ".cache" / "action_annotations.zip")
    parser.add_argument("--videos", type=Path, default=ROOT / ".cache" / "train_videos.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    required = (args.manifest, args.annotations, args.videos)
    if any(not path.exists() for path in required):
        if not args.download_raw:
            parser.error("Raw assets are missing; pass --download-raw")
        Task146Pipeline.download_raw(*required)
    commit = resolve_clean_commit(ROOT.parents[2])
    result = Task146Pipeline(*required, args.output, commit=commit).run(
        args.num_samples, args.source_ids
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
