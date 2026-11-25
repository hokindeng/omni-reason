#!/usr/bin/env python3
"""Build public diagnostic media without claiming Validation or Final."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.contracts import sha256_file
from src.pipeline.config import DATASET, PROMPT, SOURCE_REVISION
from src.pipeline.pipeline import publisher_relpaths, render_media
from src.pipeline.source import build_candidates, candidate_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    candidates = build_candidates(args.source_root)
    available = [candidate for candidate in candidates if candidate_record(candidate)["source_available"]]
    # Prefer distinct subsets in the diagnostic page.
    selected = []
    used_subsets: set[str] = set()
    for candidate in available:
        if candidate.start != 0 or candidate.episode.subset in used_subsets:
            continue
        selected.append(candidate)
        used_subsets.add(candidate.episode.subset)
        if len(selected) == args.num_samples:
            break
    if len(selected) != args.num_samples:
        raise ValueError(f"only {len(selected)} distinct-subset demo candidates are available")
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for candidate in selected:
        destination = args.output_root / candidate.sample_id
        if destination.exists():
            raise FileExistsError(destination)
        staging = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=args.output_root))
        try:
            media = render_media(candidate, staging)
            (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8", newline="\n")
            diagnostic = {
                "schema": "task627-public-demo/1",
                "formal_validation": False,
                "dataset": DATASET,
                "source_revision": SOURCE_REVISION,
                "candidate": candidate_record(candidate),
                "language": candidate.episode.language,
                "publisher_paths": publisher_relpaths(candidate),
                "media": {"input": media["input"], "target": media["target"]},
                "source_files": {
                    "eye_in_hand_rgb": sha256_file(candidate.episode.eye_video),
                    "gsmini_left_markers_rgb": sha256_file(candidate.episode.left_video),
                    "gsmini_right_markers_rgb": sha256_file(candidate.episode.right_video),
                },
            }
            (staging / "demo.json").write_text(
                json.dumps(diagnostic, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        results.append({"sample_id": candidate.sample_id, "path": str(destination), "subset": candidate.episode.subset})
    print(json.dumps({"schema": "task627-public-demo-build/1", "samples": results}, indent=2))


if __name__ == "__main__":
    main()
