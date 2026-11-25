#!/usr/bin/env python3
"""Deterministic bounded generator for Task 527 Validation samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO))

from core.base import load_annotations  # noqa: E402
from src.pipeline.renderer import render_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--videos", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    frozen = manifest["sample_manifest"][: args.count]
    strategy = manifest.get("strategy", {})
    frame_count = int(strategy.get("window_length", 81))
    stride = int(strategy.get("stride", frame_count))
    annotations = load_annotations(args.annotations)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for ordinal, item in enumerate(frozen, start=1):
        sample_id = f"Task_527_wetland_bird_species_localization_visualization_{ordinal:09d}"
        video_id = item["video_id"]
        render_sample(
            video_path=Path(args.videos) / f"{video_id}.mp4",
            output_root=output,
            sample_id=sample_id,
            source_sample_id=f"{video_id}:{item['start_frame']}:{item['end_frame']}",
            split=item["split"],
            start_frame=item["start_frame"],
            annotations=annotations,
            video_id=video_id,
            reference_source=args.reference,
            commit=args.commit,
            frame_count=frame_count,
            stride=stride,
        )
    print(json.dumps({"samples": len(frozen), "output": str(output), "stride": stride, "frames": frame_count}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
