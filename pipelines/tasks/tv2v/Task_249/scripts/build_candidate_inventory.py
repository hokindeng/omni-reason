#!/usr/bin/env python3
"""Build the complete deterministic Task 249 candidate/exclusion inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-clips", action="store_true")
    args = parser.parse_args()
    candidates, audit = load_candidates(
        args.ego4d_root, require_clips=args.require_clips
    )
    payload = {
        **audit,
        "candidates": [
            {
                "sample_id": item.sample_id,
                "split": item.split,
                "annotation_uid": item.annotation_uid,
                "video_uid": item.video_uid,
                "clip_uid": item.clip_uid,
                "annotation_frame": item.annotation_frame,
                "clip_frame": item.clip_frame,
                "observation_start_clip_frame": item.observation_start_clip_frame,
                "official_bbox_xyxy": list(item.obj.box_xyxy),
                "noun_category_id": item.obj.noun_category_id,
                "noun_name": item.obj.noun_name,
                "verb_category_id": item.obj.verb_category_id,
                "verb_name": item.obj.verb_name,
                "time_to_contact_seconds": item.obj.time_to_contact,
            }
            for item in candidates
        ],
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload["inventory_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if args.output.exists():
        raise FileExistsError(
            f"refusing to overwrite candidate inventory: {args.output}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: payload[key] for key in audit if key != "source_annotation_files"}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
