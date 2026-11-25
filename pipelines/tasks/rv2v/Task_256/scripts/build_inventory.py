#!/usr/bin/env python3
"""Build a deterministic Task 256 inventory from extracted official assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import build_inventory, scan_scene  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--av2-root", type=Path, required=True)
    parser.add_argument("--scene", action="append", help="split:segment_id; repeatable")
    parser.add_argument("--stage-report", type=Path)
    parser.add_argument("--complete-population", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.scene:
        scene_keys = []
        for value in args.scene:
            split, separator, segment_id = value.partition(":")
            if not separator or split not in {"train", "val"}:
                raise ValueError(f"invalid --scene: {value}")
            scene_keys.append((split, segment_id))
    else:
        scene_keys = [
            (split, directory.name)
            for split in ("train", "val")
            for directory in sorted((args.annotation_root / split).iterdir())
            if directory.is_dir()
        ]
    raw_by_scene: dict[tuple[str, str], dict[str, object]] = {}
    if args.stage_report:
        report = json.loads(args.stage_report.read_text(encoding="utf-8"))
        for row in report["scenes"]:
            key = (str(row["split"]), str(row["segment_id"]))
            raw_by_scene[key] = {
                "annotation_archive": row["annotation_archive"],
                "pose": row["pose"],
                "calibration": row["scene_manifest"],
                "camera_manifest": row["camera_manifest"],
            }
    rows = []
    for split, segment_id in scene_keys:
        row = scan_scene(
            args.annotation_root,
            args.av2_root,
            split=split,
            segment_id=segment_id,
        )
        if (split, segment_id) in raw_by_scene:
            row["raw_identity"] = raw_by_scene[(split, segment_id)]
        rows.append(row)
    inventory = build_inventory(rows, complete_population=args.complete_population)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "scene_count": inventory["scene_count"],
                "candidate_count": inventory["candidate_count"],
                "inventory_digest": inventory["inventory_digest"],
            }
        )
    )


if __name__ == "__main__":
    main()
