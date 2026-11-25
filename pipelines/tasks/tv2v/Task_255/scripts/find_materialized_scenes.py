#!/usr/bin/env python3
"""List scenes whose complete selected CAM_FRONT frame set exists locally."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import (
    camera_chain,
    interpolate_vehicle_states,
    load_nuscenes,
    sample_chain,
    scene_inventory,
    select_frames_10fps,
)
from src.pipeline.config import STOPPED_THRESHOLD_MPS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--available-files",
        type=str,
        help="newline-delimited relative paths, or '-' for stdin; defaults to dataroot checks",
    )
    parser.add_argument(
        "--rank-moving",
        action="store_true",
        help="count supported moving vehicle-frames and rank complete scenes descending",
    )
    parser.add_argument(
        "--emit-files-for-ordinal",
        type=int,
        help="print selected relative CAM_FRONT paths for one scene and exit",
    )
    args = parser.parse_args()
    available = None
    if args.available_files:
        lines = (
            sys.stdin.read().splitlines()
            if args.available_files == "-"
            else Path(args.available_files).read_text(encoding="utf-8").splitlines()
        )
        available = {line.strip().removeprefix("./") for line in lines if line.strip()}
    nusc = load_nuscenes(args.dataroot)
    scenes = scene_inventory(nusc)
    if args.emit_files_for_ordinal is not None:
        matches = [
            scene for scene in scenes if scene.ordinal == args.emit_files_for_ordinal
        ]
        if len(matches) != 1:
            raise ValueError("scene ordinal is outside the trainval inventory")
        scene = matches[0]
        selected = select_frames_10fps(
            sample_chain(nusc, scene), camera_chain(nusc, scene)
        )
        for frame in selected:
            print(frame.filename)
        return
    complete = []
    for scene in scenes:
        samples = sample_chain(nusc, scene)
        selected = select_frames_10fps(samples, camera_chain(nusc, scene))
        missing = [
            frame.filename
            for frame in selected
            if (
                frame.filename not in available
                if available is not None
                else not (args.dataroot / frame.filename).is_file()
            )
        ]
        if not missing:
            scene_record = nusc.get("scene", scene.token)
            log_record = nusc.get("log", scene.log_token)
            record = {
                "ordinal": scene.ordinal,
                "scene_name": scene.name,
                "scene_token": scene.token,
                "split": scene.split,
                "location": log_record["location"],
                "description": scene_record["description"],
                "selected_frames": len(selected),
            }
            if args.rank_moving:
                moving = supported = 0
                for frame in selected:
                    states = interpolate_vehicle_states(
                        nusc, samples, frame.source_timestamp_us
                    )
                    supported += len(states)
                    moving += sum(
                        state.speed_mps >= STOPPED_THRESHOLD_MPS for state in states
                    )
                record["moving_vehicle_frames"] = moving
                record["supported_vehicle_frames"] = supported
            complete.append(record)
    if args.rank_moving:
        complete.sort(
            key=lambda item: (-item["moving_vehicle_frames"], item["ordinal"])
        )
    print(
        json.dumps(
            {
                "materialized_scene_count": len(complete),
                "reported": complete[: args.limit],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
