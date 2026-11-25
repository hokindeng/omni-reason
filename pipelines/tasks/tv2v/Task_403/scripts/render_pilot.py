#!/usr/bin/env python3
"""Render a non-formal real-source QA Pilot without canonical sample metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLISHER_INVENTORY = PIPELINE_ROOT / "verification" / "publisher_inventory.json.gz"
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_SCENES,
    SOURCE_DATASET_REVISION,
    render_contract_sha256,
)
from src.pipeline.inventory import load_publisher_inventory  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    load_camera_sequence,
    render_window,
    select_dynamic_window,
)
from src.pipeline.sample_io import probe_video  # noqa: E402
from src.pipeline.source import open_scene_workspace, sha256_file  # noqa: E402


def census_index(value: str) -> int:
    result = int(value)
    if result < 0 or result >= EXPECTED_SCENES:
        raise argparse.ArgumentTypeError("must be within the 818-scene census")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publisher-inventory",
        type=Path,
        default=DEFAULT_PUBLISHER_INVENTORY,
    )
    parser.add_argument("--local-source-root", type=Path, required=True)
    parser.add_argument("--candidate-index", type=census_index, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def video_facts(value) -> dict[str, object]:
    return {
        "width": value.width,
        "height": value.height,
        "fps": value.fps,
        "num_frames": value.num_frames,
        "duration_seconds": value.duration_seconds,
        "codec": value.codec,
        "pixel_format": value.pixel_format,
        "faststart": value.faststart,
        "bytes": value.bytes,
        "sha256": value.sha256,
    }


def code_files() -> dict[str, str]:
    relative_paths = (
        "requirements.lock.txt",
        "scripts/render_pilot.py",
        "src/pipeline/config.py",
        "src/pipeline/inventory.py",
        "src/pipeline/render.py",
        "src/pipeline/sample_io.py",
        "src/pipeline/source.py",
    )
    return {
        relative: sha256_file(PIPELINE_ROOT / relative)
        for relative in relative_paths
    }


def main() -> None:
    args = parse_args()
    source_root = args.local_source_root.resolve()
    if not source_root.is_dir():
        raise ValueError("--local-source-root must contain official publisher archives")
    args.output_root.mkdir(parents=True, exist_ok=False)
    publisher = load_publisher_inventory(args.publisher_inventory)
    scene = publisher.scenes[args.candidate_index]
    input_video = args.output_root / "input_pilot.mp4"
    target_video = args.output_root / "target_pilot.mp4"
    report_path = args.output_root / "pilot_report.json"
    with open_scene_workspace(
        publisher_scene=scene,
        staged_scene=None,
        local_source_root=source_root,
        s3_client=None,
    ) as workspace:
        cameras = load_camera_sequence(workspace.cameras)
        selection = select_dynamic_window(cameras)
        materialized = workspace.materialize_window(selection.frame_ids)
        stats = render_window(
            materialized,
            cameras,
            partition=scene.partition,
            scene_id=scene.scene_id,
            input_video=input_video,
            target_video=target_video,
            selection=selection,
        )
    report = {
        "schema_version": "task403-non-formal-render-pilot/1",
        "formal_sample": False,
        "raw_input": False,
        "candidate_index": args.candidate_index,
        "partition": scene.partition,
        "scene_id": scene.scene_id,
        "dataset_revision": SOURCE_DATASET_REVISION,
        "publisher_inventory_sha256": publisher.digest,
        "publisher_archives": [
            {
                "name": archive.name,
                "bytes": archive.bytes,
                "sha256": archive.sha256,
            }
            for archive in scene.archives
        ],
        "code_files_sha256": code_files(),
        "render_contract_sha256": render_contract_sha256(),
        "render_stats": stats.metadata_summary(),
        "input_video": video_facts(probe_video(input_video)),
        "target_video": video_facts(probe_video(target_video)),
    }
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
