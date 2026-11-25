#!/usr/bin/env python3
"""Build the immutable local/Raw source inventory for the frozen Gate B scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import config
from src.pipeline.sources import canonical_json, sha256_file


def file_record(path: Path, raw_root: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(raw_root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def load_selection(path: Path | None) -> list[dict[str, object]]:
    if path is None:
        return [dict(item) for item in config.GATE_B_SCENES]
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version", "main_revision", "shard_revision", "scenes", "selection_digest"
    }
    if set(payload) != required or payload["schema_version"] != "task668-qualified-scene-selection/1":
        raise ValueError("qualified scene selection schema differs")
    if (
        payload["main_revision"] != config.SOURCE_MAIN_REVISION
        or payload["shard_revision"] != config.SOURCE_SHARD_REVISION
    ):
        raise ValueError("qualified scene selection revision differs")
    unsigned = {key: value for key, value in payload.items() if key != "selection_digest"}
    if hashlib.sha256(canonical_json(unsigned)).hexdigest() != payload["selection_digest"]:
        raise ValueError("qualified scene selection digest differs")
    expected_keys = {"scene_id", "camera", "archive_path", "archive_size_bytes", "stratum"}
    scenes = payload["scenes"]
    if not isinstance(scenes, list) or not scenes or any(set(scene) != expected_keys for scene in scenes):
        raise ValueError("qualified scene record schema differs")
    if len({str(scene["scene_id"]) for scene in scenes}) != len(scenes):
        raise ValueError("qualified scene IDs are not unique")
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="sealed qualified-scene selection; omission builds the frozen Gate B inventory",
    )
    args = parser.parse_args()
    scenes = []
    for frozen in sorted(load_selection(args.selection_manifest), key=lambda item: item["archive_path"]):
        scene_id = frozen["scene_id"]
        camera = frozen["camera"]
        scene_root = args.raw_root / "scenes" / scene_id
        camera_root = scene_root / camera
        rgb_paths = sorted((camera_root / "rgb").glob("*.jpg"))
        seg_paths = sorted((camera_root / "seg").glob("*.npz"))
        metadata_path = scene_root / f"blender_{camera}.json"
        caption_path = scene_root / "caption.txt"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_ids = list(range(int(metadata["total_frames"])))
        if [int(path.stem) for path in rgb_paths] != expected_ids or [int(path.stem) for path in seg_paths] != expected_ids:
            raise ValueError(f"non-contiguous source frames: {scene_id}")
        scenes.append({
            **frozen,
            "fps": float(metadata["fps"]),
            "width": int(metadata["img_w"]),
            "height": int(metadata["img_h"]),
            "num_frames": int(metadata["total_frames"]),
            "camera_metadata": file_record(metadata_path, args.raw_root),
            "caption": file_record(caption_path, args.raw_root),
            "rgb": [file_record(path, args.raw_root) for path in rgb_paths],
            "seg": [file_record(path, args.raw_root) for path in seg_paths],
        })
    inventory = {
        "schema_version": "task668-physinone-source-inventory/1",
        "dataset": config.SOURCE_DATASET,
        "main_revision": config.SOURCE_MAIN_REVISION,
        "shard_revision": config.SOURCE_SHARD_REVISION,
        "scenes": scenes,
    }
    inventory["inventory_digest"] = hashlib.sha256(canonical_json(inventory)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "scene_count": len(scenes),
        "frame_count": sum(scene["num_frames"] for scene in scenes),
        "inventory_digest": inventory["inventory_digest"],
    }, indent=2))


if __name__ == "__main__":
    main()
