#!/usr/bin/env python3
"""Fail-closed audit for a Task 417 canonical sample tree."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core import validate_metadata_set
from src import config
from src.media import probe_video
from src.sample import EXPECTED_FILES
from src.source import sha256_file, validate_sample_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("--expected-commit must be full lowercase 40-hex")
    sample_dirs = sorted(path for path in args.sample_root.iterdir() if path.is_dir())
    metadata_paths = [path / "metadata.json" for path in sample_dirs]
    shared_audit = validate_metadata_set(metadata_paths, expected_commit=args.expected_commit)
    source_ids = set()
    fingerprints = set()
    records = []
    for sample_dir in sample_dirs:
        validate_sample_id(sample_dir.name)
        files = {path.name for path in sample_dir.iterdir() if path.is_file()}
        if files != EXPECTED_FILES:
            raise ValueError(f"sample inventory differs: {sample_dir.name}")
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
            raise ValueError(f"prompt differs: {sample_dir.name}")
        source_id = metadata["source"]["sample_id"]
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if source_id in source_ids or fingerprint in fingerprints:
            raise ValueError(f"duplicate source/fingerprint: {sample_dir.name}")
        source_ids.add(source_id)
        fingerprints.add(fingerprint)
        input_path = sample_dir / "input_video.mp4"
        target_path = sample_dir / "target_video.mp4"
        input_media = probe_video(input_path, count_frames=True)
        target_media = probe_video(target_path, count_frames=True)
        if input_media["codec"] != "h264" or target_media["codec"] != "h264":
            raise ValueError(f"non-H.264 canonical video: {sample_dir.name}")
        if input_media["pix_fmt"] != "yuv420p" or target_media["pix_fmt"] != "yuv420p":
            raise ValueError(f"non-yuv420p canonical video: {sample_dir.name}")
        if input_media["num_frames"] != target_media["num_frames"]:
            raise ValueError(f"input/target frame counts differ: {sample_dir.name}")
        if input_media["fps"] != target_media["fps"]:
            raise ValueError(f"input/target FPS differs: {sample_dir.name}")
        if target_media["width"] != input_media["width"] or target_media["height"] != input_media["height"] + config.HUD_HEIGHT:
            raise ValueError(f"target geometry differs: {sample_dir.name}")
        for role, observed in (("input", input_media), ("target", target_media)):
            recorded = metadata["media"][role]
            for key in ("width", "height", "fps", "num_frames"):
                if recorded[key] != observed[key]:
                    raise ValueError(
                        f"metadata/media {role}.{key} differs: {sample_dir.name}"
                    )
        optional = metadata["optional"]
        frozen_optional = {
            "source_revision": config.SOURCE_REVISION,
            "source_code_revision": config.SOURCE_CODE_REVISION,
            "source_camera": "camera3",
            "label_signal": "gripper_distance",
            "amplitude_distance_min": config.AMPLITUDE_DISTANCE_MIN,
            "amplitude_distance_max": config.AMPLITUDE_DISTANCE_MAX,
        }
        for key, value in frozen_optional.items():
            if optional.get(key) != value:
                raise ValueError(f"metadata optional.{key} differs: {sample_dir.name}")
        amplitude_range = optional.get("amplitude_range")
        if not isinstance(amplitude_range, list) or len(amplitude_range) != 2:
            raise ValueError(f"amplitude range differs: {sample_dir.name}")
        if not 0.0 <= amplitude_range[0] <= amplitude_range[1] <= 1.0:
            raise ValueError(f"amplitude range is outside [0, 1]: {sample_dir.name}")
        if input_media["num_frames"] < config.MIN_SOURCE_FRAMES:
            raise ValueError(f"sample has no frames: {sample_dir.name}")
        if optional["input_video_sha256"] != sha256_file(input_path):
            raise ValueError(f"input digest differs: {sample_dir.name}")
        if optional["target_video_sha256"] != sha256_file(target_path):
            raise ValueError(f"target digest differs: {sample_dir.name}")
        records.append(
            {
                "sample_id": sample_dir.name,
                "source_sample_id": source_id,
                "fingerprint": fingerprint,
                "input_sha256": sha256_file(input_path),
                "target_sha256": sha256_file(target_path),
                "num_frames": input_media["num_frames"],
                "fps": input_media["fps"],
            }
        )
    logical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    report = {
        "schema": "task417.validation-audit.v1",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "metadata_audit": shared_audit,
        "records": records,
        "content_digest": hashlib.sha256(logical).hexdigest(),
        "valid": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
