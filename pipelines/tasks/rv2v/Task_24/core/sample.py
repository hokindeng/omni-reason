"""Construct Task 24 five-part RV2V samples without rewriting source media."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import (
    compute_sample_fingerprint,
    validate_metadata,
)
from src.config import (
    FPS,
    HEIGHT,
    INPUT_VIEW,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_PATH,
    SOURCE_INVENTORY_SHA256,
    TARGET_VIEW,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from src.source import sha256_file


FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE_BIN", "ffprobe")


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }


def make_reference(target_source: Path, destination: Path) -> None:
    subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-i",
            str(target_source),
            "-vf",
            "select=eq(n\\,0)",
            "-frames:v",
            "1",
            "-map_metadata",
            "-1",
            "-c:v",
            "png",
            "-compression_level",
            "3",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def decoded_first_frame_sha256(path: Path) -> str:
    result = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return hashlib.sha256(result.stdout).hexdigest()


def _canonical_media(role: str, observed: dict[str, Any], frames: int) -> dict[str, Any]:
    expected = {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "num_frames": frames,
    }
    if observed != expected:
        raise ValueError(f"source {role} media contract drift: {observed} != {expected}")
    return {"file": f"{role}_video.mp4", **observed}


def build_sample(
    *,
    sample_root: Path,
    selected: dict[str, Any],
    source_identity: dict[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    if sample_root.name != selected["sample_id"]:
        raise ValueError("sample directory differs from the sealed sample ID")
    input_path = sample_root / "input_video.mp4"
    target_path = sample_root / "target_video.mp4"
    for role, path in (("input", input_path), ("target", target_path)):
        if sha256_file(path) != selected[role]["sha256"]:
            raise RuntimeError(f"{role} media is not byte-identical to frozen Raw")

    frames = selected["episode_length"]
    input_media = _canonical_media("input", probe_video(input_path), frames)
    target_media = _canonical_media("target", probe_video(target_path), frames)
    reference_root = sample_root / "reference"
    reference_root.mkdir(parents=False, exist_ok=False)
    reference_path = sample_root / REFERENCE_PATH
    make_reference(target_path, reference_path)
    if decoded_first_frame_sha256(target_path) != decoded_first_frame_sha256(reference_path):
        raise RuntimeError("Reference pixels differ from decoded target frame 0")
    (sample_root / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")

    reference_asset = {
        "path": REFERENCE_PATH,
        "mime_type": "image/png",
        "bytes": reference_path.stat().st_size,
        "sha256": sha256_file(reference_path),
        "properties": {"width": WIDTH, "height": HEIGHT},
    }
    raw_objects = {
        role: {
            "uri": source_identity["objects"][role]["uri"],
            "version_id": source_identity["objects"][role]["version_id"],
            "etag": source_identity["objects"][role]["etag"],
            "checksum_sha256": source_identity["objects"][role]["checksum_sha256"],
            "bytes": source_identity["objects"][role]["bytes"],
            "sha256": source_identity["objects"][role]["sha256"],
        }
        for role in ("input", "target")
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": selected["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": f"{selected['repo_id']}@{selected['revision']}",
            "split": "train",
            "sample_id": f"episode_{selected['episode_index']:06d}",
            "uri": source_identity["sample_uri"],
        },
        "media": {"input": input_media, "target": target_media},
        "reference": {"directory": "reference", "assets": [reference_asset]},
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "task_semantics": "reference_conditioned_synchronized_exo_to_head_ego_translation",
            "reference_semantics": {
                REFERENCE_PATH: {
                    "role": "known_target_prefix_frame",
                    "source": "target_video.mp4",
                    "target_frame_index": 0,
                }
            },
            "conditioning": {
                "known_target_prefix_frames": 1,
                "reference_assets": [REFERENCE_PATH],
            },
            "evaluation": {
                "target_video_scored_frame_start": 1,
                "target_video_scored_frame_end_exclusive": frames,
                "scored_target_frame_count": frames - 1,
            },
            "temporal_mapping": {
                "input_source_frame_start": 0,
                "target_source_frame_start": 0,
                "media_frame_count": frames,
                "alignment": "input_and_target_share_source_episode_frame_indices",
            },
            "views": {"input": INPUT_VIEW, "target": TARGET_VIEW},
            "source_episode": {
                "canonical_index": selected["canonical_index"],
                "repo_id": selected["repo_id"],
                "revision": selected["revision"],
                "episode_index": selected["episode_index"],
                "episode_length": frames,
            },
            "source_raw_objects": raw_objects,
            "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
            "selection": {
                "strata": selected["strata"],
                "reason": selected["selection_reason"],
            },
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=selected["sample_id"],
        expected_commit=pipeline_commit,
    )
    (sample_root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata
