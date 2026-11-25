"""Construct Task 88 RV2V sidecars while preserving source media bytes."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import compute_sample_fingerprint, validate_metadata
from src.config import (
    FPS, FRAME_COUNT, HEIGHT, PIPELINE_NAME, PIPELINE_VERSION, PROMPT,
    REFERENCE_PATH, SOURCE_TASK_NAME, TASK_ID, TASK_NAME,
    TV2V_FINAL_INVENTORY_SHA256, TV2V_PRODUCING_COMMIT, TV2V_REPOSITORY, WIDTH,
)
from src.source import destination_sample_id


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }


def make_reference(target: Path, destination: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(target),
         "-vf", "select=eq(n\\,0)", "-frames:v", "1", "-c:v", "png",
         "-compression_level", "3", str(destination)],
        check=True, capture_output=True, text=True,
    )
    target_rgb = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(target), "-vf", "select=eq(n\\,0)",
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True,
    ).stdout
    reference_rgb = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(destination), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True,
    ).stdout
    if target_rgb != reference_rgb:
        raise ValueError("Reference does not decode pixel-exactly to Target frame 0")


def _canonical_media(value: dict[str, Any], role: str) -> dict[str, Any]:
    observed = {
        "file": value["file"], "width": int(value["width"]),
        "height": int(value["height"]), "fps": float(value["fps"]),
        "num_frames": int(value["num_frames"]),
    }
    expected = {
        "file": f"{role}_video.mp4", "width": WIDTH, "height": HEIGHT,
        "fps": float(FPS), "num_frames": FRAME_COUNT,
    }
    if observed != expected:
        raise ValueError(f"TV2V Final {role} media contract drift: {observed}")
    return observed


def validate_source_metadata(metadata: dict[str, Any]) -> None:
    if metadata.get("schema_version") != "1.2":
        raise ValueError("TV2V Final metadata schema must equal 1.2")
    if metadata.get("task") != {
        "id": TASK_ID, "name": SOURCE_TASK_NAME, "modality": "v2v"
    }:
        raise ValueError("TV2V Final task identity drift")
    pipeline = metadata.get("pipeline", {})
    if pipeline != {
        "name": SOURCE_TASK_NAME, "version": "0.9.0", "commit": TV2V_PRODUCING_COMMIT
    }:
        raise ValueError("TV2V Final pipeline identity drift")
    _canonical_media(metadata["media"]["input"], "input")
    _canonical_media(metadata["media"]["target"], "target")
    pairs = metadata.get("optional", {}).get("alignment", {}).get("frame_pairs")
    if not isinstance(pairs, list) or len(pairs) != FRAME_COUNT:
        raise ValueError("TV2V alignment must contain 60 frame pairs")
    if any(pair.get("frame_index") != index for index, pair in enumerate(pairs)):
        raise ValueError("TV2V alignment frame indices drift")


def build_sample(
    *, sample_root: Path, source_directory: Path, source_metadata: dict[str, Any],
    source_final_identity: dict[str, Any], pipeline_commit: str,
) -> dict[str, Any]:
    validate_source_metadata(source_metadata)
    source_sample_id = source_metadata["sample_id"]
    sample_id = destination_sample_id(source_sample_id)
    if sample_root.name != sample_id:
        raise ValueError("output sample directory identity differs")

    for filename in ("input_video.mp4", "target_video.mp4"):
        source = source_directory / filename
        destination = sample_root / filename
        destination.write_bytes(source.read_bytes())
        if sha256_file(destination) != source_final_identity["objects"][filename]["sha256"]:
            raise RuntimeError(f"source media copy differs: {filename}")
    reference_root = sample_root / "reference"
    reference_root.mkdir()
    reference = sample_root / REFERENCE_PATH
    make_reference(sample_root / "target_video.mp4", reference)
    (sample_root / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")

    input_media = _canonical_media(source_metadata["media"]["input"], "input")
    target_media = _canonical_media(source_metadata["media"]["target"], "target")
    if probe_video(sample_root / "input_video.mp4") != {k: input_media[k] for k in ("width", "height", "fps", "num_frames")}:
        raise ValueError("Input probe differs from source metadata")
    if probe_video(sample_root / "target_video.mp4") != {k: target_media[k] for k in ("width", "height", "fps", "num_frames")}:
        raise ValueError("Target probe differs from source metadata")

    source_optional = source_metadata["optional"]
    alignment = source_optional["alignment"]
    alignment_sha256 = hashlib.sha256(
        json.dumps(alignment, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": source_metadata["source"]["dataset"],
            "split": source_metadata["source"]["split"],
            "sample_id": source_metadata["source"]["sample_id"],
            "uri": source_final_identity["sample_uri"],
        },
        "media": {"input": input_media, "target": target_media},
        "reference": {"directory": "reference", "assets": [{
            "path": REFERENCE_PATH, "mime_type": "image/png",
            "bytes": reference.stat().st_size, "sha256": sha256_file(reference),
            "properties": {"width": WIDTH, "height": HEIGHT},
        }]},
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": pipeline_commit},
        "optional": {
            "task_semantics": "radar_and_initial_sky_conditioned_ground_sky_evolution",
            "reference_semantics": {REFERENCE_PATH: {
                "role": "known_target_prefix_frame", "source": "target_video.mp4",
                "target_frame_index": 0, "source_timestamp_utc": alignment["frame_pairs"][0]["timestamp_utc"],
            }},
            "conditioning": {"known_target_prefix_frames": 1, "reference_assets": [REFERENCE_PATH]},
            "evaluation": {"target_video_scored_frame_start": 1, "target_video_scored_frame_end_exclusive": FRAME_COUNT, "scored_target_frame_count": FRAME_COUNT - 1},
            "temporal_mapping": {"media_frame_count": FRAME_COUNT, "source_step_seconds": 30, "alignment": "input_and_target_share_source_timestamps"},
            "source_window": {"local_day": source_optional["local_day"], "anchor_local": source_optional["anchor_local"], "first_timestamp_utc": alignment["frame_pairs"][0]["timestamp_utc"], "last_timestamp_utc": alignment["frame_pairs"][-1]["timestamp_utc"], "frame_pair_count": FRAME_COUNT, "alignment_sha256": alignment_sha256},
            "source_tv2v": {"repository": TV2V_REPOSITORY, "producing_commit": TV2V_PRODUCING_COMMIT, "metadata_schema": source_metadata["schema_version"], "pipeline": source_metadata["pipeline"], "sample_id": source_sample_id, "sample_fingerprint": source_metadata["identity"]["sample_fingerprint"]},
            "source_final_objects": source_final_identity["objects"],
            "source_final_inventory_sha256": TV2V_FINAL_INVENTORY_SHA256,
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=pipeline_commit)
    (sample_root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
