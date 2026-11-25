"""Task 261 source binding, sidecar construction, and media checks."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from core.base import compute_sample_fingerprint, validate_sample_directory

TASK_ID = "Task_261"
TASK_NAME = "masked_visual_action_conditioned_video_generation"
TASK264_NAME = "robot_masked_action_visualization"
SOURCE_FINAL_BUCKET = "__OMNI_TV2V_BUCKET__"
SOURCE_FINAL_PREFIX = "final/taxonomy/Task_264_robot_masked_action_visualization"
GRAY_BUCKET = "__OMNI_RV2V_BUCKET__"
GRAY_PREFIX = (
    "evidence/Task_264_robot_masked_action_visualization/"
    "full-be44881e/quality"
)
TASK264_PRODUCING_COMMIT = "8ddda4980c7c1d4bf5edc8e33f204c4ee88b8f47"
TASK264_GENERATION_RUN = (
    "42b3ba741a405f7375dea436383e8d4be245a820025329cbdd04421cd271c7ff"
)
TASK264_RUN_MANIFEST_SHA256 = (
    "0601c01d9d40cbe92b4f13c5a998430c8539965a90d28e238543e3f5bbc137a6"
)
SHORT_ID = re.compile(r"^[0-9]{9}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def task264_sample_id(source_id: str) -> str:
    if not SHORT_ID.fullmatch(source_id):
        raise ValueError("source_id must contain exactly nine digits")
    return f"Task_264_{TASK264_NAME}_{source_id}"


def task261_sample_id(source_id: str) -> str:
    if not SHORT_ID.fullmatch(source_id):
        raise ValueError("source_id must contain exactly nine digits")
    return f"{TASK_ID}_{TASK_NAME}_{source_id}"


def normalize_action(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("DROID current_task must be a string")
    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError("DROID current_task must not be empty")
    return normalized


def build_prompt(action: str) -> str:
    return (
        "Using the RGB first-frame Reference as the scene appearance and the "
        "gray-background masked Input as robot-motion guidance, reconstruct the "
        "complete RGB video while performing this action: "
        f"{normalize_action(action)}. Preserve the camera view, timing, "
        "background, non-robot objects, and visible interactions. Keep the "
        "robot motion aligned with the Input; do not add unrelated motion or "
        "scene changes."
    )


def load_selection(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "rv2v-gate-b-selection/1":
        raise ValueError("selection schema is not supported")
    if document.get("task_id") != TASK_ID or document.get("task_name") != TASK_NAME:
        raise ValueError("selection belongs to another task")
    samples = document.get("samples")
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValueError("formal Gate B selection must contain exactly eight samples")
    ids = [sample.get("source_id") for sample in samples]
    if len(set(ids)) != len(ids) or any(not isinstance(x, str) or not SHORT_ID.fullmatch(x) for x in ids):
        raise ValueError("selection source IDs must be unique nine-digit strings")
    ordinals = [sample.get("source_ordinal") for sample in samples]
    if ordinals != sorted(ordinals) or any(not isinstance(x, int) or x < 0 for x in ordinals):
        raise ValueError("selection source ordinals must be ordered non-negative integers")
    return samples


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,codec_name,pix_fmt",
        "-of", "json", str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frames in {None, "N/A"}:
        raise ValueError(f"could not count video frames: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(frames),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
    }


def decode_reference(target: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(target),
            "-vf", "select=eq(n\\,0)", "-frames:v", "1", "-compression_level", "6",
            str(output),
        ],
        check=True,
    )
    with Image.open(output) as image:
        image.verify()


def verify_full_decode(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-map", "0:v:0", "-f", "null", "-",
        ],
        check=True,
        capture_output=True,
    )


def object_identity(client: Any, bucket: str, key: str) -> dict[str, Any]:
    head = client.head_object(Bucket=bucket, Key=key)
    return {
        "bucket": bucket,
        "key": key,
        "version_id": head["VersionId"],
        "etag": head["ETag"].strip('"'),
        "bytes": head["ContentLength"],
    }


def download_versioned(client: Any, identity: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    response = client.get_object(
        Bucket=identity["bucket"],
        Key=identity["key"],
        VersionId=identity["version_id"],
    )
    with output.open("wb") as handle:
        shutil.copyfileobj(response["Body"], handle)
    if output.stat().st_size != identity["bytes"]:
        raise RuntimeError(f"download byte count differs: {identity['key']}")
    identity["sha256"] = sha256_file(output)


def source_keys(source_id: str) -> dict[str, str]:
    old_id = task264_sample_id(source_id)
    sample_prefix = f"{SOURCE_FINAL_PREFIX}/samples/{old_id}"
    return {
        "task264_metadata": f"{sample_prefix}/metadata.json",
        "target": f"{sample_prefix}/input_video.mp4",
        "gray": f"{GRAY_PREFIX}/{old_id}/method-f-masked-video-gray.mp4",
    }


def droid_metadata_key(source_metadata: dict[str, Any]) -> str:
    source_uri = source_metadata["source"]["uri"].split("?", 1)[0]
    marker = "s3://__OMNI_TV2V_BUCKET__/"
    if not source_uri.startswith(marker) or "/recordings/MP4/" not in source_uri:
        raise ValueError("Task 264 source URI is not a canonical DROID video")
    video_key = source_uri[len(marker):]
    episode_prefix = video_key.rsplit("/recordings/MP4/", 1)[0]
    episode_id = source_metadata["source"]["sample_id"]
    return f"{episode_prefix}/metadata_{episode_id}.json"


def media_record(probe: dict[str, Any], role: str) -> dict[str, Any]:
    return {
        "file": f"{role}_video.mp4",
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "num_frames": probe["num_frames"],
    }


def build_metadata(
    sample_root: Path,
    source_id: str,
    task264_metadata: dict[str, Any],
    action: str,
    source_objects: dict[str, dict[str, Any]],
    pipeline_commit: str,
) -> dict[str, Any]:
    input_probe = probe_video(sample_root / "input_video.mp4")
    target_probe = probe_video(sample_root / "target_video.mp4")
    comparable = ("width", "height", "fps", "num_frames")
    if any(input_probe[key] != target_probe[key] for key in comparable):
        raise ValueError("Input and Target media geometry/timing differ")
    reference_path = sample_root / "reference" / "first_frame.png"
    with Image.open(reference_path) as image:
        reference_width, reference_height = image.size
    if (reference_width, reference_height) != (
        target_probe["width"], target_probe["height"]
    ):
        raise ValueError("Reference dimensions differ from Target")
    prompt = build_prompt(action)
    optional = {
        "action": normalize_action(action),
        "evaluation_start_frame": 1,
        "conditioning_frame_count": 1,
        "source_task264_sample_id": task264_sample_id(source_id),
        "source_task264_producing_commit": TASK264_PRODUCING_COMMIT,
        "source_task264_generation_run": TASK264_GENERATION_RUN,
        "source_task264_run_manifest_sha256": TASK264_RUN_MANIFEST_SHA256,
        "source_objects": source_objects,
        "media_sha256": {
            "input": sha256_file(sample_root / "input_video.mp4"),
            "target": sha256_file(sample_root / "target_video.mp4"),
        },
        "prompt_sha256": hashlib.sha256((prompt + "\n").encode()).hexdigest(),
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": task261_sample_id(source_id),
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": "DROID 1.0.1 via Task 264",
            "split": "task264-delivered-intersection",
            "sample_id": task264_metadata["source"]["sample_id"],
            "uri": (
                f"s3://{SOURCE_FINAL_BUCKET}/{source_objects['target']['key']}"
                f"?versionId={source_objects['target']['version_id']}"
            ),
        },
        "media": {
            "input": media_record(input_probe, "input"),
            "target": media_record(target_probe, "target"),
        },
        "reference": {
            "directory": "reference",
            "assets": [{
                "path": "reference/first_frame.png",
                "mime_type": "image/png",
                "bytes": reference_path.stat().st_size,
                "sha256": sha256_file(reference_path),
                "properties": {
                    "width": reference_width,
                    "height": reference_height,
                },
            }],
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": "gate-b.1",
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_generated_sample(sample_root: Path, expected_commit: str) -> dict[str, Any]:
    result = validate_sample_directory(sample_root, expected_commit=expected_commit)
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    input_probe = probe_video(sample_root / "input_video.mp4")
    target_probe = probe_video(sample_root / "target_video.mp4")
    for key in ("width", "height", "fps", "num_frames"):
        if input_probe[key] != target_probe[key]:
            raise ValueError(f"Input/Target mismatch: {key}")
    if metadata["optional"].get("evaluation_start_frame") != 1:
        raise ValueError("evaluation_start_frame must equal 1")
    if normalize_action(metadata["optional"].get("action")) not in (
        sample_root / "prompt.txt"
    ).read_text(encoding="utf-8"):
        raise ValueError("Prompt does not contain the declared action")
    for video in ("input_video.mp4", "target_video.mp4"):
        verify_full_decode(sample_root / video)
    return result
