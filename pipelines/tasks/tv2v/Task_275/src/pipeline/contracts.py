"""Task-specific four-file, prompt, continuation, and publish checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import imageio.v2 as imageio

from core import validate_metadata

from . import config
from .prompting import exact_prompt_bytes, prompt_spec_from_mapping, validate_prompt_spec


REQUIRED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def video_metadata(path: Path) -> dict[str, int | float]:
    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        frame_count = int(reader.count_frames())
    finally:
        reader.close()
    width, height = (int(value) for value in metadata["size"])
    return {
        "width": width,
        "height": height,
        "fps": float(metadata["fps"]),
        "num_frames": frame_count,
    }


def _int_list(value: object, *, field: str, length: int) -> list[int]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(not isinstance(item, int) for item in value)
        or value != sorted(value)
        or len(value) != len(set(value))
    ):
        raise ValueError(f"metadata.optional.continuation.{field} is invalid")
    return value


def _validate_continuation(metadata: dict) -> dict:
    optional = metadata.get("optional")
    if not isinstance(optional, dict):
        raise ValueError("metadata.optional must be an object")
    continuation = optional.get("continuation")
    if not isinstance(continuation, dict) or set(continuation) != {
        "frames_per_side",
        "input_frame_ids",
        "target_frame_ids",
        "input_source_positions",
        "target_source_positions",
        "boundary_frame_ids",
        "adjacent_without_overlap",
    }:
        raise ValueError("metadata continuation contract fields are invalid")
    if continuation["frames_per_side"] != config.FRAMES_PER_SIDE:
        raise ValueError("continuation frames_per_side must equal 81")
    input_ids = _int_list(
        continuation["input_frame_ids"], field="input_frame_ids",
        length=config.FRAMES_PER_SIDE,
    )
    target_ids = _int_list(
        continuation["target_frame_ids"], field="target_frame_ids",
        length=config.FRAMES_PER_SIDE,
    )
    input_positions = _int_list(
        continuation["input_source_positions"], field="input_source_positions",
        length=config.FRAMES_PER_SIDE,
    )
    target_positions = _int_list(
        continuation["target_source_positions"], field="target_source_positions",
        length=config.FRAMES_PER_SIDE,
    )
    positions = input_positions + target_positions
    if positions != list(range(positions[0], positions[0] + config.TOTAL_WINDOW_FRAMES)):
        raise ValueError("Input and Target source positions must be exactly adjacent")
    if set(input_ids).intersection(target_ids) or input_ids[-1] >= target_ids[0]:
        raise ValueError("Input and Target frame IDs must be ordered and disjoint")
    if continuation["boundary_frame_ids"] != [input_ids[-1], target_ids[0]]:
        raise ValueError("continuation boundary does not match the exact frame lists")
    if continuation["adjacent_without_overlap"] is not True:
        raise ValueError("continuation must explicitly attest adjacency without overlap")
    return continuation


def _validate_source_pair(
    metadata: dict,
    expected_source_pair: dict[str, str] | None,
) -> None:
    pair = metadata["optional"].get("source_pair")
    required = {
        "annotation_uri",
        "annotation_version_id",
        "annotation_sha256",
        "data_uri",
        "data_version_id",
        "data_sha256",
        "program_uri",
        "program_version_id",
        "program_sha256",
        "object_catalog_uri",
        "object_catalog_version_id",
        "object_catalog_sha256",
    }
    if (
        not isinstance(pair, dict)
        or set(pair) != required
        or any(not isinstance(value, str) or not value for value in pair.values())
    ):
        raise ValueError("metadata source_pair contract is invalid")
    fixed = {
        "program_uri": f"s3://__OMNI_TV2V_BUCKET__/{config.PROGRAM_KEY}",
        "program_version_id": config.PROGRAM_VERSION_ID,
        "program_sha256": config.PROGRAM_SHA256,
        "object_catalog_uri": f"s3://__OMNI_TV2V_BUCKET__/{config.OBJECT_REPAIR_KEY}",
        "object_catalog_version_id": config.OBJECT_REPAIR_VERSION_ID,
        "object_catalog_sha256": config.OBJECT_REPAIR_SHA256,
    }
    if any(pair[key] != value for key, value in fixed.items()):
        raise ValueError("metadata fixed program/object catalogue identity drifted")
    if metadata["source"]["uri"] != pair["data_uri"]:
        raise ValueError("metadata source URI does not match the bound data object")
    if expected_source_pair is not None and pair != expected_source_pair:
        raise ValueError("metadata annotation/data source identity drifted")


def validate_sample(
    sample_dir: Path,
    *,
    expected_commit: str,
    expected_sample_id: str | None = None,
    expected_source_pair: dict[str, str] | None = None,
) -> dict:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory does not exist: {sample_dir}")
    sample_id = expected_sample_id or sample_dir.name
    observed = {path.name for path in sample_dir.iterdir()}
    if observed != REQUIRED_FILES:
        raise ValueError(f"{sample_id} must contain exactly four canonical files")
    for name in REQUIRED_FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"{sample_id}/{name} is empty")

    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("metadata task identity does not match canonical Task 275")
    if metadata["pipeline"]["name"] != config.TASK_NAME:
        raise ValueError("metadata pipeline name does not match the task contract")
    _validate_source_pair(metadata, expected_source_pair)

    program = metadata["optional"].get("program_selection")
    if not isinstance(program, dict):
        raise ValueError("metadata lacks program_selection")
    object_names = program.get("object_names")
    if (
        not isinstance(object_names, list)
        or not object_names
        or any(not isinstance(item, str) or not item for item in object_names)
    ):
        raise ValueError("metadata program_selection.object_names is invalid")
    prompt_spec = prompt_spec_from_mapping(metadata["optional"].get("prompt_spec", {}))
    validate_prompt_spec(prompt_spec, expected_object_names=object_names)
    prompt_bytes = (sample_dir / "prompt.txt").read_bytes()
    if prompt_bytes != exact_prompt_bytes(prompt_spec):
        raise ValueError("prompt.txt bytes do not match the structured prompt contract")
    prompt_bytes.decode("utf-8")
    continuation = _validate_continuation(metadata)

    media = {}
    for role in ("input", "target"):
        facts = video_metadata(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if facts[field] != declared[field]:
                raise ValueError(f"{role} {field} disagrees with metadata")
        if abs(float(facts["fps"]) - float(declared["fps"])) > 1e-3:
            raise ValueError(f"{role} fps disagrees with metadata")
        if facts["num_frames"] != config.FRAMES_PER_SIDE:
            raise ValueError(f"{role} must contain exactly 81 decoded frames")
        if abs(float(facts["fps"]) - config.FPS) > 1e-3:
            raise ValueError(f"{role} must decode at 30 FPS")
        media[role] = facts
    if media["input"] != media["target"]:
        raise ValueError("Task 275 Input and Target media properties must match")

    files = {
        name: {
            "bytes": (sample_dir / name).stat().st_size,
            "sha256": file_sha256(sample_dir / name),
        }
        for name in sorted(REQUIRED_FILES)
    }
    if files["input_video.mp4"]["sha256"] == files["target_video.mp4"]["sha256"]:
        raise ValueError("continuation Target must not be byte-identical to Input")
    return {
        "sample_id": sample_id,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "input": media["input"],
        "target": media["target"],
        "boundary_frame_ids": continuation["boundary_frame_ids"],
        "prompt": prompt_spec.text,
        "files": files,
    }


def _split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def publish_sample(sample_dir: Path, destination_uri: str, *, s3_client) -> dict:
    """Upload conditionally; identical remote objects are resume-safe."""
    from botocore.exceptions import ClientError

    bucket, prefix = _split_s3_uri(destination_uri.rstrip("/"))
    uploaded, skipped = [], []
    for name in sorted(REQUIRED_FILES):
        path = sample_dir / name
        digest, size = file_sha256(path), path.stat().st_size
        key = f"{prefix}/{sample_dir.name}/{name}"
        try:
            remote = s3_client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in {
                "404", "NoSuchKey", "NotFound"
            }:
                raise
        else:
            if (
                int(remote["ContentLength"]) == size
                and remote.get("Metadata", {}).get("sha256") == digest
            ):
                skipped.append(key)
                continue
            raise ValueError(
                f"refusing to overwrite non-identical S3 object: s3://{bucket}/{key}"
            )
        with path.open("rb") as handle:
            s3_client.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ContentLength=size,
                Metadata={"sha256": digest},
                IfNoneMatch="*",
            )
        uploaded.append(key)
    return {"uploaded": uploaded, "skipped": skipped}
