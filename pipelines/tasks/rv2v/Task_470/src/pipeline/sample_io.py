"""RV2V metadata, five-part publication, and create-only S3 I/O for Task 470."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import numpy as np
from botocore.exceptions import ClientError
from core import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)

from .config import (
    CORE_FILES,
    OWNER_TAG_VALUE,
    REFERENCE_DIRECTORY,
    REFERENCE_PATH,
    TASK_ID,
    TASK_NAME,
)
from .media import ImageFacts, VideoFacts, validate_task_media


def build_metadata(
    *,
    sample_id: str,
    dataset: str,
    split: str,
    source_id: str,
    source_uri: str,
    pipeline_name: str,
    pipeline_version: str,
    pipeline_commit: str,
    optional: dict[str, Any],
    input_facts: VideoFacts,
    target_facts: VideoFacts,
    reference_facts: ImageFacts,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": dataset,
            "split": split,
            "sample_id": source_id,
            "uri": source_uri,
        },
        "media": {
            "input": input_facts.metadata("input"),
            "target": target_facts.metadata("target"),
        },
        "reference": {
            "directory": REFERENCE_DIRECTORY,
            "assets": [reference_facts.reference_metadata(REFERENCE_PATH)],
        },
        "pipeline": {
            "name": pipeline_name,
            "version": pipeline_version,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=pipeline_commit,
    )
    return metadata


def publish_atomic_sample(
    *,
    output_root: Path,
    sample_id: str,
    input_video: Path,
    target_video: Path,
    reference_image: Path,
    prompt: str,
    metadata: dict[str, Any],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample_id
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite sample: {destination}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root))
    try:
        shutil.copyfile(input_video, temporary / "input_video.mp4")
        shutil.copyfile(target_video, temporary / "target_video.mp4")
        (temporary / REFERENCE_DIRECTORY).mkdir()
        shutil.copyfile(reference_image, temporary / REFERENCE_PATH)
        (temporary / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            os.rename(temporary, destination)
        except OSError as error:
            if destination.exists():
                raise FileExistsError(
                    f"refusing to overwrite sample: {destination}"
                ) from error
            raise
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def validate_sample(
    sample_dir: Path,
    *,
    expected_prompt: str,
    expected_metadata: dict[str, Any],
    expected_commit: str,
    expected_input_frames: np.ndarray | None = None,
    expected_target_frames: np.ndarray | None = None,
    expected_reference_frame: np.ndarray | None = None,
) -> tuple[VideoFacts, VideoFacts, ImageFacts, dict[str, Any]]:
    names = tuple(sorted(item.name for item in sample_dir.iterdir()))
    expected_names = tuple(sorted((*CORE_FILES, REFERENCE_DIRECTORY)))
    if names != expected_names:
        raise ValueError(
            f"sample must contain four core files plus reference/: {sample_dir}"
        )
    if any((sample_dir / name).stat().st_size <= 0 for name in CORE_FILES):
        raise ValueError(f"sample contains an empty file: {sample_dir}")
    if (sample_dir / "prompt.txt").read_text(
        encoding="utf-8"
    ) != expected_prompt + "\n":
        raise ValueError(f"prompt bytes differ: {sample_dir}")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError(f"metadata differs: {sample_dir}")
    validate_sample_directory(sample_dir, expected_commit=expected_commit)
    input_facts, target_facts, reference_facts, relationship = validate_task_media(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        sample_dir / REFERENCE_PATH,
        expected_input_frames=expected_input_frames,
        expected_target_frames=expected_target_frames,
        expected_reference_frame=expected_reference_frame,
    )
    if input_facts.metadata("input") != metadata["media"]["input"]:
        raise ValueError("Input media facts differ from RV2V Metadata 1.0")
    if target_facts.metadata("target") != metadata["media"]["target"]:
        raise ValueError("Target media facts differ from RV2V Metadata 1.0")
    declared_reference = metadata["reference"]["assets"]
    if declared_reference != [reference_facts.reference_metadata(REFERENCE_PATH)]:
        raise ValueError("Reference media facts differ from RV2V Metadata 1.0")
    return input_facts, target_facts, reference_facts, relationship


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must be an s3:// URI ending in /")
    return parsed.netloc, parsed.path.lstrip("/")


def publish_payload_s3(
    client,
    *,
    bucket: str,
    key: str,
    payload: bytes,
    stage: str,
    content_type: str | None = None,
) -> dict[str, Any]:
    if not bucket or not key or not payload or stage not in {"Validation", "Final"}:
        raise ValueError("S3 payload identity, bytes, and formal stage must be valid")
    expected_sha = hashlib.sha256(payload).hexdigest()
    tags = urlencode(
        {
            "Owner": OWNER_TAG_VALUE,
            "Task": TASK_ID,
            "Stage": stage,
            "Dataset": "lewm-tworooms",
        }
    )
    request: dict[str, Any] = {
        "Bucket": bucket,
        "Key": key,
        "Body": payload,
        "ServerSideEncryption": "AES256",
        "IfNoneMatch": "*",
        "Metadata": {"sha256": expected_sha},
        "Tagging": tags,
    }
    if content_type is not None:
        request["ContentType"] = content_type
    try:
        response = client.put_object(**request)
        version_id = response.get("VersionId")
        action = "created"
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {
            "PreconditionFailed",
            "412",
        }:
            raise
        head = client.head_object(Bucket=bucket, Key=key)
        version_id = head.get("VersionId")
        action = "verified-existing"
    if not version_id:
        raise ValueError(f"S3 VersionId is absent for s3://{bucket}/{key}")
    version_request = {"Bucket": bucket, "Key": key, "VersionId": version_id}
    head = client.head_object(**version_request)
    if (
        head.get("ContentLength") != len(payload)
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != expected_sha
    ):
        raise ValueError(f"S3 object contract differs for s3://{bucket}/{key}")
    observed_tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(**version_request)["TagSet"]
    }
    expected_tags = {
        "Owner": OWNER_TAG_VALUE,
        "Task": TASK_ID,
        "Stage": stage,
        "Dataset": "lewm-tworooms",
    }
    if any(observed_tags.get(key) != value for key, value in expected_tags.items()):
        raise ValueError(f"S3 tags differ for s3://{bucket}/{key}")
    body = client.get_object(**version_request)["Body"]
    try:
        observed = body.read()
    finally:
        body.close()
    if observed != payload or hashlib.sha256(observed).hexdigest() != expected_sha:
        raise ValueError(f"S3 readback differs for s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version_id,
        "size": len(payload),
        "sha256": expected_sha,
        "action": action,
    }


def publish_sample_s3(
    client, sample_dir: Path, s3_prefix: str, *, stage: str
) -> list[dict[str, Any]]:
    bucket, prefix = _parse_s3_prefix(s3_prefix)
    records = []
    payload_names = (
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        REFERENCE_PATH,
        "metadata.json",
    )
    for name in payload_names:
        path = sample_dir / name
        records.append(
            publish_payload_s3(
                client,
                bucket=bucket,
                key=f"{prefix}{sample_dir.name}/{name}",
                payload=path.read_bytes(),
                stage=stage,
                content_type=(
                    "video/mp4"
                    if name.endswith(".mp4")
                    else "image/png"
                    if name.endswith(".png")
                    else "application/json"
                    if name.endswith(".json")
                    else "text/plain; charset=utf-8"
                ),
            )
        )
    return records


__all__ = [
    "build_metadata",
    "publish_atomic_sample",
    "publish_payload_s3",
    "publish_sample_s3",
    "validate_sample",
]
