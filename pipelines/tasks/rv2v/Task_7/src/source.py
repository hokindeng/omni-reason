"""Exact-version RefVideo-6M ZIP member access for Task 7."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from src.census import validate_candidate_prompt
from src.remote_zip import S3RangeReader


def _candidate_shape(selected: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_sample_id": selected["source_sample_id"],
        "members": selected["members"],
    }


def validate_prompt_payload(selected: dict[str, Any], payload: bytes) -> None:
    result = validate_candidate_prompt(_candidate_shape(selected), payload)
    if result["instructions"] != [selected["instruction"]]:
        raise ValueError("publisher instruction differs from the generation manifest")


def assert_archive_identity(client: Any, selected: dict[str, Any]) -> None:
    archive = selected["archive"]
    head = client.head_object(
        Bucket=archive["bucket"], Key=archive["key"], VersionId=archive["version_id"]
    )
    if int(head["ContentLength"]) != int(archive["bytes"]):
        raise RuntimeError("source archive byte count differs")
    if head["ETag"].strip('"') != archive["etag"].strip('"'):
        raise RuntimeError("source archive ETag differs")
    if head.get("VersionId") != archive["version_id"]:
        raise RuntimeError("source archive VersionId differs")


def extract_from_s3(client: Any, selected: dict[str, Any], sample_root: Path) -> None:
    archive = selected["archive"]
    assert_archive_identity(client, selected)
    reader = S3RangeReader(
        client,
        bucket=archive["bucket"],
        key=archive["key"],
        version_id=archive["version_id"],
        size=int(archive["bytes"]),
    )
    destinations = {
        "input": sample_root / "input_video.mp4",
        "target": sample_root / "target_video.mp4",
        "reference": sample_root / "reference" / "reference_image1.jpeg",
    }
    (sample_root / "reference").mkdir()
    with zipfile.ZipFile(reader) as handle:
        for role in ("prompt", "input", "target", "reference"):
            expected = selected["members"][role]
            info = handle.getinfo(expected["path"])
            if info.file_size != expected["bytes"] or f"{info.CRC:08x}" != expected["crc32"]:
                raise RuntimeError(f"{role} ZIP member identity differs")
        prompt_payload = handle.read(selected["members"]["prompt"]["path"])
        validate_prompt_payload(selected, prompt_payload)
        for role, destination in destinations.items():
            with handle.open(selected["members"][role]["path"]) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
    assert_archive_identity(client, selected)


def extract_from_local(local_source: Path, selected: dict[str, Any], sample_root: Path) -> None:
    source_root = local_source / selected["source_sample_id"]
    mapping = {
        "input": (source_root / "input_video.mp4", sample_root / "input_video.mp4"),
        "target": (source_root / "target_video.mp4", sample_root / "target_video.mp4"),
        "reference": (
            source_root / "reference_image1.jpeg",
            sample_root / "reference" / "reference_image1.jpeg",
        ),
    }
    prompt_path = source_root / "prompt.json"
    validate_prompt_payload(selected, prompt_path.read_bytes())
    (sample_root / "reference").mkdir()
    for source, destination in mapping.values():
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copyfile(source, destination)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("expected an s3:// URI")
    bucket, separator, key = uri[5:].partition("/")
    if not separator or not bucket or not key:
        raise ValueError("invalid S3 URI")
    return bucket, key.rstrip("/")
