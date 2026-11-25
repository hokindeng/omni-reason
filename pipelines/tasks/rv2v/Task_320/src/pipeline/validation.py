"""Formal Task320 Validation construction and exact identity helpers."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlencode

from PIL import Image

from .config import SOURCE_REVISION, TASK_ID, TASK_NAME
from .raw_contract import validate_quality_record
from .reference_contract import stable_mime_type, validate_reference_bundle

LEGACY_SELECTION_SCHEMA = "task320-gate-b-validation-selection/1"
SELECTION_SCHEMA = "task320-gate-b-validation-selection/2"
SUPPORTED_SELECTION_SCHEMAS = {LEGACY_SELECTION_SCHEMA, SELECTION_SCHEMA}
TARGET_FRAME_COUNT = 81
MIN_FRAME_COUNT = 70
MAX_FRAME_COUNT = 91
PIPELINE_NAME = "task320-urdf-conditioned-human-to-robot-video-editing"
PIPELINE_VERSION = "1.0.1"
OUTPUT_CORE = ("input_video.mp4", "target_video.mp4", "prompt.txt")


class ValidationError(RuntimeError):
    """A formal sample or S3 object differs from its frozen identity."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checksum_b64(digest: str) -> str:
    return base64.b64encode(bytes.fromhex(digest)).decode("ascii")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an S3 URI: {uri}")
    bucket, separator, key = uri[5:].partition("/")
    if not bucket or not separator or not key:
        raise ValueError(f"incomplete S3 URI: {uri}")
    return bucket, key.rstrip("/")


def load_selection(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    schema = value.get("schema_version")
    if schema not in SUPPORTED_SELECTION_SCHEMAS:
        raise ValidationError("selection schema differs")
    if value.get("task") != f"{TASK_ID}_{TASK_NAME}":
        raise ValidationError("selection task differs")
    if value.get("source_revision") != SOURCE_REVISION:
        raise ValidationError("selection source revision differs")
    digest = value.get("selection_sha256")
    if not isinstance(digest, str) or digest != digest_json(
        {key: item for key, item in value.items() if key != "selection_sha256"}
    ):
        raise ValidationError("selection digest differs")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValidationError("selection must contain exactly eight samples")
    ids = [str(item.get("sample_id")) for item in samples]
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise ValidationError("selection sample IDs are not unique and sorted")
    covered = {stratum for item in samples for stratum in item.get("strata", [])}
    if not set(value.get("required_strata", [])).issubset(covered):
        raise ValidationError("selection Coverage is incomplete")
    if len({item.get("embodiment_id") for item in samples}) != 8:
        raise ValidationError("selection embodiment diversity differs")
    if schema == SELECTION_SCHEMA:
        policy = value.get("frame_count_policy")
        if not isinstance(policy, dict) or {
            "target": policy.get("target"),
            "minimum": policy.get("minimum"),
            "maximum": policy.get("maximum"),
        } != {
            "target": TARGET_FRAME_COUNT,
            "minimum": MIN_FRAME_COUNT,
            "maximum": MAX_FRAME_COUNT,
        }:
            raise ValidationError("selection frame-count policy differs")
        if not isinstance(policy.get("timeline_rule"), str) or not policy[
            "timeline_rule"
        ]:
            raise ValidationError("selection timeline rule is missing")
        if f"frames:{MIN_FRAME_COUNT}-{MAX_FRAME_COUNT}" not in set(
            value.get("required_strata", [])
        ):
            raise ValidationError("selection near-81 frame stratum is missing")
        if any(
            not MIN_FRAME_COUNT
            <= int(item.get("frame_count", -1))
            <= MAX_FRAME_COUNT
            for item in samples
        ):
            raise ValidationError("selection contains an out-of-band frame count")
    return value


def exact_versions(client: Any, bucket: str, key: str) -> tuple[list[str], list[str]]:
    versions: list[str] = []
    markers: list[str] = []
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket, Prefix=key):
        versions.extend(
            str(item["VersionId"])
            for item in page.get("Versions", [])
            if item.get("Key") == key
        )
        markers.extend(
            str(item["VersionId"])
            for item in page.get("DeleteMarkers", [])
            if item.get("Key") == key
        )
    return versions, markers


def _stream_to_file(body: Any, path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for block in iter(lambda: body.read(1024 * 1024), b""):
            stream.write(block)
            digest.update(block)
    return digest.hexdigest()


def download_raw_object(
    client: Any,
    *,
    bucket: str,
    spec: dict[str, Any],
    path: Path,
) -> None:
    response = client.get_object(
        Bucket=bucket,
        Key=spec["key"],
        VersionId=spec["version_id"],
        ChecksumMode="ENABLED",
    )
    digest = _stream_to_file(response["Body"], path)
    if (
        response.get("VersionId") != spec["version_id"]
        or response.get("ContentLength") != spec["bytes"]
        or response.get("ChecksumType") != "FULL_OBJECT"
        or response.get("ChecksumSHA256") != checksum_b64(spec["sha256"])
        or response.get("ServerSideEncryption") != "AES256"
        or response.get("Metadata", {}).get("sha256") != spec["sha256"]
        or path.stat().st_size != spec["bytes"]
        or digest != spec["sha256"]
    ):
        raise ValidationError(f"Raw object identity differs: {spec['key']}")


def probe_video(path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    if not Path(ffprobe).name.startswith("ffprobe"):
        import imageio_ffmpeg

        frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
        metadata = next(frames)
        frame_count = sum(1 for _ in frames)
        width, height = metadata["size"]
        return {
            "width": int(width),
            "height": int(height),
            "fps": float(metadata["fps"]),
            "num_frames": frame_count,
        }
    output = subprocess.run(
        [
            ffprobe,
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
    streams = json.loads(output.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValidationError(f"video stream count differs: {path}")
    stream = streams[0]
    numerator, denominator = str(stream["avg_frame_rate"]).split("/", 1)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }


def reference_inventory(reference_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in reference_root.rglob("*") if item.is_file()):
        relative = path.relative_to(reference_root.parent).as_posix()
        mime = stable_mime_type(path.relative_to(reference_root).as_posix())
        properties: dict[str, Any] = {}
        if mime.startswith("image/"):
            with Image.open(path) as image:
                properties = {"width": image.width, "height": image.height}
        records.append(
            {
                "path": relative,
                "mime_type": mime,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "properties": properties,
            }
        )
    if not records:
        raise ValidationError("Reference inventory is empty")
    return records


def _assert_selected_raw(
    selected: dict[str, Any], raw: dict[str, Any], probes: dict[str, dict[str, Any]]
) -> None:
    validate_quality_record(raw)
    for field in ("sample_id", "source_dataset", "source_path", "replacement_scope"):
        expected = selected["raw_sample_id"] if field == "sample_id" else selected[field]
        if raw.get(field) != expected:
            raise ValidationError(f"Raw metadata.{field} differs")
    timeline = raw["timeline"]
    for field in ("fps", "frame_count", "duration_seconds", "shorter_than_one_second"):
        if abs(float(timeline[field]) - float(selected[field])) > 1e-8:
            raise ValidationError(f"selected timeline.{field} differs")
    for role in ("input", "target"):
        probe = probes[role]
        declared = raw[f"{role}_video"]
        for field in ("width", "height", "frame_count"):
            observed = probe["num_frames"] if field == "frame_count" else probe[field]
            if observed != declared[field]:
                raise ValidationError(f"{role} decoded {field} differs")
        if abs(float(probe["fps"]) - float(declared["fps"])) > 1e-6:
            raise ValidationError(f"{role} decoded FPS differs")


def build_sample(
    client: Any,
    *,
    selected: dict[str, Any],
    reference_root: Path,
    sample_root: Path,
    pipeline_commit: str,
    ffprobe: str = "ffprobe",
) -> dict[str, Any]:
    if sample_root.exists():
        raise FileExistsError(sample_root)
    sample_root.mkdir(parents=True)
    raw_specs = selected["raw_objects"]
    for name in OUTPUT_CORE:
        download_raw_object(client, bucket="__OMNI_TV2V_BUCKET__", spec=raw_specs[name], path=sample_root / name)
    raw_metadata_path = sample_root / ".raw-metadata.json"
    download_raw_object(
        client,
        bucket="__OMNI_TV2V_BUCKET__",
        spec=raw_specs["metadata.json"],
        path=raw_metadata_path,
    )
    raw = json.loads(raw_metadata_path.read_text(encoding="utf-8"))
    probes = {
        role: probe_video(sample_root / f"{role}_video.mp4", ffprobe)
        for role in ("input", "target")
    }
    _assert_selected_raw(selected, raw, probes)
    bundle = reference_root / PurePosixPath(selected["embodiment_id"])
    validate_reference_bundle(bundle, selected["embodiment_id"])
    shutil.copytree(bundle, sample_root / "reference", symlinks=False)
    references = reference_inventory(sample_root / "reference")
    raw_metadata_path.unlink()
    metadata = {
        "schema_version": "1.0",
        "sample_id": selected["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": selected["source_dataset"],
            "split": PurePosixPath(selected["source_path"]).parts[0],
            "sample_id": selected["raw_sample_id"],
            "uri": f"s3://__OMNI_TV2V_BUCKET__/{selected['raw_pool_prefix']}/",
        },
        "media": {
            "input": {"file": "input_video.mp4", **probes["input"]},
            "target": {"file": "target_video.mp4", **probes["target"]},
        },
        "reference": {"directory": "reference", "assets": references},
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "replacement_scope": selected["replacement_scope"],
            "embodiment_id": selected["embodiment_id"],
            "duration_seconds": selected["duration_seconds"],
            "quality_contract": raw["quality_contract"],
            "strata": selected["strata"],
            "raw_objects": [
                {"role": name, **raw_specs[name]} for name in (*OUTPUT_CORE, "metadata.json")
            ],
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    from reference.metadata_contract.core.base import (  # type: ignore
        compute_sample_fingerprint,
        validate_sample_directory,
    )

    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    metadata_bytes = json.dumps(
        metadata,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    (sample_root / "metadata.json").write_bytes(metadata_bytes + b"\n")
    validate_sample_directory(sample_root, expected_commit=pipeline_commit)
    return metadata


def output_paths(sample_root: Path) -> list[Path]:
    references = sorted(path for path in (sample_root / "reference").rglob("*") if path.is_file())
    return [
        sample_root / "input_video.mp4",
        sample_root / "target_video.mp4",
        sample_root / "prompt.txt",
        *references,
        sample_root / "metadata.json",
    ]


def content_type(path: Path) -> str:
    if path.suffix.lower() == ".mp4":
        return "video/mp4"
    try:
        return stable_mime_type(path.name)
    except Exception:
        return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def object_tags(client: Any, bucket: str, key: str, version_id: str) -> dict[str, str]:
    result = client.get_object_tagging(Bucket=bucket, Key=key, VersionId=version_id)
    return {item["Key"]: item["Value"] for item in result.get("TagSet", [])}


def verify_destination_object(
    client: Any,
    *,
    bucket: str,
    key: str,
    path: Path,
    pipeline_commit: str,
    sample_fingerprint: str,
) -> dict[str, Any]:
    digest = sha256_file(path)
    versions, markers = exact_versions(client, bucket, key)
    if len(versions) != 1 or markers:
        raise ValidationError(f"Validation version history differs: {key}")
    version_id = versions[0]
    head = client.head_object(
        Bucket=bucket, Key=key, VersionId=version_id, ChecksumMode="ENABLED"
    )
    if (
        head.get("ContentLength") != path.stat().st_size
        or head.get("VersionId") != version_id
        or head.get("ChecksumType") != "FULL_OBJECT"
        or head.get("ChecksumSHA256") != checksum_b64(digest)
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != digest
        or head.get("Metadata", {}).get("pipeline-commit") != pipeline_commit
        or head.get("Metadata", {}).get("sample-fingerprint") != sample_fingerprint
        or object_tags(client, bucket, key, version_id)
        != {"Owner": "task-owner", "Task": TASK_ID, "Stage": "gate-b-validation"}
    ):
        raise ValidationError(f"Validation object controls differ: {key}")
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=version_id, ChecksumMode="ENABLED"
    )
    observed = hashlib.sha256()
    for block in iter(lambda: response["Body"].read(1024 * 1024), b""):
        observed.update(block)
    if observed.hexdigest() != digest:
        raise ValidationError(f"Validation object bytes differ: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "checksum_sha256": head["ChecksumSHA256"],
    }


def publish_sample(
    client: Any,
    *,
    sample_root: Path,
    destination_prefix: str,
    pipeline_commit: str,
) -> dict[str, Any]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    fingerprint = metadata["identity"]["sample_fingerprint"]
    paths = output_paths(sample_root)
    expected_keys = {
        f"{prefix}/{sample_root.name}/{path.relative_to(sample_root).as_posix()}"
        for path in paths
    }
    listed: set[str] = set()
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/{sample_root.name}/"):
        listed.update(str(item["Key"]) for item in page.get("Contents", []))
    if listed - expected_keys:
        raise ValidationError(f"Validation sample contains extra keys: {sample_root.name}")
    if f"{prefix}/{sample_root.name}/metadata.json" in listed and listed != expected_keys:
        raise ValidationError("metadata-last marker exists on a partial sample")
    created = 0
    records: list[dict[str, Any]] = []
    for path in paths:
        relative = path.relative_to(sample_root).as_posix()
        key = f"{prefix}/{sample_root.name}/{relative}"
        if key not in listed:
            digest = sha256_file(path)
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=body,
                    ContentType=content_type(path),
                    ServerSideEncryption="AES256",
                    ChecksumAlgorithm="SHA256",
                    Metadata={
                        "sha256": digest,
                        "pipeline-commit": pipeline_commit,
                        "sample-fingerprint": fingerprint,
                    },
                    Tagging=urlencode(
                        {"Owner": "task-owner", "Task": TASK_ID, "Stage": "gate-b-validation"}
                    ),
                    IfNoneMatch="*",
                )
            created += 1
        records.append(
            verify_destination_object(
                client,
                bucket=bucket,
                key=key,
                path=path,
                pipeline_commit=pipeline_commit,
                sample_fingerprint=fingerprint,
            )
        )
    return {
        "sample_id": sample_root.name,
        "created_object_count": created,
        "verified_object_count": len(records),
        "payload_bytes": sum(item["bytes"] for item in records),
        "sample_fingerprint": fingerprint,
        "objects": records,
    }
