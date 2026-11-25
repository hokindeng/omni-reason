from __future__ import annotations

import hashlib
import json
import mimetypes
import tempfile
from pathlib import Path
from urllib.parse import urlencode

import boto3
from botocore.exceptions import ClientError

from .pipeline import Task348Pipeline, validate_sample_directory
from .source import Candidate

CANONICAL_FILES = (
    "input_video.mp4",
    "metadata.json",
    "prompt.txt",
    "target_video.mp4",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("Validation destination must start with s3://")
    bucket_and_key = uri[5:]
    bucket, separator, key = bucket_and_key.partition("/")
    if not bucket or not separator or not key:
        raise ValueError(
            "Validation destination must contain a bucket and nonempty prefix"
        )
    return bucket, key.rstrip("/") + "/"


def _head_or_none(client: object, bucket: str, key: str) -> dict[str, object] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = exc.response.get("Error", {}).get("Code")
        if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _readback(
    client: object,
    *,
    bucket: str,
    key: str,
    version_id: str,
    destination: Path,
) -> dict[str, object]:
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    body = response["Body"]
    try:
        with destination.open("wb") as output:
            for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
                output.write(chunk)
    finally:
        body.close()
    return {
        "key": key,
        "version_id": version_id,
        "bytes": destination.stat().st_size,
        "sha256": _sha256(destination),
        "etag": str(response["ETag"]).strip('"'),
    }


def _upload_or_verify_file(
    client: object,
    *,
    bucket: str,
    key: str,
    source: Path,
    readback: Path,
) -> tuple[dict[str, object], bool]:
    source_sha256 = _sha256(source)
    head = _head_or_none(client, bucket, key)
    wrote = False
    if head is None:
        content_type = (
            mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        )
        with source.open("rb") as body:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                Metadata={"sha256": source_sha256},
                Tagging=urlencode(
                    {
                        "Owner": "task-owner",
                        "Task": "Task_348",
                        "Scope": "Validation",
                    }
                ),
                IfNoneMatch="*",
            )
        version_id = response.get("VersionId")
        if not isinstance(version_id, str) or not version_id:
            raise ValueError(f"S3 did not return a VersionId for {key}")
        wrote = True
    else:
        version_id = head.get("VersionId")
        if not isinstance(version_id, str) or not version_id:
            raise ValueError(f"Existing S3 object has no VersionId: {key}")
    record = _readback(
        client,
        bucket=bucket,
        key=key,
        version_id=version_id,
        destination=readback,
    )
    if record["sha256"] != source_sha256 or record["bytes"] != source.stat().st_size:
        raise ValueError(f"S3 readback differs from deterministic local output: {key}")
    record["status"] = "uploaded" if wrote else "verified-existing"
    return record, wrote


def _write_new_json(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def publish_validation_samples(
    pipeline: Task348Pipeline,
    candidates: list[Candidate],
    s3_prefix: str,
    *,
    receipt_output: Path,
) -> dict[str, object]:
    bucket, prefix = _parse_s3_prefix(s3_prefix)
    client = boto3.client("s3")
    sample_records: list[dict[str, object]] = []
    wrote_objects = 0
    with tempfile.TemporaryDirectory(prefix="task348-validation-") as temporary:
        temporary_root = Path(temporary)
        for candidate in candidates:
            local_root = temporary_root / "local"
            result = pipeline.generate_one(candidate, local_root)
            validate_sample_directory(result.path, expected_commit=pipeline.commit)
            readback_root = temporary_root / "readback" / candidate.sample_id
            readback_root.mkdir(parents=True)
            objects: list[dict[str, object]] = []
            for name in CANONICAL_FILES:
                record, wrote = _upload_or_verify_file(
                    client,
                    bucket=bucket,
                    key=f"{prefix}{candidate.sample_id}/{name}",
                    source=result.path / name,
                    readback=readback_root / name,
                )
                objects.append(record)
                wrote_objects += int(wrote)
            validate_sample_directory(readback_root, expected_commit=pipeline.commit)
            sample_records.append(
                {
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.index,
                    "source_id": candidate.stable_key,
                    "objects": objects,
                }
            )
    receipt = {
        "schema_version": "task348-validation-publication/1",
        "pipeline_commit": pipeline.commit,
        "s3_prefix": s3_prefix.rstrip("/") + "/",
        "sample_count": len(sample_records),
        "payload_object_count": len(sample_records) * len(CANONICAL_FILES),
        "payload_bytes": sum(
            int(item["bytes"])
            for sample in sample_records
            for item in sample["objects"]
        ),
        "objects_written_this_invocation": wrote_objects,
        "samples": sample_records,
    }
    _write_new_json(receipt_output, receipt)
    return receipt
