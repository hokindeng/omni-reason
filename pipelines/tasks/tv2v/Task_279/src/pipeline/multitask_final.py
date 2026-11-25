"""Canonical Final publication and complete readback for Task 279 Full."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Any, Callable, Iterable

from .multitask_full import (
    BUCKET,
    EXPECTED_CANONICAL_FILES,
    EXPECTED_FULL_UNITS,
    FULL_STAGING_AUDIT_SCHEMA,
)
from .multitask_full_plan import canonical_sha256
from .multitask_pipeline import TASK_ID, TASK_NAME
from .source import sha256_file


FINAL_PREFIX = f"final/taxonomy/{TASK_ID}_{TASK_NAME}/"
FINAL_S3_PREFIX = f"s3://{BUCKET}/{FINAL_PREFIX}"
FINAL_INVENTORY_SCHEMA = "task279-multitask-final-output-inventory/2"
FINAL_AUDIT_SCHEMA = "task279-multitask-final-publication-audit/2"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"required JSON is not a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"required JSON is not an object: {path}")
    return value


def load_staging_audit(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    digest_input = dict(value)
    digest = digest_input.pop("audit_sha256", None)
    samples = value.get("samples")
    exclusions = value.get("excluded_samples")
    sample_count = value.get("sample_count")
    exclusion_count = value.get("excluded_sample_count")
    if (
        value.get("schema_version") != FULL_STAGING_AUDIT_SCHEMA
        or type(sample_count) is not int
        or sample_count <= 0
        or type(exclusion_count) is not int
        or exclusion_count < 0
        or sample_count + exclusion_count != EXPECTED_FULL_UNITS
        or value.get("planned_candidate_count") != EXPECTED_FULL_UNITS
        or value.get("payload_object_count")
        != sample_count * len(EXPECTED_CANONICAL_FILES)
        or not isinstance(samples, list)
        or len(samples) != sample_count
        or not isinstance(exclusions, list)
        or len(exclusions) != exclusion_count
        or value.get("available_upstream_only") is not True
        or value.get("complete_decode_and_source_match_verified") is not True
        or value.get("valid") is not True
        or digest != canonical_sha256(digest_input)
    ):
        raise ValueError("Full staging audit violates the publication contract")
    planned_ids = [
        f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        for index in range(EXPECTED_FULL_UNITS)
    ]
    sample_ids = [item.get("sample_id") for item in samples]
    exclusion_ids = [item.get("sample_id") for item in exclusions]
    if (
        sample_ids != sorted(sample_ids)
        or exclusion_ids != sorted(exclusion_ids)
        or sorted(sample_ids + exclusion_ids) != planned_ids
        or any(
            item.get("disposition")
            != "excluded-unusable-source-view-cadence"
            for item in exclusions
        )
    ):
        raise ValueError("Full staging audit candidate disposition is not canonical")
    return value


def build_expected_payloads(
    *,
    sample_root: Path,
    staging_audit: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    if not sample_root.is_dir() or sample_root.is_symlink():
        raise ValueError("Full sample root must be a real directory")
    expected_sample_ids = {item["sample_id"] for item in staging_audit["samples"]}
    if {entry.name for entry in sample_root.iterdir()} != expected_sample_ids:
        raise ValueError("Full sample root differs from the staging audit")
    expected: dict[str, dict[str, Any]] = {}
    computed_bytes = 0
    for sample in staging_audit["samples"]:
        sample_id = sample["sample_id"]
        files = sample.get("files")
        if not isinstance(files, dict) or tuple(sorted(files)) != EXPECTED_CANONICAL_FILES:
            raise ValueError(f"Full staging file set is invalid: {sample_id}")
        directory = sample_root / sample_id
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Full sample directory is invalid: {sample_id}")
        if {entry.name for entry in directory.iterdir()} != set(
            EXPECTED_CANONICAL_FILES
        ):
            raise ValueError(f"Full local file set is invalid: {sample_id}")
        for filename in EXPECTED_CANONICAL_FILES:
            local = directory / filename
            record = files[filename]
            if (
                not local.is_file()
                or local.is_symlink()
                or local.stat().st_size != record.get("bytes")
                or sha256_file(local) != record.get("sha256")
            ):
                raise ValueError(f"Full local payload differs from audit: {sample_id}/{filename}")
            relative_key = f"{sample_id}/{filename}"
            key = FINAL_PREFIX + relative_key
            expected[key] = {
                "sample_id": sample_id,
                "filename": filename,
                "relative_key": relative_key,
                "path": local,
                "size_bytes": int(record["bytes"]),
                "sha256": str(record["sha256"]),
            }
            computed_bytes += int(record["bytes"])
    if (
        len(expected) != staging_audit["payload_object_count"]
        or computed_bytes != staging_audit["payload_bytes"]
    ):
        raise ValueError("Full local payload totals differ from the staging audit")
    return expected


def _iter_body(body: Any, *, block_size: int = 8 * 1024 * 1024) -> Iterable[bytes]:
    while True:
        block = body.read(block_size)
        if not block:
            return
        if not isinstance(block, bytes):
            raise ValueError("S3 response body returned non-byte content")
        yield block


def _checksum_b64(sha256: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256)).decode("ascii")


def latest_final_versions(client: Any) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    latest_delete_markers: set[str] = set()
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=FINAL_PREFIX):
        for item in page.get("Versions", []):
            if item.get("IsLatest"):
                if item["Key"] in latest:
                    raise ValueError("S3 returned duplicate latest Final versions")
                latest[item["Key"]] = item
        latest_delete_markers.update(
            item["Key"]
            for item in page.get("DeleteMarkers", [])
            if item.get("IsLatest")
        )
    overlap = set(latest) & latest_delete_markers
    if overlap:
        raise ValueError("Final key is both visible and a latest delete marker")
    return latest


def verify_exact_version(
    client: Any,
    *,
    key: str,
    version_id: str,
    expected: dict[str, Any],
) -> dict[str, Any]:
    response = client.get_object(
        Bucket=BUCKET,
        Key=key,
        VersionId=version_id,
        ChecksumMode="ENABLED",
    )
    if (
        response.get("VersionId") != version_id
        or int(response.get("ContentLength", -1)) != expected["size_bytes"]
        or response.get("ChecksumSHA256")
        not in (None, _checksum_b64(expected["sha256"]))
    ):
        raise ValueError(f"Final exact-version headers differ: {key}")
    body = response["Body"]
    digest = hashlib.sha256()
    observed_bytes = 0
    try:
        for block in _iter_body(body):
            digest.update(block)
            observed_bytes += len(block)
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()
    if (
        observed_bytes != expected["size_bytes"]
        or digest.hexdigest() != expected["sha256"]
    ):
        raise ValueError(f"Final exact-version payload differs: {key}")
    return {
        "relative_key": expected["relative_key"],
        "s3_key": key,
        "s3_uri": f"s3://{BUCKET}/{key}",
        "version_id": version_id,
        "etag": str(response.get("ETag", "")).strip('"'),
        "size_bytes": expected["size_bytes"],
        "sha256": expected["sha256"],
    }


def verify_current_subset(
    client: Any,
    *,
    expected: dict[str, dict[str, Any]],
    current: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    extras = sorted(set(current) - set(expected))
    if extras:
        raise ValueError(f"canonical Final contains unplanned keys: {extras}")
    records: list[dict[str, Any]] = []
    for key in sorted(current):
        item = current[key]
        if int(item["Size"]) != expected[key]["size_bytes"]:
            raise ValueError(f"canonical Final size differs: {key}")
        records.append(
            verify_exact_version(
                client,
                key=key,
                version_id=item["VersionId"],
                expected=expected[key],
            )
        )
    return records


def _content_type(filename: str) -> str:
    if filename.endswith(".mp4"):
        return "video/mp4"
    if filename.endswith(".json"):
        return "application/json"
    if filename.endswith(".txt"):
        return "text/plain; charset=utf-8"
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def publish_missing_object(
    client: Any,
    *,
    key: str,
    expected: dict[str, Any],
) -> str:
    with expected["path"].open("rb") as stream:
        response = client.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=stream,
            ContentLength=expected["size_bytes"],
            ContentType=_content_type(expected["filename"]),
            ChecksumSHA256=_checksum_b64(expected["sha256"]),
            Metadata={"sha256": expected["sha256"]},
            ServerSideEncryption="AES256",
            IfNoneMatch="*",
        )
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Final put returned no VersionId: {key}")
    return version_id


def publish_canonical_final(
    *,
    client: Any,
    expected: dict[str, dict[str, Any]],
    planner: Callable[[int, bool], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Plan, publish missing objects, fully read back, then prove exact resume."""

    sample_files: dict[str, set[str]] = {}
    for item in expected.values():
        sample_files.setdefault(item["sample_id"], set()).add(item["filename"])
    if (
        not sample_files
        or len(expected) != len(sample_files) * len(EXPECTED_CANONICAL_FILES)
        or any(files != set(EXPECTED_CANONICAL_FILES) for files in sample_files.values())
    ):
        raise ValueError(
            "Final publication plan is not the exact available-upstream payload set"
        )
    versioning = client.get_bucket_versioning(Bucket=BUCKET)
    if versioning.get("Status") != "Enabled":
        raise ValueError("__OMNI_TV2V_BUCKET__ bucket versioning is not enabled")
    before = latest_final_versions(client)
    try:
        verified_before = verify_current_subset(
            client,
            expected=expected,
            current=before,
        )
        validated_resume = bool(before)
    except ValueError:
        collision_plan = planner(len(before), False)
        if collision_plan.get("standard_write_allowed") is not False:
            raise ValueError("collision planner unexpectedly allowed Final writes")
        raise
    prewrite_plan = planner(len(before), validated_resume)
    if (
        prewrite_plan.get("canonical_s3_prefix") != FINAL_S3_PREFIX
        or prewrite_plan.get("standard_write_allowed") is not True
    ):
        raise ValueError("Workflow 3.5 Final planner did not authorize standard write")

    uploaded_versions: dict[str, str] = {}
    for key in sorted(set(expected) - set(before)):
        uploaded_versions[key] = publish_missing_object(
            client,
            key=key,
            expected=expected[key],
        )

    after = latest_final_versions(client)
    if set(after) != set(expected):
        raise ValueError("canonical Final key set differs after publication")
    final_records = verify_current_subset(
        client,
        expected=expected,
        current=after,
    )
    for key, version_id in uploaded_versions.items():
        if after[key]["VersionId"] != version_id:
            raise ValueError("a newly published Final object is not the latest version")

    resume_state = latest_final_versions(client)
    resume_records = verify_current_subset(
        client,
        expected=expected,
        current=resume_state,
    )
    resume_plan = planner(len(resume_state), True)
    if (
        resume_plan.get("disposition") != "VALIDATED_CANONICAL_RESUME"
        or resume_plan.get("standard_write_allowed") is not True
        or [item["version_id"] for item in resume_records]
        != [item["version_id"] for item in final_records]
    ):
        raise ValueError("deterministic Final resume proof failed")

    inventory: dict[str, Any] = {
        "schema_version": FINAL_INVENTORY_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "s3_prefix": FINAL_S3_PREFIX,
        "sample_count": len(sample_files),
        "payload_object_count": len(final_records),
        "payload_bytes": sum(item["size_bytes"] for item in final_records),
        "objects": final_records,
    }
    inventory["output_inventory_sha256"] = canonical_sha256(inventory)
    audit: dict[str, Any] = {
        "schema_version": FINAL_AUDIT_SCHEMA,
        "result": "PASS",
        "task": inventory["task"],
        "s3_prefix": FINAL_S3_PREFIX,
        "prewrite_plan": prewrite_plan,
        "initial_exact_object_count": len(verified_before),
        "uploaded_object_count": len(uploaded_versions),
        "final_exact_object_count": len(final_records),
        "sample_count": inventory["sample_count"],
        "payload_object_count": inventory["payload_object_count"],
        "payload_bytes": inventory["payload_bytes"],
        "output_inventory_sha256": inventory["output_inventory_sha256"],
        "create_only_writes": True,
        "complete_exact_version_readback": True,
        "resume_verified": True,
        "no_overwrite_verified": True,
        "bucket_versioning": "Enabled",
        "valid": True,
    }
    audit["audit_sha256"] = canonical_sha256(audit)
    return inventory, audit
