"""Strict local manifest for audited, byte-identical Task 284 carry-forward."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import config


SCHEMA = "task284-carry-forward-manifest/1"
PAYLOAD_FILES = frozenset({
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    config.REFERENCE_PATH,
})
REUSABLE_FILES = PAYLOAD_FILES - {"metadata.json"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def digest_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def _exact(value: Any, fields: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} fields are invalid")
    return value


def load_manifest(path: Path) -> dict:
    manifest = _exact(
        json.loads(path.read_text(encoding="utf-8")),
        {
            "schema_version",
            "task",
            "source_pipeline_commit",
            "source_pipeline_version",
            "repair_audit",
            "sample_count",
            "samples",
            "manifest_digest",
        },
        "carry-forward manifest",
    )
    if manifest["schema_version"] != SCHEMA:
        raise ValueError("carry-forward manifest schema is invalid")
    if manifest["task"] != {"id": config.TASK_ID, "name": config.TASK_NAME}:
        raise ValueError("carry-forward manifest task identity is invalid")
    if not isinstance(manifest["source_pipeline_commit"], str) or not _COMMIT.fullmatch(
        manifest["source_pipeline_commit"]
    ):
        raise ValueError("carry-forward source commit is invalid")
    if not isinstance(manifest["source_pipeline_version"], str) \
            or not manifest["source_pipeline_version"]:
        raise ValueError("carry-forward source pipeline version is invalid")
    audit = _exact(
        manifest["repair_audit"],
        {"audit_digest", "archive_prefix", "source_prefix"},
        "carry-forward repair_audit",
    )
    if not isinstance(audit["audit_digest"], str) or not _SHA256.fullmatch(
        audit["audit_digest"]
    ):
        raise ValueError("carry-forward audit digest is invalid")
    for field in ("archive_prefix", "source_prefix"):
        if not isinstance(audit[field], str) or not audit[field].startswith("s3://"):
            raise ValueError(f"carry-forward {field} is invalid")
    if audit["source_prefix"].rstrip("/") != config.FINAL_S3_URI:
        raise ValueError("carry-forward source prefix is not canonical Task 284 Final")
    samples = manifest["samples"]
    if isinstance(manifest["sample_count"], bool) \
            or not isinstance(manifest["sample_count"], int) \
            or not isinstance(samples, list) \
            or manifest["sample_count"] != len(samples):
        raise ValueError("carry-forward sample count is invalid")
    for sample_index, sample in enumerate(samples):
        sample = _exact(sample, {"sample_id", "files"}, f"samples[{sample_index}]")
        sample_id = sample["sample_id"]
        if not isinstance(sample_id, str) or sample_id != TaskSampleId.from_index(
            sample_index + 1
        ):
            raise ValueError("carry-forward samples are not in canonical contiguous order")
        files = sample["files"]
        if not isinstance(files, dict) or set(files) != PAYLOAD_FILES:
            raise ValueError(f"carry-forward files are incomplete: {sample_id}")
        for relative, record in files.items():
            record = _exact(
                record,
                {"bytes", "sha256", "etag", "source_version_id", "archive_version_id"},
                f"{sample_id}/{relative}",
            )
            if isinstance(record["bytes"], bool) or not isinstance(record["bytes"], int) \
                    or record["bytes"] < 1:
                raise ValueError(f"carry-forward size is invalid: {sample_id}/{relative}")
            if not isinstance(record["sha256"], str) or not _SHA256.fullmatch(
                record["sha256"]
            ):
                raise ValueError(f"carry-forward hash is invalid: {sample_id}/{relative}")
            for field in ("etag", "source_version_id", "archive_version_id"):
                if not isinstance(record[field], str) or not record[field]:
                    raise ValueError(
                        f"carry-forward {field} is invalid: {sample_id}/{relative}"
                    )
    unsigned = dict(manifest)
    claimed_digest = unsigned.pop("manifest_digest")
    if not isinstance(claimed_digest, str) or digest_json(unsigned) != claimed_digest:
        raise ValueError("carry-forward manifest digest differs")
    return manifest


class TaskSampleId:
    @staticmethod
    def from_index(index: int) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"


def sample_map(manifest: dict) -> dict[str, dict]:
    return {sample["sample_id"]: sample for sample in manifest["samples"]}
