#!/usr/bin/env python3
"""Freeze Task 298's completed 32B full-corpus screen into a Full manifest."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.annotations import (  # noqa: E402
    DIRECTION_COORDINATE_CONVENTION,
    PROMPT_POLICY,
    SCHEMA_VERSION,
    load_annotations,
    seal_manifest,
    validate_record,
)


REGION = "us-east-2"
COMPLETION_SCHEMA = "task298-32b-rescreen-completion/7"
RUN_SCHEMA = "task298-32b-rescreen-run/7"
MODEL_ID = "/opt/models/Qwen2.5-VL-32B-Instruct-AWQ-66c370b"


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def parse_s3_prefix(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    prefix = parsed.path.lstrip("/").rstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not prefix:
        raise ValueError("s3_prefix_invalid")
    return parsed.netloc, prefix


def get_exact_json(
    s3: Any,
    bucket: str,
    key: str,
    version_id: str,
    expected_sha256: str,
) -> dict[str, Any]:
    response = s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    payload = response["Body"].read()
    if response.get("VersionId") != version_id:
        raise RuntimeError(f"version_readback_mismatch:{key}")
    if sha256_bytes(payload) != expected_sha256:
        raise RuntimeError(f"sha256_readback_mismatch:{key}")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"json_object_required:{key}")
    return value


def freeze_accepts(
    rows: list[dict[str, Any]], expected_accepts: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    indexed: dict[int, dict[str, Any]] = {}
    decisions: Counter[str] = Counter()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("first_pass_record_not_object")
        ordinal = int(row["ordinal"])
        if ordinal < 0 or ordinal in indexed:
            raise ValueError(f"first_pass_ordinal_invalid_or_duplicate:{ordinal}")
        indexed[ordinal] = row
        decisions[str(row.get("decision"))] += 1

    records: list[dict[str, Any]] = []
    bindings: list[dict[str, Any]] = []
    identities: set[tuple[str, str]] = set()
    for ordinal in sorted(indexed):
        row = indexed[ordinal]
        if row.get("decision") != "candidate_accept":
            continue
        record = row.get("record")
        if not isinstance(record, dict):
            raise ValueError(f"first_pass_accept_record_missing:{ordinal}")
        validate_record(record)
        identity = (record["source_uuid"], record["camera_role"])
        if identity in identities:
            raise ValueError(f"duplicate_video_annotation:{identity}")
        identities.add(identity)
        if (
            row.get("source_uuid") != record["source_uuid"]
            or row.get("camera_role") != record["camera_role"]
            or row.get("video_version_id") != record["video_version_id"]
        ):
            raise ValueError(f"first_pass_record_identity_mismatch:{ordinal}")
        records.append(record)
        bindings.append(
            {
                "ordinal": ordinal,
                "source_uuid": record["source_uuid"],
                "camera_role": record["camera_role"],
                "video_version_id": record["video_version_id"],
                "record_digest": record["annotation_record_digest"],
            }
        )
    if len(records) != expected_accepts:
        raise RuntimeError(
            f"first_pass_accept_count_mismatch:{len(records)}:{expected_accepts}"
        )
    return records, bindings, decisions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-pass-prefix", required=True)
    parser.add_argument("--completion-version", required=True)
    parser.add_argument("--completion-sha256", required=True)
    parser.add_argument("--run-manifest-version", required=True)
    parser.add_argument("--run-manifest-sha256", required=True)
    parser.add_argument("--records-glob", required=True)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--output-audit", required=True, type=Path)
    args = parser.parse_args()
    for path in (args.output_manifest, args.output_audit):
        if path.exists():
            raise FileExistsError(f"refusing_to_overwrite:{path}")
    for value, field in (
        (args.completion_sha256, "completion_sha256"),
        (args.run_manifest_sha256, "run_manifest_sha256"),
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{field}_invalid")

    bucket, prefix = parse_s3_prefix(args.first_pass_prefix)
    s3 = boto3.client("s3", region_name=REGION)
    completion = get_exact_json(
        s3,
        bucket,
        f"{prefix}/complete.json",
        args.completion_version,
        args.completion_sha256,
    )
    run = get_exact_json(
        s3,
        bucket,
        f"{prefix}/run-manifest.json",
        args.run_manifest_version,
        args.run_manifest_sha256,
    )
    if completion.get("schema_version") != COMPLETION_SCHEMA:
        raise ValueError("first_pass_completion_schema_invalid")
    if run.get("schema_version") != RUN_SCHEMA:
        raise ValueError("first_pass_run_schema_invalid")
    if (
        int(completion.get("processed", -1)) != int(run.get("candidate_count", -2))
        or int(completion.get("candidate_accept", -1))
        + int(completion.get("reject", -1))
        != int(completion.get("processed", -2))
        or run.get("model_revision")
        != "66c370b74a18e7b1e871c97918f032ed3578dfef"
        or int(run.get("sample_count", -1)) != 32
        or not re.fullmatch(r"[0-9a-f]{64}", run.get("inference_prompt_sha256", ""))
    ):
        raise RuntimeError("first_pass_completion_run_binding_invalid")

    paths = sorted(glob.glob(args.records_glob))
    rows = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if len(rows) != int(completion["processed"]):
        raise RuntimeError(f"first_pass_local_record_count_mismatch:{len(rows)}")
    records, bindings, decisions = freeze_accepts(
        rows, int(completion["candidate_accept"])
    )
    if (
        decisions["candidate_accept"] != int(completion["candidate_accept"])
        or decisions["reject"] != int(completion["reject"])
    ):
        raise RuntimeError("first_pass_decision_recount_mismatch")

    manifest = seal_manifest(
        {
            "schema_version": SCHEMA_VERSION,
            "task": {
                "id": "Task_298",
                "name": "droid_language_conditioned_robot_task_completion",
            },
            "annotation_policy": {
                "prompt_policy": PROMPT_POLICY,
                "direction_coordinate_convention": DIRECTION_COORDINATE_CONVENTION,
                "model_id": MODEL_ID,
                "model_revision": run["model_revision"],
                "sampling_policy": (
                    "32_uniform_complete_span_frames_plus_edge_crops/v7"
                ),
                "inference_prompt_sha256": run["inference_prompt_sha256"],
                "review_policy": "complete_corpus_32b_structured_screen/v7",
                "reviewer_role": "screening_model",
            },
            "records": records,
        }
    )
    audit = {
        "schema_version": "task298-full-32b-screen-collection/1",
        "first_pass_completion_uri": (
            f"s3://{bucket}/{prefix}/complete.json"
            f"?versionId={args.completion_version}"
        ),
        "first_pass_completion_sha256": args.completion_sha256,
        "first_pass_run_manifest_uri": (
            f"s3://{bucket}/{prefix}/run-manifest.json"
            f"?versionId={args.run_manifest_version}"
        ),
        "first_pass_run_manifest_sha256": args.run_manifest_sha256,
        "screened_count": len(rows),
        "retained_count": len(records),
        "rejected_count": decisions["reject"],
        "retained_record_binding_digest": sha256_bytes(canonical_json(bindings)),
        "retained_record_bindings": bindings,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_bytes(json_bytes(manifest))
    load_annotations(args.output_manifest)
    args.output_audit.write_bytes(json_bytes(audit))
    print(
        json.dumps(
            {
                "status": "SEALED",
                "screened_count": len(rows),
                "retained_count": len(records),
                "rejected_count": decisions["reject"],
                "manifest_digest": manifest["manifest_digest"],
                "binding_digest": audit["retained_record_binding_digest"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
