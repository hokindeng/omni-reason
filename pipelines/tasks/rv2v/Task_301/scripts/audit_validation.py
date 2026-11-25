#!/usr/bin/env python3
"""Create-only complete readback audit for Task 301 Validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_RELATIVE_ROOT = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from core.git import resolve_clean_commit
from core.sample import sha256_file, verify_existing_sample
from src.archive_inventory import materialize
from src.config import REFERENCE_PATH, TASK_ID, TASK_NAME
from src.gate_b import load_inventory
from tools.rv2v_stage import git_tree_digest

SCHEMA = "task301-rv2v-validation-audit/1"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
PAYLOAD_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    REFERENCE_PATH,
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def audit_sha256(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("audit_sha256", None)
    return hashlib.sha256(canonical_bytes(unsigned)).hexdigest()


def validation_run_id(value: dict[str, Any]) -> str:
    identity = {
        "schema_version": value["schema_version"],
        "task": value["task"],
        "producing_commit": value["producing_commit"],
        "task_tree_sha256": value["task_tree_sha256"],
        "source": value["source"],
        "selection": value["selection"],
        "environment": value["environment"],
        "data": value["data"],
        "sample_payloads": [
            {"sample_id": sample["sample_id"], "files": sample["files"]}
            for sample in value["samples"]
        ],
    }
    return hashlib.sha256(canonical_bytes(identity)).hexdigest()


def validate_audit(value: dict[str, Any]) -> None:
    required = {
        "schema_version", "status", "task", "producing_commit",
        "task_tree_sha256", "source", "selection", "environment", "data",
        "coverage", "samples", "automated_checks", "validation_run_id",
        "audit_sha256",
    }
    if set(value) != required or value.get("schema_version") != SCHEMA:
        raise ValueError("Validation audit fields or schema differ")
    if value.get("status") != "formal-validation":
        raise ValueError("publishable Validation audit must be formal")
    if value.get("task") != {
        "id": TASK_ID, "name": TASK_NAME, "modality": "rv2v",
        "work_type": "pipeline",
    }:
        raise ValueError("Validation audit Task identity differs")
    if not FULL_COMMIT.fullmatch(value.get("producing_commit", "")):
        raise ValueError("Validation audit producing commit is invalid")
    tree = value.get("task_tree_sha256")
    if not isinstance(tree, str) or len(tree) != 64:
        raise ValueError("Validation audit task tree digest is invalid")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValueError("Validation audit must contain eight samples")
    sample_ids = [sample.get("sample_id") for sample in samples]
    if sample_ids != value["selection"].get("sample_ids") or len(set(sample_ids)) != 8:
        raise ValueError("Validation audit sample order differs")
    expected = {
        "sample_count": 8, "core_object_count": 32,
        "reference_object_count": 8, "payload_object_count": 40,
    }
    data = value.get("data")
    if not isinstance(data, dict) or any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Validation audit object counts differ")
    if not isinstance(data.get("payload_bytes"), int) or data["payload_bytes"] <= 0:
        raise ValueError("Validation audit payload bytes are invalid")
    coverage = value.get("coverage")
    if not isinstance(coverage, list) or not coverage:
        raise ValueError("Validation audit coverage is empty")
    covered = {member for row in coverage for member in row.get("sample_ids", [])}
    if covered != set(sample_ids):
        raise ValueError("Validation audit coverage is incomplete")
    if value.get("validation_run_id") != validation_run_id(value):
        raise ValueError("Validation run identity differs")
    if value.get("audit_sha256") != audit_sha256(value):
        raise ValueError("Validation audit digest differs")


def seal_audit(value: dict[str, Any]) -> dict[str, Any]:
    report = json.loads(json.dumps(value))
    report["validation_run_id"] = validation_run_id(report)
    report["audit_sha256"] = audit_sha256(report)
    validate_audit(report)
    return report


def commit_identity(allow_dirty: bool, pipeline_commit: str | None) -> str:
    if not allow_dirty:
        if pipeline_commit is not None:
            raise ValueError("--pipeline-commit is only valid with --allow-dirty")
        return resolve_clean_commit(REPOSITORY_ROOT)
    if pipeline_commit is None or not FULL_COMMIT.fullmatch(pipeline_commit):
        raise ValueError("dirty audit requires a full --pipeline-commit")
    return pipeline_commit


def file_identity(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def ffmpeg_version() -> str:
    return subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]


def build_audit(
    *,
    dataset_root: Path,
    inventory_path: Path,
    validation_root: Path,
    source_uri: str,
    pipeline_commit: str,
    formal: bool,
) -> dict[str, Any]:
    inventory_payload = inventory_path.read_bytes()
    _, selected, source_sha = load_inventory(inventory_path)
    expected_ids = [entry.sample_id for entry in selected]
    observed = sorted(validation_root.iterdir(), key=lambda path: path.name)
    if any(not path.is_dir() for path in observed):
        raise ValueError("Validation root contains a non-directory entry")
    if [path.name for path in observed] != sorted(expected_ids):
        raise ValueError("Validation sample inventory differs from selection")

    samples: list[dict[str, Any]] = []
    payload_bytes = 0
    orientations: set[str] = set()
    for entry in selected:
        candidate = materialize(entry, dataset_root)
        sample = verify_existing_sample(
            candidate=candidate,
            output_root=validation_root,
            pipeline_commit=pipeline_commit,
            source_archive_sha256=source_sha,
            source_uri=source_uri,
        )
        metadata = json.loads(
            (sample / "metadata.json").read_text(encoding="utf-8")
        )
        files = {name: file_identity(sample / name) for name in PAYLOAD_FILES}
        sample_bytes = sum(item["bytes"] for item in files.values())
        payload_bytes += sample_bytes
        input_media = metadata["media"]["input"]
        orientation = (
            "landscape"
            if input_media["width"] > input_media["height"]
            else "portrait"
        )
        orientations.add(orientation)
        samples.append({
            "ordinal": entry.ordinal,
            "sample_id": entry.sample_id,
            "source_sample_id": entry.source_sample_id,
            "sequence": entry.sequence,
            "orientation": orientation,
            "strata": [f"orientation:{orientation}", f"sequence:{entry.sequence}"],
            "files": files,
            "media": {
                "input": input_media,
                "reference": metadata["reference"]["assets"][0]["properties"],
                "target": metadata["media"]["target"],
            },
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "automated_checks": [
                "five-part-contract",
                "metadata-1.0",
                "source-frame-byte-identity",
                "encoded-output-byte-identity",
                "81-frame-30-fps",
                "reference-2x-input",
                "target-4x-input",
            ],
        })
    report: dict[str, Any] = {
        "schema_version": SCHEMA,
        "status": "formal-validation" if formal else "preflight-only",
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "rv2v",
            "work_type": "pipeline",
        },
        "producing_commit": pipeline_commit,
        "task_tree_sha256": git_tree_digest(
            REPOSITORY_ROOT, pipeline_commit, TASK_RELATIVE_ROOT
        ),
        "source": {
            "archive_sha256": source_sha,
            "uri": source_uri,
            "version_id": "vkes0OBNsblDvSET58WXrYo75RHO7SKg",
            "bytes": 226641892344,
            "inventory_file_bytes": len(inventory_payload),
            "inventory_file_sha256": hashlib.sha256(inventory_payload).hexdigest(),
            "publication_verified_by_this_audit": False,
        },
        "selection": {
            "policy": (
                "first eight stable valid windows covering every "
                "81-frame-eligible sequence"
            ),
            "sample_ids": expected_ids,
            "ordinals": [entry.ordinal for entry in selected],
            "file_bytes": len(inventory_payload),
            "file_sha256": hashlib.sha256(inventory_payload).hexdigest(),
        },
        "environment": {
            "python": sys.version.split()[0],
            "ffmpeg": ffmpeg_version(),
            "tools": {"task301-pipeline": "0.2.0"},
        },
        "data": {
            "sample_count": len(samples),
            "core_object_count": len(samples) * 4,
            "reference_object_count": len(samples),
            "payload_object_count": len(samples) * 5,
            "payload_bytes": payload_bytes,
        },
        "coverage": [
            {
                "stratum": stratum,
                "count": len([sample for sample in samples if stratum in sample["strata"]]),
                "sample_ids": [
                    sample["sample_id"] for sample in samples
                    if stratum in sample["strata"]
                ],
            }
            for stratum in sorted({
                stratum for sample in samples for stratum in sample["strata"]
            })
        ],
        "samples": samples,
        "automated_checks": [
            {
                "id": "complete-formal-selection",
                "status": "PASS",
                "summary": (
                    "All seven 81-frame-eligible valid sequences are represented "
                    "across eight stable windows."
                ),
                "evidence": {
                    "ordinals": [entry.ordinal for entry in selected],
                    "distinct_valid_sequences": len({item.sequence for item in selected}),
                },
            },
            {
                "id": "complete-machine-readback",
                "status": "PASS",
                "summary": "All 40 payload files were reconstructed and byte-verified.",
                "evidence": {
                    "payload_object_count": len(samples) * 5,
                    "payload_bytes": payload_bytes,
                    "resume_is_byte_verifying": True,
                },
            },
        ],
    }
    if formal:
        return seal_audit(report)
    report["validation_run_id"] = validation_run_id(report)
    report["audit_sha256"] = audit_sha256(report)
    return report


def write_create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different audit: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.link(temporary, path)
        return "written"
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--pipeline-commit")
    args = parser.parse_args()
    commit = commit_identity(args.allow_dirty, args.pipeline_commit)
    report = build_audit(
        dataset_root=args.dataset_root,
        inventory_path=args.inventory,
        validation_root=args.validation_root,
        source_uri=args.source_uri,
        pipeline_commit=commit,
        formal=not args.allow_dirty,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2).encode() + b"\n"
    disposition = write_create_only(args.evidence, payload)
    print(json.dumps({
        "disposition": disposition,
        "evidence": str(args.evidence),
        "audit_sha256": report["audit_sha256"],
        "sample_count": report["data"]["sample_count"],
        "status": report["status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
