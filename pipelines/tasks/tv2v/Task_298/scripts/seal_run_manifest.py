#!/usr/bin/env python3
"""Seal a Task 298 Workflow 3.5 Generation Run Manifest from audited artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.inventory import load_candidate_inventory  # noqa: E402
from tools.tv2v_stage import (  # noqa: E402
    generation_run_id,
    git_tree_digest,
    record_digest,
    validate_generation_run_manifest,
)


WORKFLOW = "engineering-workflow/3.5.0"
TASK_ID = "Task_298"
TASK_NAME = "droid_language_conditioned_robot_task_completion"
TASK = f"{TASK_ID}_{TASK_NAME}"
TASK_ROOT = f"pipelines/not_ready/{TASK}_data-pipeline"
FINAL_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{TASK}/"
VERSIONED_URI = re.compile(r"s3://[^?]+\?versionId=.+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def repository_relative(path: Path, commit: str, field: str) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(REPOSITORY_ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"{field} must be inside the repository") from error
    committed = subprocess.run(
        ["git", "show", f"{commit}:{relative}"],
        cwd=REPOSITORY_ROOT,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    if resolved.read_bytes() != committed:
        raise ValueError(f"{field} differs from the exact producing commit")
    return relative


def load_ordinals(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        values = [item["ordinal"] for item in payload["samples"]]
    elif isinstance(payload, dict) and isinstance(
        payload.get("retained_record_bindings"), list
    ):
        values = [item["ordinal"] for item in payload["retained_record_bindings"]]
    else:
        raise ValueError("ordinal_manifest_invalid")
    ordinals = [int(value) for value in values]
    if not ordinals or len(ordinals) != len(set(ordinals)) or any(value < 0 for value in ordinals):
        raise ValueError("ordinal_manifest_invalid")
    return ordinals


def validate_annotation_scope(
    stage: str,
    ordinals_path: Path,
    annotation: dict[str, Any],
    ordinals: list[int],
    candidates: dict[int, Any] | None = None,
) -> None:
    records = annotation.get("records")
    policy = annotation.get("annotation_policy", {})
    if annotation.get("schema_version") != "task298-video-annotations/3" or not isinstance(
        records, list
    ):
        raise ValueError("annotation_manifest_schema_invalid")
    by_digest = {record.get("annotation_record_digest"): record for record in records}
    if None in by_digest or len(by_digest) != len(records):
        raise ValueError("annotation_manifest_record_digest_inventory_invalid")
    payload = json.loads(ordinals_path.read_text(encoding="utf-8"))
    if stage == "gate-b":
        if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
            raise ValueError("gate_b_selection_manifest_required")
        samples = payload["samples"]
        if [int(sample["ordinal"]) for sample in samples] != ordinals:
            raise ValueError("gate_b_selection_ordinal_order_invalid")
        for sample in samples:
            record = by_digest.get(sample.get("record_digest"))
            if record is None:
                raise ValueError("gate_b_selection_record_not_in_annotation_manifest")
            if (
                sample.get("source_uuid") != record.get("source_uuid")
                or sample.get("camera_role") != record.get("camera_role")
            ):
                raise ValueError("gate_b_selection_record_identity_mismatch")
            if candidates is not None:
                candidate = candidates.get(int(sample["ordinal"]))
                if (
                    candidate is None
                    or candidate.source_uuid != record.get("source_uuid")
                    or candidate.camera_role != record.get("camera_role")
                ):
                    raise ValueError("gate_b_candidate_annotation_identity_mismatch")
    else:
        if not isinstance(payload, dict) or not isinstance(
            payload.get("retained_record_bindings"), list
        ):
            raise ValueError("gate_c_retained_record_audit_required")
        bindings = payload["retained_record_bindings"]
        if len(bindings) != len(records) or [
            int(binding["ordinal"]) for binding in bindings
        ] != ordinals:
            raise ValueError("gate_c_annotation_scope_count_or_order_invalid")
        if {binding.get("record_digest") for binding in bindings} != set(by_digest):
            raise ValueError("gate_c_annotation_scope_digest_inventory_invalid")
        if candidates is not None:
            for binding in bindings:
                ordinal = int(binding["ordinal"])
                record = by_digest.get(binding.get("record_digest"))
                candidate = candidates.get(ordinal)
                if (
                    record is None
                    or candidate is None
                    or candidate.source_uuid != record.get("source_uuid")
                    or candidate.camera_role != record.get("camera_role")
                ):
                    raise ValueError("gate_c_candidate_annotation_identity_mismatch")


def require_versioned_uri(value: str, field: str) -> None:
    if not VERSIONED_URI.fullmatch(value):
        raise ValueError(f"{field} must be an exact versioned S3 URI")


def build_config(
    stage: str,
    ordinal_rel: str,
    ordinal_sha256: str,
    ordinal_count: int,
    annotation_rel: str,
    annotation_sha256: str,
    annotation: dict[str, Any],
    candidate_inventory_rel: str,
    candidate_inventory_sha256: str,
    candidate_inventory_digest: str,
    candidate_count: int,
) -> dict[str, Any]:
    placeholder = (
        "${TV2V_VALIDATION_OUTPUT}" if stage == "gate-b" else "${TV2V_FINAL_OUTPUT}"
    )
    return {
        "workflow": WORKFLOW,
        "stage": stage,
        "formal": True,
        "selection": {
            "ordinal_manifest": ordinal_rel,
            "ordinal_manifest_sha256": ordinal_sha256,
            "count": ordinal_count,
            "order": "frozen ordinal manifest order",
        },
        "annotation": {
            "manifest": annotation_rel,
            "manifest_sha256": annotation_sha256,
            "manifest_digest": annotation["manifest_digest"],
            "schema_version": annotation["schema_version"],
        },
        "candidate_inventory": {
            "manifest": candidate_inventory_rel,
            "manifest_sha256": candidate_inventory_sha256,
            "inventory_digest": candidate_inventory_digest,
            "count": candidate_count,
        },
        "sample_contract": {
            "files": [
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
            ],
            "metadata_schema": "1.2",
            "input_frames": 60,
            "target_minimum_frames": 120,
            "timeline": "contiguous same-camera source split at decoded frame 60",
        },
        "execution": {
            "output_dir": placeholder,
            "cache_dir": "${TV2V_RAW_CACHE}",
            "resume_validation": True,
            "no_overwrite": True,
        },
    }


def build_identity(
    stage: str,
    pipeline_commit: str,
    ordinal_rel: str,
    annotation_rel: str,
    candidate_inventory_rel: str,
    dependency_lock: Path,
    source_inventory: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    placeholder = (
        "${TV2V_VALIDATION_OUTPUT}" if stage == "gate-b" else "${TV2V_FINAL_OUTPUT}"
    )
    entrypoint = f"{TASK_ROOT}/scripts/generate.py"
    arguments = [
        "--ordinals-json",
        ordinal_rel,
        "--output-root",
        placeholder,
        "--cache-root",
        "${TV2V_RAW_CACHE}",
        "--annotation-manifest",
        annotation_rel,
        "--candidate-inventory",
        candidate_inventory_rel,
    ]
    return {
        "code_commit": pipeline_commit,
        "task_tree_sha256": git_tree_digest(
            REPOSITORY_ROOT, pipeline_commit, [TASK_ROOT]
        ),
        "dependency_lock_sha256": sha256_file(dependency_lock),
        "container_image_digest": None,
        "source_inventory_sha256": sha256_file(source_inventory),
        "entrypoint": entrypoint,
        "arguments": arguments,
        "config_sha256": hashlib.sha256(canonical_json(config)).hexdigest(),
        "seed": None,
        "order": "frozen ordinal manifest order",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("gate-b", "gate-c"), required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--ordinals-json", required=True, type=Path)
    parser.add_argument("--annotation-manifest", required=True, type=Path)
    parser.add_argument("--candidate-inventory", required=True, type=Path)
    parser.add_argument("--dependency-lock", default=ROOT / "requirements.lock.txt", type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--source-inventory-uri", required=True)
    parser.add_argument("--output-inventory", required=True, type=Path)
    parser.add_argument("--output-inventory-uri", required=True)
    parser.add_argument("--reproducibility-audit", required=True, type=Path)
    parser.add_argument("--reproducibility-audit-uri", required=True)
    parser.add_argument("--environment-json", required=True, type=Path)
    parser.add_argument("--identity-record", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--created-at-utc")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite run manifest: {args.output}")
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("pipeline_commit_invalid")
    if resolve_clean_commit(REPOSITORY_ROOT) != args.pipeline_commit:
        raise RuntimeError("live clean checkout differs from pipeline_commit")
    for uri, field in (
        (args.source_inventory_uri, "source_inventory_uri"),
        (args.output_inventory_uri, "output_inventory_uri"),
        (args.reproducibility_audit_uri, "reproducibility_audit_uri"),
    ):
        require_versioned_uri(uri, field)

    ordinal_rel = repository_relative(args.ordinals_json, args.pipeline_commit, "ordinals_json")
    annotation_rel = repository_relative(
        args.annotation_manifest, args.pipeline_commit, "annotation_manifest"
    )
    candidate_inventory_rel = repository_relative(
        args.candidate_inventory, args.pipeline_commit, "candidate_inventory"
    )
    lock_rel = repository_relative(args.dependency_lock, args.pipeline_commit, "dependency_lock")
    ordinals = load_ordinals(args.ordinals_json)
    candidates = load_candidate_inventory(args.candidate_inventory)
    candidate_inventory_value = json.loads(
        args.candidate_inventory.read_text(encoding="utf-8")
    )
    annotation = json.loads(args.annotation_manifest.read_text(encoding="utf-8"))
    source_inventory = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    output_inventory = json.loads(args.output_inventory.read_text(encoding="utf-8"))
    reproducibility = json.loads(args.reproducibility_audit.read_text(encoding="utf-8"))
    environment = json.loads(args.environment_json.read_text(encoding="utf-8"))
    validate_annotation_scope(
        args.stage, args.ordinals_json, annotation, ordinals, candidates
    )
    if list(candidates) != ordinals:
        raise ValueError("candidate_inventory_order_differs_from_ordinals")
    if (
        source_inventory.get("schema") != "tv2v-source-inventory/1"
        or source_inventory.get("task_id") != TASK_ID
        or source_inventory.get("pipeline_commit") != args.pipeline_commit
        or int(source_inventory.get("object_count", 0)) < 1
        or int(source_inventory.get("payload_bytes", 0)) < 1
    ):
        raise ValueError("source_inventory_invalid")
    if (
        output_inventory.get("schema") != "tv2v-output-inventory/1"
        or output_inventory.get("task_id") != TASK_ID
        or output_inventory.get("pipeline_commit") != args.pipeline_commit
        or output_inventory.get("sample_count") != len(ordinals)
        or output_inventory.get("payload_object_count") != 4 * len(ordinals)
        or int(output_inventory.get("payload_bytes", 0)) < 1
    ):
        raise ValueError("output_inventory_invalid")
    if (
        reproducibility.get("status") != "PASS"
        or reproducibility.get("pipeline_commit") != args.pipeline_commit
        or reproducibility.get("sample_count") != len(ordinals)
        or reproducibility.get("payload_object_count") != 4 * len(ordinals)
        or reproducibility.get("resume_skipped") != len(ordinals)
        or reproducibility.get("no_overwrite_verified") is not True
        or reproducibility.get("clean_checkout_verified") is not True
        or reproducibility.get("equivalence")
        not in {"byte-identical", "decoded-frame-identical"}
    ):
        raise ValueError("reproducibility_audit_invalid")
    if set(environment) != {"python", "ffmpeg", "tools"} or not environment["tools"]:
        raise ValueError("environment_json_invalid")

    config = build_config(
        args.stage,
        ordinal_rel,
        sha256_file(args.ordinals_json),
        len(ordinals),
        annotation_rel,
        sha256_file(args.annotation_manifest),
        annotation,
        candidate_inventory_rel,
        sha256_file(args.candidate_inventory),
        candidate_inventory_value["inventory_digest"],
        len(candidates),
    )
    identity = build_identity(
        args.stage,
        args.pipeline_commit,
        ordinal_rel,
        annotation_rel,
        candidate_inventory_rel,
        args.dependency_lock,
        args.source_inventory,
        config,
    )
    identity_record = json.loads(args.identity_record.read_text(encoding="utf-8"))
    if identity_record != {
        "identity": identity,
        "config": config,
        "generation_run_id": generation_run_id({"identity": identity}),
    }:
        raise ValueError("identity_record_differs_from_recomputed_identity")
    entrypoint = identity["entrypoint"]
    arguments = identity["arguments"]
    draft = {
        "schema_version": "tv2v-generation-run-manifest/1",
        "workflow": WORKFLOW,
        "run_scope": "validation" if args.stage == "gate-b" else "full",
        "work_type": "pipeline",
        "task": {"id": TASK_ID, "name": TASK_NAME, "root": TASK_ROOT},
        "identity": identity,
        "environment": environment,
        "sources": {
            "inventory_uri": args.source_inventory_uri,
            "inventory_sha256": identity["source_inventory_sha256"],
            "object_count": source_inventory["object_count"],
            "total_bytes": source_inventory["payload_bytes"],
            "versioned": True,
        },
        "invocation": {
            "command": " ".join(["python3", entrypoint, *arguments]),
            "config": config,
            "credentials_mode": "environment",
        },
        "outputs": {
            "s3_prefix": args.output_prefix,
            "sample_count": output_inventory["sample_count"],
            "payload_object_count": output_inventory["payload_object_count"],
            "payload_bytes": output_inventory["payload_bytes"],
            "inventory_uri": args.output_inventory_uri,
            "inventory_sha256": sha256_file(args.output_inventory),
        },
        "reproducibility": {
            "resume_verified": True,
            "no_overwrite_verified": True,
            "clean_checkout_verified": True,
            "equivalence": reproducibility["equivalence"],
            "audit_uri": args.reproducibility_audit_uri,
            "audit_sha256": sha256_file(args.reproducibility_audit),
        },
        "created_at_utc": args.created_at_utc
        or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    run_id = generation_run_id(draft)
    expected_prefix = (
        f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK}/runs/{run_id}/gate-b/"
        if args.stage == "gate-b"
        else FINAL_PREFIX
    )
    if args.output_prefix != expected_prefix:
        raise ValueError(f"output_prefix_differs_from_run_identity:{expected_prefix}")
    if reproducibility.get("generation_run_id") != run_id:
        raise ValueError("reproducibility_run_id_invalid")
    draft["generation_run_id"] = run_id
    draft["manifest_digest"] = record_digest(draft, "manifest_digest")
    validate_generation_run_manifest(draft)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "SEALED",
                "generation_run_id": run_id,
                "manifest_digest": draft["manifest_digest"],
                "dependency_lock": lock_rel,
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
