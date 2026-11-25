#!/usr/bin/env python3
"""Audit and create-only publish one Task 311 Gate B Validation payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_ROOT_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline import NExTQASource, PipelineConfig, Task311Pipeline  # noqa: E402
from src.pipeline.composite_raw import canonical_bytes, load_inventory  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_SAMPLE_FILES,
    PIPELINE_VERSION,
    VALIDATION_S3_PREFIX,
)
from src.pipeline.publication import (  # noqa: E402
    publish_file_create_only,
    reconcile_prefix,
    s3_client,
)
from src.pipeline.source_screening import load_source_screening  # noqa: E402

HEX_40 = re.compile(r"[0-9a-f]{40}")
HEX_64 = re.compile(r"[0-9a-f]{64}")


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(
            sorted(int(item.strip()) for item in value.split(",") if item.strip())
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "indices must be comma-separated integers"
        ) from error
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("indices must be unique and non-negative")
    return result


def write_same_or_fail(path: Path, value: dict[str, Any]) -> None:
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def git_bytes(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
    ).stdout


def task_tree_sha256(commit: str) -> str:
    records: list[dict[str, str]] = []
    for raw in git_bytes(
        "ls-tree",
        "-r",
        "--full-tree",
        "-z",
        commit,
        "--",
        TASK_ROOT_RELATIVE,
    ).split(b"\0"):
        if not raw:
            continue
        header, path = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path.decode("utf-8"),
            }
        )
    if not records:
        raise ValueError("Task 311 tree is empty at the producing commit")
    return hashlib.sha256(canonical_bytes(records)).hexdigest()


def generation_identity(
    *,
    commit: str,
    raw_inventory: dict[str, Any],
    screening_sha256: str,
    audit: dict[str, Any],
    sample_indices: tuple[int, ...],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    sample_ids = [row["sample_id"] for row in audit["rows"]]
    selected = ",".join(str(index) for index in sample_indices)
    generation_config = {
        "schema": "task311-gate-b-generation-config/1",
        "pipeline_version": PIPELINE_VERSION,
        "task_config_sha256": hashlib.sha256(
            git_bytes(
                "show",
                f"{commit}:{TASK_ROOT_RELATIVE}/config/2026-08-22_task-config.json",
            )
        ).hexdigest(),
        "raw_inventory_sha256": raw_inventory["inventory_sha256"],
        "source_screening_sha256": screening_sha256,
        "source_candidate_inventory_sha256": audit["source_inventory_sha256"],
        "local_audit_sha256": audit["audit_sha256"],
        "payload_inventory_sha256": audit["inventory_sha256"],
        "sample_indices": list(sample_indices),
        "sample_ids": sample_ids,
    }
    identity = {
        "code_commit": commit,
        "task_tree_sha256": task_tree_sha256(commit),
        "dependency_lock_sha256": hashlib.sha256(
            git_bytes(
                "show",
                f"{commit}:{TASK_ROOT_RELATIVE}/requirements.lock.txt",
            )
        ).hexdigest(),
        "container_image_digest": None,
        "source_inventory_sha256": raw_inventory["inventory_sha256"],
        "entrypoint": f"{TASK_ROOT_RELATIVE}/scripts/generate.py",
        "arguments": [
            "--dataset-root",
            "${MATERIALIZED_RAW}",
            "--output-root",
            "${VALIDATION_OUTPUT}",
            "--sample-indices",
            selected,
            "--raw-inventory",
            "${RAW_INVENTORY}",
            "--source-screening",
            "${SOURCE_SCREENING}",
            "--ffmpeg",
            "${FFMPEG}",
            "--ffprobe",
            "${FFPROBE}",
            "--formal",
        ],
        "config_sha256": hashlib.sha256(
            canonical_bytes(generation_config)
        ).hexdigest(),
        "seed": None,
        "order": (
            "Frozen Task 311 risk-stratified Gate B candidate ordinals: "
            f"{selected}"
        ),
    }
    generation_run_id = hashlib.sha256(canonical_bytes(identity)).hexdigest()
    return identity, generation_config, generation_run_id


def validation_run_prefix(generation_run_id: str) -> str:
    if not HEX_64.fullmatch(generation_run_id):
        raise ValueError("generation run ID must be a lowercase SHA-256")
    return (
        f"{VALIDATION_S3_PREFIX.rstrip('/')}/runs/"
        f"{generation_run_id}/gate-b/"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sample-indices", type=parse_indices, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--source-screening", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--generation-run-id")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if not HEX_40.fullmatch(args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("Clean checkout differs from --expected-commit")
    raw_inventory_path = args.raw_inventory.resolve()
    screening_path = args.source_screening.resolve()
    raw_inventory = load_inventory(raw_inventory_path)
    screening = load_source_screening(
        screening_path,
        raw_inventory=raw_inventory,
    )
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        raw_inventory_path=raw_inventory_path,
        source_screening_path=screening_path,
        formal=True,
        require_official_counts=True,
    )
    source = NExTQASource(
        config.dataset_root,
        require_official_counts=True,
        require_media=False,
        source_screening=screening,
    )
    pipeline = Task311Pipeline(config, source)
    selected = pipeline.select(
        pipeline.candidates(),
        sample_indices=args.sample_indices,
    )
    audit = pipeline.audit_outputs(selected)
    identity, generation_config, generation_run_id = generation_identity(
        commit=commit,
        raw_inventory=raw_inventory,
        screening_sha256=screening.screening_sha256,
        audit=audit,
        sample_indices=args.sample_indices,
    )
    if (
        args.generation_run_id is not None
        and args.generation_run_id != generation_run_id
    ):
        raise ValueError("--generation-run-id differs from the exact run identity")
    if args.apply and args.generation_run_id is None:
        parser.error("--apply requires the exact planned --generation-run-id")
    run_prefix = validation_run_prefix(generation_run_id)
    payload_prefix = f"{run_prefix}payload/"
    plan = {
        "schema": "task311-gate-b-validation-publication-plan/1",
        "status": "PLAN_ONLY" if not args.apply else "APPLYING",
        "generation_run_id": generation_run_id,
        "s3_prefix": run_prefix,
        "payload_s3_prefix": payload_prefix,
        "sample_count": len(selected),
        "object_count": len(selected) * len(EXPECTED_SAMPLE_FILES),
        "generation_identity": identity,
        "generation_config": generation_config,
    }
    if not args.apply:
        print(json.dumps(plan, sort_keys=True))
        return 0

    client = s3_client(args.aws_profile, args.region)
    records: list[dict[str, Any]] = []
    created = skipped = 0
    for candidate in selected:
        sample = config.output_root / candidate.sample_id
        if {path.name for path in sample.iterdir()} != EXPECTED_SAMPLE_FILES:
            raise ValueError(f"Validation sample package differs: {sample}")
        for name in sorted(EXPECTED_SAMPLE_FILES):
            record = publish_file_create_only(
                client,
                path=sample / name,
                prefix=payload_prefix,
                sample_id=candidate.sample_id,
                pipeline_commit=commit,
                execution_id=generation_run_id,
                stage="Validation",
            )
            created += int(record["status"] == "CREATED")
            skipped += int(record["status"] == "SKIPPED_EXACT")
            records.append(
                {key: value for key, value in record.items() if key != "status"}
            )
    records.sort(key=lambda item: item["key"])
    reconciliation = reconcile_prefix(
        client,
        prefix=payload_prefix,
        records=records,
        stage="Validation",
    )
    report: dict[str, Any] = {
        "schema": "task311-gate-b-validation-publication/1",
        "status": "PASS",
        "generation_run_id": generation_run_id,
        "s3_prefix": run_prefix,
        "payload_s3_prefix": payload_prefix,
        "pipeline_commit": commit,
        "generation_identity": identity,
        "generation_config": generation_config,
        "local_audit": audit,
        "sample_count": len(selected),
        "object_count": len(records),
        "bytes": sum(record["bytes"] for record in records),
        "reconciliation": reconciliation,
        "objects": records,
    }
    report["publication_sha256"] = hashlib.sha256(canonical_bytes(report)).hexdigest()
    write_same_or_fail(args.report.resolve(), report)
    print(
        json.dumps(
            {
                "status": "PASS",
                "generation_run_id": generation_run_id,
                "s3_prefix": run_prefix,
                "payload_s3_prefix": payload_prefix,
                "sample_count": len(selected),
                "object_count": len(records),
                "created_this_run": created,
                "skipped_exact_this_run": skipped,
                "publication_sha256": report["publication_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
