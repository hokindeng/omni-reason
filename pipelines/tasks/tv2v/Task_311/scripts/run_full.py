#!/usr/bin/env python3
"""Generate, audit, publish, receipt, and evict exact merged-code Task 311 Full."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline import NExTQASource, PipelineConfig, Task311Pipeline  # noqa: E402
from src.pipeline.composite_raw import (  # noqa: E402
    CompositeRawReader,
    canonical_bytes,
    load_inventory,
    materialize_object,
)
from src.pipeline.config import EXPECTED_SAMPLE_FILES  # noqa: E402
from src.pipeline.full import (  # noqa: E402
    FULL_RECEIPT_SCHEMA,
    group_candidates,
    receipt_path,
    seal_receipt,
    validate_empty_preflight,
    validate_full_plan,
    validate_receipt,
    write_json_same_or_fail,
)
from src.pipeline.publication import (  # noqa: E402
    assert_prefix_empty,
    prefix_state,
    publish_file_create_only,
    reconcile_prefix,
    s3_client,
    verify_object_version,
)
from src.pipeline.source import Candidate, sha256_file  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402

ANNOTATION_PATHS = (
    "annotations/NExT-OE/train.csv",
    "annotations/NExT-OE/val.csv",
    "annotations/NExT-OE/test.csv",
    "annotations/NExT-QA/map_vid_vidorID.json",
)


def materialize_annotations(
    client: Any,
    *,
    raw_inventory: dict[str, Any],
    dataset_root: Path,
) -> None:
    objects = {item["relative_key"]: item for item in raw_inventory["objects"]}
    for relative in ANNOTATION_PATHS:
        record = objects.get(relative)
        if record is None:
            raise ValueError(f"Raw inventory lacks annotation: {relative}")
        materialize_object(client, record, dataset_root / relative)
    (dataset_root / "NExTVideo").mkdir(parents=True, exist_ok=True)


def expected_final_keys(
    *,
    prefix: str,
    candidates: Sequence[Candidate],
) -> set[str]:
    from src.pipeline.composite_raw import parse_s3_uri

    _, root_key = parse_s3_uri(prefix.rstrip("/") + "/")
    return {
        f"{root_key.rstrip('/')}/{candidate.sample_id}/{name}"
        for candidate in candidates
        for name in EXPECTED_SAMPLE_FILES
    }


def validate_resumable_prefix_state(
    client: Any,
    *,
    prefix: str,
    expected_keys: set[str],
) -> dict[str, Any]:
    state = prefix_state(client, prefix)
    by_key: dict[str, list[dict[str, Any]]] = {}
    for item in state["versions"]:
        by_key.setdefault(item["key"], []).append(item)
    if (
        not set(by_key).issubset(expected_keys)
        or any(len(items) != 1 for items in by_key.values())
        or any(not items[0]["is_latest"] for items in by_key.values())
        or state["delete_markers"]
        or state["multipart_uploads"]
    ):
        raise ValueError(
            "Canonical Final contains an unexpected version, delete marker, or upload"
        )
    return {
        "status": "PASS_EMPTY_OR_EXACT_RESUME_SUBSET",
        "current_object_count": len(by_key),
        "expected_object_count": len(expected_keys),
    }


def clean_verified_sample(sample: Path, audit_row: dict[str, Any]) -> None:
    if not sample.exists():
        return
    if not sample.is_dir() or {path.name for path in sample.iterdir()} != (
        EXPECTED_SAMPLE_FILES
    ):
        raise FileExistsError(f"Refusing to evict malformed local sample: {sample}")
    for name, facts in audit_row["files"].items():
        path = sample / name
        if (
            path.stat().st_size != facts["bytes"]
            or sha256_file(path) != facts["sha256"]
        ):
            raise FileExistsError(f"Refusing to evict changed local sample: {path}")
    shutil.rmtree(sample)


def clean_verified_video(path: Path, raw_record: dict[str, Any]) -> None:
    if not path.exists():
        return
    if (
        not path.is_file()
        or path.stat().st_size != int(raw_record["bytes"])
        or sha256_file(path) != raw_record["sha256"]
    ):
        raise FileExistsError(f"Refusing to evict changed source cache: {path}")
    path.unlink()


def verify_receipt_remote(
    client: Any,
    *,
    receipt: dict[str, Any],
) -> None:
    for record in receipt["objects"]:
        verify_object_version(
            client,
            record=record,
            stage="Final",
            full_readback=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--source-screening", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--empty-preflight", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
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
    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    client = s3_client(args.aws_profile, args.region)
    materialize_annotations(
        client,
        raw_inventory=raw_inventory,
        dataset_root=dataset_root,
    )
    source = NExTQASource(
        dataset_root,
        require_official_counts=True,
        require_media=False,
        source_screening=screening,
    )
    plan = validate_full_plan(
        json.loads(args.plan.resolve().read_text(encoding="utf-8")),
        repository_root=REPOSITORY_ROOT,
        commit=commit,
        raw_inventory=raw_inventory,
        screening=screening,
        source=source,
    )
    preflight = validate_empty_preflight(
        json.loads(args.empty_preflight.resolve().read_text(encoding="utf-8")),
        plan=plan,
    )
    if not args.apply:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY",
                    "execution_id": plan["execution_id"],
                    "sample_count": plan["sample_count"],
                    "video_group_count": plan["video_group_count"],
                    "final_prefix": plan["final_prefix"],
                },
                sort_keys=True,
            )
        )
        return 0

    candidates = source.candidates()
    groups = group_candidates(candidates)
    raw_by_member = {item["logical_member"]: item for item in raw_inventory["videos"]}
    expected_keys = expected_final_keys(
        prefix=plan["final_prefix"],
        candidates=candidates,
    )
    execution_binding = {
        "schema": "task311-full-checkpoint-identity/1",
        "execution_id": plan["execution_id"],
        "pipeline_commit": commit,
        "full_plan_sha256": hashlib.sha256(canonical_bytes(plan)).hexdigest(),
        "empty_preflight_sha256": preflight["preflight_sha256"],
    }
    execution_path = checkpoint_dir / "_EXECUTION.json"
    if execution_path.exists():
        if json.loads(execution_path.read_text(encoding="utf-8")) != execution_binding:
            raise ValueError("Full checkpoint execution identity differs")
        validate_resumable_prefix_state(
            client,
            prefix=plan["final_prefix"],
            expected_keys=expected_keys,
        )
    else:
        assert_prefix_empty(client, plan["final_prefix"])
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise ValueError("New Full checkpoint directory is not empty")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        write_json_same_or_fail(execution_path, execution_binding)
    config = PipelineConfig(
        dataset_root=dataset_root,
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        raw_inventory_path=raw_inventory_path,
        source_screening_path=screening_path,
        formal=True,
        require_official_counts=True,
    )
    pipeline = Task311Pipeline(config, source)
    completed_now = resumed_exact = 0
    with CompositeRawReader(client, raw_inventory) as raw:
        for position, group in enumerate(groups, start=1):
            path = receipt_path(checkpoint_dir, group)
            raw_record = raw_by_member[group[0].source_member]
            if path.exists():
                receipt = validate_receipt(
                    json.loads(path.read_text(encoding="utf-8")),
                    execution_id=plan["execution_id"],
                    commit=commit,
                    group=group,
                )
                verify_receipt_remote(client, receipt=receipt)
                audit_rows = {
                    row["sample_id"]: row for row in receipt["local_audit"]["rows"]
                }
                for candidate in group:
                    clean_verified_sample(
                        output_root / candidate.sample_id,
                        audit_rows[candidate.sample_id],
                    )
                clean_verified_video(group[0].video_path, raw_record)
                resumed_exact += len(group)
                print(
                    f"FULL_SKIPPED_EXACT\t{position}/{len(groups)}\t"
                    f"{group[0].video_id}\t{len(group)}",
                    flush=True,
                )
                continue

            raw.materialize_video(raw_record, group[0].video_path)
            generation_results = pipeline.generate(group)
            local_audit = pipeline.audit_outputs(
                group,
                validated_results=generation_results,
            )
            objects: list[dict[str, Any]] = []
            for candidate in group:
                sample = output_root / candidate.sample_id
                for name in sorted(EXPECTED_SAMPLE_FILES):
                    record = publish_file_create_only(
                        client,
                        path=sample / name,
                        prefix=plan["final_prefix"],
                        sample_id=candidate.sample_id,
                        pipeline_commit=commit,
                        execution_id=plan["execution_id"],
                        stage="Final",
                    )
                    objects.append(
                        {key: value for key, value in record.items() if key != "status"}
                    )
            objects.sort(key=lambda item: item["key"])
            receipt = seal_receipt(
                {
                    "schema": FULL_RECEIPT_SCHEMA,
                    "status": "PASS",
                    "execution_id": plan["execution_id"],
                    "pipeline_commit": commit,
                    "split": group[0].split,
                    "video_id": group[0].video_id,
                    "source_member": group[0].source_member,
                    "raw_sha256": raw_record["sha256"],
                    "sample_ids": [candidate.sample_id for candidate in group],
                    "sample_count": len(group),
                    "object_count": len(objects),
                    "bytes": sum(item["bytes"] for item in objects),
                    "local_audit": local_audit,
                    "objects": objects,
                }
            )
            write_json_same_or_fail(path, receipt)
            audit_rows = {row["sample_id"]: row for row in local_audit["rows"]}
            for candidate in group:
                clean_verified_sample(
                    output_root / candidate.sample_id,
                    audit_rows[candidate.sample_id],
                )
            clean_verified_video(group[0].video_path, raw_record)
            completed_now += len(group)
            print(
                f"FULL_CREATED\t{position}/{len(groups)}\t"
                f"{group[0].video_id}\t{len(group)}",
                flush=True,
            )

    receipt_files = [receipt_path(checkpoint_dir, group) for group in groups]
    allowed_checkpoint_files = {path.name for path in receipt_files} | {
        "_EXECUTION.json"
    }
    actual_checkpoint_files = {path.name for path in checkpoint_dir.iterdir()}
    if actual_checkpoint_files != allowed_checkpoint_files:
        raise ValueError("Full checkpoint directory contains an unexpected entry")
    receipts = [
        validate_receipt(
            json.loads(path.read_text(encoding="utf-8")),
            execution_id=plan["execution_id"],
            commit=commit,
            group=group,
        )
        for path, group in zip(receipt_files, groups)
    ]
    objects = sorted(
        (item for receipt in receipts for item in receipt["objects"]),
        key=lambda item: item["key"],
    )
    if (
        len(objects) != plan["object_count"]
        or {item["key"] for item in objects} != expected_keys
    ):
        raise ValueError("Full receipt object inventory differs from sealed plan")
    reconciliation = reconcile_prefix(
        client,
        prefix=plan["final_prefix"],
        records=objects,
        stage="Final",
        full_readback=False,
    )
    result: dict[str, Any] = {
        "schema": "task311-full-generation-run/1",
        "status": "PASS",
        "execution_id": plan["execution_id"],
        "pipeline_commit": commit,
        "final_prefix": plan["final_prefix"],
        "full_plan": plan,
        "empty_preflight": preflight,
        "sample_count": plan["sample_count"],
        "video_group_count": plan["video_group_count"],
        "object_count": len(objects),
        "bytes": sum(item["bytes"] for item in objects),
        "full_readback_count_this_run": len(objects),
        "reconciliation": reconciliation,
        "receipt_sha256": [receipt["receipt_sha256"] for receipt in receipts],
        "objects": objects,
        "run_sha256": "",
    }
    result["run_sha256"] = hashlib.sha256(
        canonical_bytes(
            {key: value for key, value in result.items() if key != "run_sha256"}
        )
    ).hexdigest()
    if any(output_root.iterdir()) or any((dataset_root / "NExTVideo").rglob("*.mp4")):
        raise ValueError("Full local media cache was not completely evicted")
    write_json_same_or_fail(args.result.resolve(), result)
    print(
        json.dumps(
            {
                "status": "PASS",
                "execution_id": plan["execution_id"],
                "sample_count": plan["sample_count"],
                "object_count": len(objects),
                "bytes": result["bytes"],
                "completed_now": completed_now,
                "resumed_exact": resumed_exact,
                "run_sha256": result["run_sha256"],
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
