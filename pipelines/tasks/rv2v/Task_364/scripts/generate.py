#!/usr/bin/env python3
"""Generate Task_364 locally, at Gate B Validation, or after merged approval."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core import resolve_clean_commit
from src.pipeline.config import (
    EXPECTED_CANDIDATE_COUNT,
    FINAL_PREFIX,
    GATE_B_INDICES,
    TASK_ID,
    VALIDATION_PREFIX_TEMPLATE,
)
from src.pipeline.pipeline import UAVDTTrajectoryPipeline
from src.pipeline.raw_inventory import (
    archive_uri,
    frame_archive_uri,
    load_raw_inventory,
    verify_inventory_publication,
    verify_local_raw,
    verify_s3_raw,
)
from src.pipeline.runtime import require_pinned_runtime
from src.pipeline.source import RawPaths
from tools.rv2v_stage import (
    extract_attestations,
    git_tree_digest,
    pull_request_identity,
    task_root_identity,
    validate_evidence,
    validate_official_github_records,
    validate_publication_bundle,
)


def _indices(value: str) -> list[int]:
    try:
        result = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from error
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("indices must be unique non-negative integers")
    return result


def _gate_b_indices() -> list[int]:
    value = json.loads(
        (TASK_ROOT / "config" / "gate-b-selection.json").read_text(encoding="utf-8")
    )
    if value.get("schema") != "uavdt-rv2v-gate-b-selection/1":
        raise ValueError("unexpected Gate B selection schema")
    result = [int(index) for index in value["indices"]]
    if result != list(GATE_B_INDICES):
        raise ValueError("Gate B selection drift")
    return result


def _default_raw_root() -> Path:
    configured = os.environ.get("UAVDT_RAW_ROOT")
    return Path(configured) if configured else TASK_ROOT / ".cache" / "uavdt"


def _is_on_dev(commit: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "merge-base", "--is-ancestor", commit, "origin/dev"]
    )
    return result.returncode == 0


def _command_json(command: list[str]) -> dict[str, object]:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("authority command did not return a JSON object")
    return value


def _require_full_authority(args: argparse.Namespace, commit: str) -> None:
    records = (
        args.gate_b_evidence,
        args.gate_b_publication,
        args.gate_b_http_report,
        args.gate_b_github_records,
    )
    if any(path is None or not path.is_file() for path in records):
        raise ValueError(
            "Full requires sealed Gate B evidence, publication, HTTP, and "
            "pre-merge GitHub-record files"
        )
    if not isinstance(args.gate_b_pr, int) or args.gate_b_pr <= 0:
        raise ValueError("Full requires the positive canonical RV2V Gate B PR number")
    evidence = json.loads(args.gate_b_evidence.read_text(encoding="utf-8"))
    publication = json.loads(args.gate_b_publication.read_text(encoding="utf-8"))
    http_report = json.loads(args.gate_b_http_report.read_text(encoding="utf-8"))
    github_records = json.loads(
        args.gate_b_github_records.read_text(encoding="utf-8")
    )
    validate_evidence(evidence)
    validate_publication_bundle(publication, http_report, evidence)
    pull_identity = pull_request_identity(evidence)
    if (
        evidence.get("stage") != "gate-b"
        or (
            evidence.get("work_type")
            or evidence.get("task", {}).get("work_type")
        )
        != "pipeline"
        or pull_identity.get("human_evaluator_login") != "human-reviewer"
        or evidence.get("task", {}).get("id") != TASK_ID
        or pull_identity.get("repository") != "example-org/rv2v-reasoning"
        or pull_identity.get("number") != args.gate_b_pr
        or pull_identity.get("base_branch") != "dev"
    ):
        raise ValueError("Full Gate B evidence identity mismatch")
    official = validate_official_github_records(
        evidence,
        publication,
        github_records,
        "final",
        REPOSITORY_ROOT,
    )
    for surface, record_id_key, digest_key, role in (
        ("comments", "owner_comment_id", "owner_attestation_digest", "owner"),
        (
            "reviews",
            "evaluator_review_id",
            "evaluator_attestation_digest",
            "human-evaluator",
        ),
    ):
        matching = []
        for record in github_records[surface]:
            if record.get("id") != official[record_id_key]:
                continue
            matching.extend(
                attestation
                for attestation in extract_attestations(record.get("body", ""))
                if attestation.get("role") == role
                and attestation.get("attestation_digest") == official[digest_key]
            )
        if len(matching) != 1 or matching[0].get("result") != "PASS":
            raise ValueError(f"official Gate B {role} result is not exactly PASS")
    pull = _command_json(
        [
            "gh",
            "api",
            f"repos/example-org/rv2v-reasoning/pulls/{args.gate_b_pr}",
        ]
    )
    if pull.get("merged_at") is None or pull.get("base", {}).get("ref") != "dev":
        raise ValueError("Gate B PR is not merged into dev")
    if pull.get("merge_commit_sha") != commit:
        raise ValueError("Full must run from the exact Gate B merge commit")
    if not _is_on_dev(commit):
        raise ValueError("Full producing commit is not contained in local origin/dev")
    if (
        git_tree_digest(REPOSITORY_ROOT, commit, task_root_identity(evidence))
        != evidence.get("code", {}).get("relevant_tree_sha256")
    ):
        raise ValueError("merged Task tree differs from the dual-PASS Gate B tree")


def _validate_stage(args: argparse.Namespace, commit: str) -> list[int] | None:
    if args.stage == "local":
        formal_fields = (
            args.generation_run_id,
            args.intended_s3_prefix,
            args.gate_b_evidence,
            args.gate_b_publication,
            args.gate_b_http_report,
            args.gate_b_pr,
            args.gate_b_github_records,
        )
        if any(value is not None for value in formal_fields):
            raise ValueError("local stage rejects formal run, S3, and approval fields")
        if args.num_samples is None and args.candidate_indices is None and not args.inventory_only:
            raise ValueError("local stage requires an explicit bounded sample selection")
        selected_count = args.num_samples or len(args.candidate_indices or [])
        if selected_count > 8:
            raise ValueError("local stage is limited to eight smoke-test samples")
        return args.candidate_indices

    if args.allow_dirty_for_testing or args.pipeline_commit:
        raise ValueError("formal Validation/Full requires the clean current commit")
    if args.raw_inventory is None:
        raise ValueError("formal Validation/Full requires --raw-inventory")
    if args.raw_inventory_publication is None:
        raise ValueError("formal Validation/Full requires --raw-inventory-publication")
    if args.stage == "validation":
        if not args.generation_run_id or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id):
            raise ValueError("Validation requires a lowercase SHA-256 generation run ID")
        expected_prefix = VALIDATION_PREFIX_TEMPLATE.format(
            generation_run_id=args.generation_run_id
        )
        if args.intended_s3_prefix != expected_prefix:
            raise ValueError(f"Validation S3 prefix must be {expected_prefix}")
        if args.num_samples is not None or args.candidate_indices is not None:
            raise ValueError("Validation selection is frozen; custom selectors are forbidden")
        if any(
            value is not None
            for value in (
                args.gate_b_evidence,
                args.gate_b_publication,
                args.gate_b_http_report,
                args.gate_b_pr,
                args.gate_b_github_records,
            )
        ):
            raise ValueError("Validation does not accept Full Gate B authority records")
        return _gate_b_indices()

    if any(
        (args.num_samples is not None, args.candidate_indices is not None, args.generation_run_id)
    ):
        raise ValueError(
            "Full requires the complete deterministic "
            f"{EXPECTED_CANDIDATE_COUNT}-candidate inventory"
        )
    if args.intended_s3_prefix != FINAL_PREFIX:
        raise ValueError(f"Full S3 prefix must be {FINAL_PREFIX}")
    _require_full_authority(args, commit)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=_default_raw_root())
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--candidate-indices", type=_indices)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--raw-inventory-publication", type=Path)
    parser.add_argument("--generation-run-id")
    parser.add_argument("--intended-s3-prefix")
    parser.add_argument("--gate-b-evidence", type=Path)
    parser.add_argument("--gate-b-publication", type=Path)
    parser.add_argument("--gate-b-http-report", type=Path)
    parser.add_argument("--gate-b-github-records", type=Path)
    parser.add_argument("--gate-b-pr", type=int)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty-for-testing", action="store_true")
    parser.add_argument("--skip-raw-sha", action="store_true")
    parser.add_argument("--skip-s3-head", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if (args.skip_raw_sha or args.skip_s3_head) and not args.allow_dirty_for_testing:
        parser.error("Raw verification skips are local dirty-test options only")
    if args.stage in ("validation", "full"):
        require_pinned_runtime()
    if args.allow_dirty_for_testing:
        if not args.pipeline_commit or not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
            parser.error("--allow-dirty-for-testing requires a full --pipeline-commit")
        commit = args.pipeline_commit
    else:
        if args.pipeline_commit:
            parser.error("--pipeline-commit is allowed only for dirty local testing")
        commit = resolve_clean_commit(REPOSITORY_ROOT)

    selected_indices = _validate_stage(args, commit)
    raw = RawPaths(args.raw_root)
    if args.raw_inventory:
        inventory = load_raw_inventory(args.raw_inventory)
        if args.raw_inventory_publication:
            verify_inventory_publication(
                args.raw_inventory_publication, args.raw_inventory
            )
        if not args.skip_raw_sha:
            verify_local_raw(inventory, raw)
        if not args.skip_s3_head:
            verify_s3_raw(inventory)
        frame_uri = frame_archive_uri(inventory)
        annotation_uri = archive_uri(inventory, "annotations")
        attribute_uri = archive_uri(inventory, "attributes")
    elif args.stage == "local" and args.allow_dirty_for_testing:
        frame_uri = "generator://local-uavdt/UAV-benchmark-M.zip"
        annotation_uri = "generator://local-uavdt/UAV-benchmark-MOTD_v1.0.zip"
        attribute_uri = "generator://local-uavdt/M_attr.zip"
    else:
        raise ValueError("formal or clean generation requires an immutable Raw inventory")

    pipeline = UAVDTTrajectoryPipeline(
        raw_root=args.raw_root,
        output_root=args.output_root,
        pipeline_commit=commit,
        frame_archive_uri=frame_uri,
        annotation_archive_uri=annotation_uri,
        attribute_archive_uri=attribute_uri,
    )
    if args.inventory_only:
        print(json.dumps(pipeline.inventory(), indent=2, sort_keys=True))
        return
    result = pipeline.run(
        num_samples=args.num_samples,
        candidate_indices=selected_indices,
    )
    result.update(
        {
            "stage": args.stage,
            "pipeline_commit": commit,
            "generation_run_id": args.generation_run_id,
            "intended_s3_prefix": args.intended_s3_prefix,
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
