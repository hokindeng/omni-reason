"""Sealed merged-code Full plan and checkpoint receipt helpers for Task 311."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from .composite_raw import canonical_bytes
from .config import (
    FINAL_S3_PREFIX,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE_SHA256,
    TASK_ID,
)
from .source import Candidate, NExTQASource, sha256_file
from .source_screening import SourceScreening

FULL_PLAN_SCHEMA = "task311-full-execution-plan/1"
FULL_RECEIPT_SCHEMA = "task311-full-video-receipt/1"
FULL_PREFLIGHT_SCHEMA = "task311-final-empty-preflight/1"
TASK_RELATIVE = (
    "pipelines/not_ready/"
    "Task_311_causal_video_question_answer_visualization_data-pipeline"
)


def canonical_digest(value: dict[str, Any], field: str) -> str:
    unsigned = {key: item for key, item in value.items() if key != field}
    return hashlib.sha256(canonical_bytes(unsigned)).hexdigest()


def write_json_same_or_fail(path: Path, value: dict[str, Any]) -> str:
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
            raise FileExistsError(f"Refusing to overwrite different JSON: {path}")
        return "SKIPPED_EXACT"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())
    return "CREATED"


def task_tree_sha256(repository_root: Path, commit: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "ls-tree",
            "-r",
            "--full-tree",
            commit,
            TASK_RELATIVE,
        ],
        check=True,
        capture_output=True,
    )
    if not result.stdout:
        raise ValueError("Task 311 tree is absent from producing commit")
    return hashlib.sha256(result.stdout).hexdigest()


def git_file_sha256(repository_root: Path, commit: str, relative: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "show", f"{commit}:{relative}"],
        check=True,
        capture_output=True,
    )
    return hashlib.sha256(result.stdout).hexdigest()


def group_candidates(
    candidates: Sequence[Candidate],
) -> tuple[tuple[Candidate, ...], ...]:
    groups: list[list[Candidate]] = []
    current_identity: tuple[str, str] | None = None
    for candidate in candidates:
        identity = (candidate.split, candidate.video_id)
        if identity != current_identity:
            groups.append([])
            current_identity = identity
        groups[-1].append(candidate)
    return tuple(tuple(group) for group in groups)


def build_full_plan(
    *,
    repository_root: Path,
    commit: str,
    raw_inventory: dict[str, Any],
    screening: SourceScreening,
    source: NExTQASource,
) -> dict[str, Any]:
    candidates = source.candidates()
    if not candidates:
        raise ValueError("Task 311 Full candidate inventory is empty")
    if source.source_screening is None:
        raise ValueError("Task 311 Full plan requires source screening")
    inventory = source.inventory_report()
    candidate_identity = [
        {
            "ordinal": candidate.ordinal,
            "sample_id": candidate.sample_id,
            "split": candidate.split,
            "video_id": candidate.video_id,
            "source_sample_id": candidate.source_sample_id,
            "source_member": candidate.source_member,
            "question_type": candidate.annotation.question_type,
        }
        for candidate in candidates
    ]
    groups = group_candidates(candidates)
    group_identity = [
        {
            "split": group[0].split,
            "video_id": group[0].video_id,
            "first_ordinal": group[0].ordinal,
            "last_ordinal": group[-1].ordinal,
            "sample_ids": [candidate.sample_id for candidate in group],
        }
        for group in groups
    ]
    plan: dict[str, Any] = {
        "schema": FULL_PLAN_SCHEMA,
        "status": "SEALED",
        "task_id": TASK_ID,
        "pipeline_name": PIPELINE_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": commit,
        "task_tree_sha256": task_tree_sha256(repository_root, commit),
        "requirements_lock_sha256": git_file_sha256(
            repository_root,
            commit,
            f"{TASK_RELATIVE}/requirements.lock.txt",
        ),
        "task_config_sha256": git_file_sha256(
            repository_root,
            commit,
            f"{TASK_RELATIVE}/config/2026-08-22_task-config.json",
        ),
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "raw_manifest_sha256": raw_inventory["manifest_sha256"],
        "raw_inventory_sha256": raw_inventory["inventory_sha256"],
        "source_screening_sha256": screening.screening_sha256,
        "source_screening_config_sha256": screening.screening_config_sha256,
        "source_candidate_inventory_sha256": inventory["inventory_sha256"],
        "source_selection_sha256": inventory["selection_sha256"],
        "candidate_identity_sha256": hashlib.sha256(
            canonical_bytes(candidate_identity)
        ).hexdigest(),
        "video_group_identity_sha256": hashlib.sha256(
            canonical_bytes(group_identity)
        ).hexdigest(),
        "sample_count": len(candidates),
        "video_group_count": len(groups),
        "object_count": len(candidates) * 4,
        "first_sample_id": candidates[0].sample_id,
        "last_sample_id": candidates[-1].sample_id,
        "split_counts": dict(
            sorted(Counter(candidate.split for candidate in candidates).items())
        ),
        "question_type_counts": dict(
            sorted(
                Counter(
                    candidate.annotation.question_type for candidate in candidates
                ).items()
            )
        ),
        "final_prefix": FINAL_S3_PREFIX.rstrip("/") + "/",
        "assignment": "contiguous canonical candidate order grouped by source video",
        "execution_id": "",
    }
    plan["execution_id"] = canonical_digest(plan, "execution_id")
    return plan


def validate_full_plan(
    value: dict[str, Any],
    *,
    repository_root: Path,
    commit: str,
    raw_inventory: dict[str, Any],
    screening: SourceScreening,
    source: NExTQASource,
) -> dict[str, Any]:
    expected = build_full_plan(
        repository_root=repository_root,
        commit=commit,
        raw_inventory=raw_inventory,
        screening=screening,
        source=source,
    )
    if value != expected:
        raise ValueError("Task 311 Full plan differs from exact merged-code inputs")
    return value


def receipt_path(checkpoint_dir: Path, group: Sequence[Candidate]) -> Path:
    return checkpoint_dir / (
        f"{group[0].ordinal:09d}-{group[0].split}-{group[0].video_id}.json"
    )


def seal_receipt(value: dict[str, Any]) -> dict[str, Any]:
    sealed = {**value, "receipt_sha256": ""}
    sealed["receipt_sha256"] = canonical_digest(sealed, "receipt_sha256")
    return sealed


def validate_receipt(
    value: dict[str, Any],
    *,
    execution_id: str,
    commit: str,
    group: Sequence[Candidate],
) -> dict[str, Any]:
    if (
        value.get("schema") != FULL_RECEIPT_SCHEMA
        or value.get("status") != "PASS"
        or value.get("execution_id") != execution_id
        or value.get("pipeline_commit") != commit
        or value.get("split") != group[0].split
        or value.get("video_id") != group[0].video_id
        or value.get("sample_ids") != [candidate.sample_id for candidate in group]
        or value.get("sample_count") != len(group)
        or value.get("object_count") != len(group) * 4
        or len(value.get("objects", [])) != len(group) * 4
        or canonical_digest(value, "receipt_sha256") != value.get("receipt_sha256")
    ):
        raise ValueError(
            f"Task 311 Full checkpoint receipt differs: {group[0].video_id}"
        )
    return value


def validate_empty_preflight(
    value: dict[str, Any],
    *,
    plan: dict[str, Any],
) -> dict[str, Any]:
    if (
        value.get("schema") != FULL_PREFLIGHT_SCHEMA
        or value.get("status") != "PASS_EMPTY"
        or value.get("execution_id") != plan["execution_id"]
        or value.get("pipeline_commit") != plan["pipeline_commit"]
        or value.get("final_prefix") != plan["final_prefix"]
        or value.get("version_count") != 0
        or value.get("delete_marker_count") != 0
        or value.get("multipart_upload_count") != 0
        or canonical_digest(value, "preflight_sha256") != value.get("preflight_sha256")
    ):
        raise ValueError("Task 311 Final empty-prefix preflight differs")
    return value


def file_sha256(path: Path) -> str:
    return sha256_file(path)
