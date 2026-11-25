#!/usr/bin/env python3
"""Workflow 3.5 evidence, rendering, and human-state tool.

This tool is intentionally task-implementation agnostic. It reads immutable
evidence produced by an Owner Agent, validates shared TV2V invariants, renders
one canonical review page, and binds explicit human responses to that page.
It never writes GitHub, S3, Final, EC2, or any other cloud state.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import html
import http.client
import importlib.util
import json
import math
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable


WORKFLOW = "engineering-workflow/3.5.0"
WORKFLOW_RELEASE = "engineering-workflow/3.6.0"
WORKFLOW_RELEASE_LABEL = "3.6.0"
EVIDENCE_SCHEMA = "tv2v-stage-evidence/1"
PUBLICATION_SCHEMA = "tv2v-publication-receipt/1"
ATTESTATION_SCHEMA = "tv2v-human-attestation/1"
ATTESTATION_CARRY_FORWARD_SCHEMA = "tv2v-human-attestation-carry-forward/1"
HTTP_VERIFICATION_SCHEMA = "tv2v-http-verification/1"
REVIEW_EXPORT_SCHEMA = "tv2v-human-review-export/1"
GENERATION_RUN_SCHEMA = "tv2v-generation-run-manifest/1"
FINAL_WRITE_LOCK_SCHEMA = "tv2v-final-write-lock/1"
TASK_COMPLETION_SCHEMA = "tv2v-task-completion/1"
LEGACY_SNAPSHOT_SCHEMA = "tv2v-legacy-pr-snapshot/1"
REVIEW_CHECKPOINT_SCHEMA = "tv2v-review-checkpoint/1"
REVIEW_CHECKPOINT_TTL_SECONDS = 15 * 60
REVIEW_CHECKPOINT_VERIFICATION_BASIS = "trusted-owner-publication"
EVALUATOR_ROSTER_SCHEMA = "tv2v-human-evaluator-roster/1"
EVALUATOR_ROSTER_PATH = (
    "reference/workflow_contract/workflow-3.5-human-evaluators.json"
)
REVIEW_CONTRACT_PATHS = (
    "WORKFLOW.md",
    ".agents/skills/advance-tv2v-task/SKILL.md",
    ".agents/skills/evaluate-tv2v-media/SKILL.md",
    "reference/review_evidence/README.md",
    "reference/review_evidence/tv2v-review-checkpoint-v1.schema.json",
    "reference/review_evidence/tv2v-human-attestation-carry-forward-v1.schema.json",
    "reference/workflow_contract/workflow-3.5.0-stage-contract.json",
    EVALUATOR_ROSTER_PATH,
    "reference/metadata_contract/metadata-1.2.schema.json",
    "reference/metadata_contract/validate.py",
    "tools/tv2v_stage.py",
)
HUMAN_CHECK_IDS = (
    "complete-playback",
    "prompt-task-semantics",
    "metadata-automated-result",
)
PLAYBACK_EXCEPTION_KIND = "video-stalled"
HUMAN_CHECK_QUESTIONS = {
    "complete-playback": (
        "Did you completely watch this sample's Input and Target in the required "
        "playback mode, or explicitly record a video-stalled exception with "
        "the observed Input/Target playback positions?"
    ),
    "prompt-task-semantics": (
        "Does the exact Prompt describe the intended task and the visible "
        "Input-to-Target relationship?"
    ),
    "metadata-automated-result": (
        "Are the metadata, automated result, and sample-specific viewing cues "
        "consistent with the media?"
    ),
}
SHA = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^[0-9a-f]{64}$")
CHECK_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
GITHUB_LOGIN = re.compile(
    r"^(?!.*--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$"
)
TASK_ID = re.compile(r"^(Task_[0-9]+|S-[0-9]+)$")
TASK_ROOT = re.compile(
    r"^(pipelines|generators)/(not_ready|ready)/[^/]+$"
)
TASK_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
CANONICAL_PR_TITLE = re.compile(
    r"^\[(Pipeline|Generator)\]\[(Task_[0-9]+|S-[0-9]+)\]"
    r"\[(Gate B|Gate C)\] ([A-Za-z0-9][A-Za-z0-9_-]*)$"
)
CANONICAL_MAINTENANCE_PR_TITLE = re.compile(
    r"^\[(Pipeline|Generator)\]\[(Task_[0-9]+|S-[0-9]+)\]"
    r"\[Maintenance\] ([A-Za-z0-9][A-Za-z0-9_-]*)$"
)
TASK_BRANCH = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?/"
    r"(pipeline|generator)/(task-[0-9]+|s-[0-9]+)/"
    r"(?:gate-[bc]|maintenance-docs)$"
)
MAINTENANCE_DOC_PATHS = (
    "README.md",
    "DATA_MANIFEST.md",
    "DATASET_CARD.md",
    "eval/EVAL.md",
)
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
MAINTENANCE_CHANGE_FIELD = re.compile(
    r"^ {0,3}-[ \t]+Behavior or data changed:[ \t]*(.*?)[ \t]*$"
)
TASK_DIRECTORY = re.compile(
    r"^(pipelines|generators)/(not_ready|ready)/"
    r"((Task_[0-9]+|S-[0-9]+)_([A-Za-z0-9_-]+)_data-(pipeline|generator))"
    r"(?:/|$)"
)
EXPECTED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
ATTESTATION_BLOCK = re.compile(
    r"<!-- tv2v-human-attestation:start -->\s*"
    r"```json\s*(\{.*?\})\s*```\s*"
    r"<!-- tv2v-human-attestation:end -->",
    re.DOTALL,
)


class ContractError(ValueError):
    """Raised when a Workflow 3.5 record is invalid."""


def load_evaluator_roster(contract_repository: Path) -> dict[str, Any]:
    """Load and strictly validate the trusted Human Evaluator roster."""
    path = contract_repository.resolve() / EVALUATOR_ROSTER_PATH
    if not path.is_file():
        raise ContractError(
            f"trusted Human Evaluator roster is missing: {EVALUATOR_ROSTER_PATH}"
        )
    roster = require_exact_keys(
        load_json(path),
        (
            "schema_version",
            "workflow",
            "selection_mode",
            "independence",
            "evaluators",
        ),
        "Human Evaluator roster",
    )
    if roster["schema_version"] != EVALUATOR_ROSTER_SCHEMA:
        raise ContractError("Human Evaluator roster schema_version is invalid")
    if roster["workflow"] != WORKFLOW:
        raise ContractError("Human Evaluator roster workflow is invalid")
    if roster["selection_mode"] != "explicit-owner-selection":
        raise ContractError(
            "Human Evaluator roster selection_mode must equal explicit-owner-selection"
        )
    independence = require_exact_keys(
        roster["independence"],
        ("exclude_pr_author",),
        "Human Evaluator roster.independence",
    )
    if independence["exclude_pr_author"] is not True:
        raise ContractError("Human Evaluator roster must exclude the PR author")
    entries = require_list(roster["evaluators"], "Human Evaluator roster.evaluators")
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, value in enumerate(entries):
        field = f"Human Evaluator roster.evaluators[{index}]"
        entry = require_exact_keys(
            value,
            (
                "github_login",
                "display_name",
                "assignment_enabled",
                "completion_enabled",
            ),
            field,
        )
        login = require_string(entry["github_login"], f"{field}.github_login")
        if not GITHUB_LOGIN.fullmatch(login):
            raise ContractError(f"{field}.github_login is not canonical")
        require_string(entry["display_name"], f"{field}.display_name")
        for key in ("assignment_enabled", "completion_enabled"):
            if not isinstance(entry[key], bool):
                raise ContractError(f"{field}.{key} must be boolean")
        if entry["assignment_enabled"] and not entry["completion_enabled"]:
            raise ContractError(
                f"{field} cannot accept new assignments while completion is disabled"
            )
        identity = login.casefold()
        if identity in seen:
            raise ContractError("Human Evaluator roster has duplicate GitHub logins")
        seen.add(identity)
        normalized.append(entry)
    return {**roster, "evaluators": normalized}


def validate_evaluator_assignment(
    evaluator_login: str,
    *,
    contract_repository: Path,
    owner_login: str | None = None,
    new_assignment: bool,
) -> dict[str, Any]:
    """Validate a rostered evaluator and the independent-review boundary."""
    if not isinstance(evaluator_login, str) or not GITHUB_LOGIN.fullmatch(
        evaluator_login
    ):
        raise ContractError("evaluator_login is not a canonical GitHub login")
    if owner_login is not None:
        if not GITHUB_LOGIN.fullmatch(owner_login):
            raise ContractError("owner is not a canonical GitHub login")
        if owner_login.casefold() == evaluator_login.casefold():
            raise ContractError("Human Evaluator must differ from the PR author/Owner")
    roster = load_evaluator_roster(contract_repository)
    entry = next(
        (
            item
            for item in roster["evaluators"]
            if item["github_login"].casefold() == evaluator_login.casefold()
        ),
        None,
    )
    if entry is None:
        raise ContractError("evaluator_login is not in the trusted Human Evaluator roster")
    if not entry["completion_enabled"]:
        raise ContractError("evaluator_login is disabled for review completion")
    if new_assignment and not entry["assignment_enabled"]:
        raise ContractError("evaluator_login is disabled for new assignments")
    return entry


def eligible_evaluators(
    *,
    contract_repository: Path,
    owner_login: str,
) -> list[dict[str, Any]]:
    """Return the trusted new-assignment pool excluding the PR author/Owner."""
    if not GITHUB_LOGIN.fullmatch(owner_login):
        raise ContractError("owner is not a canonical GitHub login")
    roster = load_evaluator_roster(contract_repository)
    eligible = [
        item
        for item in roster["evaluators"]
        if item["assignment_enabled"]
        and item["completion_enabled"]
        and item["github_login"].casefold() != owner_login.casefold()
    ]
    if not eligible:
        raise ContractError("no independent Human Evaluator is eligible")
    return eligible


def maintenance_change_field_values(body: str) -> list[str]:
    """Return formal change-field values outside Markdown code/comments."""
    values: list[str] = []
    fence_character: str | None = None
    fence_length = 0
    in_html_comment = False
    for line in body.splitlines():
        if in_html_comment:
            if "-->" in line:
                in_html_comment = False
            continue
        if "<!--" in line:
            if "-->" not in line.split("<!--", 1)[1]:
                in_html_comment = True
            continue
        fence = MARKDOWN_FENCE.match(line)
        if fence_character is not None:
            if fence is not None:
                marker = fence.group(1)
                remainder = line[fence.end(1):]
                if (
                    marker[0] == fence_character
                    and len(marker) >= fence_length
                    and not remainder.strip()
                ):
                    fence_character = None
                    fence_length = 0
            continue
        if fence is not None:
            marker = fence.group(1)
            fence_character = marker[0]
            fence_length = len(marker)
            continue
        field = MAINTENANCE_CHANGE_FIELD.fullmatch(line)
        if field is not None:
            values.append(field.group(1).strip())
    return values


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def record_digest(value: dict[str, Any], field: str) -> str:
    candidate = copy.deepcopy(value)
    candidate.pop(field, None)
    return hashlib.sha256(canonical_json(candidate)).hexdigest()


def canonical_final_prefix(task_id: str, task_name: str) -> str:
    if not TASK_ID.fullmatch(task_id):
        raise ContractError("task_id must be Task_<number> or S-<number>")
    if not TASK_NAME.fullmatch(task_name):
        raise ContractError(
            "task_name must use only repository-safe letters, digits, underscore, or hyphen"
        )
    return f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{task_id}_{task_name}/"


FINAL_WRITE_LOCK_BLOCKED_OPERATIONS = (
    "create",
    "overwrite",
    "delete",
    "archive",
    "regenerate",
)
FINAL_WRITE_LOCK_PERMITTED_OPERATIONS = (
    "read",
    "audit",
    "review",
    "promotion",
)
FINAL_WRITE_LOCK_REENTRY = "CREATE_REPLACEMENT_GATE_B_AND_NEW_FULL"


def _validated_completion_stage(
    value: Any,
    *,
    stage: str,
) -> dict[str, Any]:
    expected_state = "READY_TO_MERGE" if stage == "gate-b" else "READY_TO_PROMOTE"
    record = require_exact_keys(
        value,
        (
            "pull_request_number",
            "head",
            "state",
            "evidence_digest",
            "publication_digest",
        ),
        f"{stage} completion",
    )
    require_integer(
        record["pull_request_number"],
        f"{stage} completion.pull_request_number",
        1,
    )
    require_sha(record["head"], f"{stage} completion.head")
    if record["state"] != expected_state:
        raise ContractError(
            f"{stage} completion.state must equal {expected_state}"
        )
    require_digest(
        record["evidence_digest"],
        f"{stage} completion.evidence_digest",
    )
    require_digest(
        record["publication_digest"],
        f"{stage} completion.publication_digest",
    )
    return record


def build_final_write_lock(
    *,
    github_repository: str,
    work_type: str,
    task: dict[str, Any],
    gate_b: dict[str, Any],
    gate_c: dict[str, Any],
) -> dict[str, Any]:
    """Create the deterministic write lock emitted at task completion."""
    task_identity = require_exact_keys(
        task,
        ("id", "name", "gate_b_root", "gate_c_root"),
        "completion task",
    )
    task_id = require_string(task_identity["id"], "completion task.id")
    task_name = require_string(task_identity["name"], "completion task.name")
    canonical_prefix = canonical_final_prefix(task_id, task_name)
    if work_type not in {"pipeline", "generator"}:
        raise ContractError("completion work_type must be pipeline or generator")
    require_string(github_repository, "completion github_repository")
    normalized_gate_b = _validated_completion_stage(gate_b, stage="gate-b")
    normalized_gate_c = _validated_completion_stage(gate_c, stage="gate-c")
    lock = {
        "schema_version": FINAL_WRITE_LOCK_SCHEMA,
        "workflow": WORKFLOW,
        "status": "FINAL_WRITE_LOCKED",
        "github_repository": github_repository,
        "work_type": work_type,
        "task": {"id": task_id, "name": task_name},
        "canonical_s3_prefix": canonical_prefix,
        "gate_b": normalized_gate_b,
        "gate_c": normalized_gate_c,
        "blocked_operations": list(FINAL_WRITE_LOCK_BLOCKED_OPERATIONS),
        "permitted_operations": list(FINAL_WRITE_LOCK_PERMITTED_OPERATIONS),
        "reentry": FINAL_WRITE_LOCK_REENTRY,
    }
    lock["final_write_lock_digest"] = record_digest(
        lock,
        "final_write_lock_digest",
    )
    return lock


def validate_final_write_lock(
    value: Any,
    *,
    expected_task_id: str | None = None,
    expected_task_name: str | None = None,
) -> dict[str, Any]:
    lock = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "status",
            "github_repository",
            "work_type",
            "task",
            "canonical_s3_prefix",
            "gate_b",
            "gate_c",
            "blocked_operations",
            "permitted_operations",
            "reentry",
            "final_write_lock_digest",
        ),
        "Final write lock",
    )
    if lock["schema_version"] != FINAL_WRITE_LOCK_SCHEMA:
        raise ContractError("Final write lock schema_version is invalid")
    if lock["workflow"] != WORKFLOW:
        raise ContractError("Final write lock workflow is invalid")
    if lock["status"] != "FINAL_WRITE_LOCKED":
        raise ContractError("Final write lock status must equal FINAL_WRITE_LOCKED")
    require_string(lock["github_repository"], "Final write lock github_repository")
    if lock["work_type"] not in {"pipeline", "generator"}:
        raise ContractError("Final write lock work_type is invalid")
    task = require_exact_keys(lock["task"], ("id", "name"), "Final write lock task")
    task_id = require_string(task["id"], "Final write lock task.id")
    task_name = require_string(task["name"], "Final write lock task.name")
    expected_prefix = canonical_final_prefix(task_id, task_name)
    if lock["canonical_s3_prefix"] != expected_prefix:
        raise ContractError("Final write lock canonical_s3_prefix is invalid")
    if expected_task_id is not None and task_id != expected_task_id:
        raise ContractError("Final write lock task.id differs from requested task")
    if expected_task_name is not None and task_name != expected_task_name:
        raise ContractError("Final write lock task.name differs from requested task")
    _validated_completion_stage(lock["gate_b"], stage="gate-b")
    _validated_completion_stage(lock["gate_c"], stage="gate-c")
    if lock["blocked_operations"] != list(FINAL_WRITE_LOCK_BLOCKED_OPERATIONS):
        raise ContractError("Final write lock blocked_operations is invalid")
    if lock["permitted_operations"] != list(FINAL_WRITE_LOCK_PERMITTED_OPERATIONS):
        raise ContractError("Final write lock permitted_operations is invalid")
    if lock["reentry"] != FINAL_WRITE_LOCK_REENTRY:
        raise ContractError("Final write lock reentry is invalid")
    observed_digest = require_digest(
        lock["final_write_lock_digest"],
        "Final write lock final_write_lock_digest",
    )
    if observed_digest != record_digest(lock, "final_write_lock_digest"):
        raise ContractError("Final write lock digest differs")
    return lock


def validate_task_completion_receipt(value: Any) -> dict[str, Any]:
    receipt = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "status",
            "fully_ready",
            "github_repository",
            "work_type",
            "task",
            "gate_b",
            "gate_c",
            "final_write_lock",
            "task_completion_digest",
        ),
        "task completion receipt",
    )
    if receipt["schema_version"] != TASK_COMPLETION_SCHEMA:
        raise ContractError("task completion receipt schema_version is invalid")
    if receipt["workflow"] != WORKFLOW:
        raise ContractError("task completion receipt workflow is invalid")
    if receipt["status"] != "TASK_HUMAN_COMPLETE":
        raise ContractError("task completion receipt status is invalid")
    if require_boolean(receipt["fully_ready"], "task completion receipt fully_ready") is not True:
        raise ContractError("task completion receipt fully_ready must equal true")
    github_repository = require_string(
        receipt["github_repository"],
        "task completion receipt github_repository",
    )
    work_type = receipt["work_type"]
    if work_type not in {"pipeline", "generator"}:
        raise ContractError("task completion receipt work_type is invalid")
    task = require_exact_keys(
        receipt["task"],
        ("id", "name", "gate_b_root", "gate_c_root"),
        "task completion receipt task",
    )
    task_id = require_string(task["id"], "task completion receipt task.id")
    task_name = require_string(task["name"], "task completion receipt task.name")
    require_string(task["gate_b_root"], "task completion receipt task.gate_b_root")
    require_string(task["gate_c_root"], "task completion receipt task.gate_c_root")
    gate_b = _validated_completion_stage(receipt["gate_b"], stage="gate-b")
    gate_c = _validated_completion_stage(receipt["gate_c"], stage="gate-c")
    lock = validate_final_write_lock(
        receipt["final_write_lock"],
        expected_task_id=task_id,
        expected_task_name=task_name,
    )
    expected_lock = build_final_write_lock(
        github_repository=github_repository,
        work_type=work_type,
        task=task,
        gate_b=gate_b,
        gate_c=gate_c,
    )
    if lock != expected_lock:
        raise ContractError("task completion receipt Final write lock differs")
    observed_digest = require_digest(
        receipt["task_completion_digest"],
        "task completion receipt task_completion_digest",
    )
    if observed_digest != record_digest(receipt, "task_completion_digest"):
        raise ContractError("task completion receipt digest differs")
    return receipt


def final_output_plan(
    *,
    task_id: str,
    task_name: str,
    existing_object_count: int,
    validated_resume: bool = False,
    completed_task_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        not isinstance(existing_object_count, int)
        or isinstance(existing_object_count, bool)
        or existing_object_count < 0
    ):
        raise ContractError("existing_object_count must be a non-negative integer")
    if validated_resume and existing_object_count == 0:
        raise ContractError(
            "validated_resume requires existing canonical Final objects"
        )
    prefix = canonical_final_prefix(task_id, task_name)
    if completed_task_receipt is not None:
        receipt = validate_task_completion_receipt(completed_task_receipt)
        receipt_task = receipt["task"]
        if (
            receipt_task["id"] != task_id
            or receipt_task["name"] != task_name
        ):
            raise ContractError(
                "task completion receipt differs from requested Final task"
            )
        lock = receipt["final_write_lock"]
        return {
            "workflow": WORKFLOW,
            "task_id": task_id,
            "task_name": task_name,
            "canonical_s3_prefix": prefix,
            "existing_object_count": existing_object_count,
            "validated_resume": validated_resume,
            "disposition": "COMPLETED_FINAL_WRITE_LOCKED",
            "standard_write_allowed": False,
            "alternate_final_prefix_allowed": False,
            "generation_run_id_in_final_prefix_allowed": False,
            "final_write_lock_digest": lock["final_write_lock_digest"],
            "blocked_operations": lock["blocked_operations"],
            "permitted_operations": lock["permitted_operations"],
            "reentry": lock["reentry"],
            "next_action": (
                "leave the sealed Final prefix unchanged; create a replacement "
                "Gate B and a new Full run before any Final data mutation"
            ),
        }
    if existing_object_count == 0:
        disposition = "EMPTY_CANONICAL_PREFIX"
        standard_write_allowed = True
        next_action = "generate Full at the exact canonical Final prefix"
    elif validated_resume:
        disposition = "VALIDATED_CANONICAL_RESUME"
        standard_write_allowed = True
        next_action = "resume the exact validated canonical Final run"
    else:
        disposition = "COLLISION_REPAIR_AUTHORITY_REQUIRED"
        standard_write_allowed = False
        next_action = (
            "build an exact tools/tv2v_final_repair.py plan and ask the Owner "
            "one plan-bound archive-and-continue authorization question"
        )
    return {
        "workflow": WORKFLOW,
        "task_id": task_id,
        "task_name": task_name,
        "canonical_s3_prefix": prefix,
        "existing_object_count": existing_object_count,
        "validated_resume": validated_resume,
        "disposition": disposition,
        "standard_write_allowed": standard_write_allowed,
        "alternate_final_prefix_allowed": False,
        "generation_run_id_in_final_prefix_allowed": False,
        "repair_tool": "tools/tv2v_final_repair.py",
        "owner_repair_decision": "AUTHORIZE_ARCHIVE_AND_CONTINUE_FULL",
        "repair_success_state": "ARCHIVED_AND_READY_FOR_FULL",
        "next_action": next_action,
    }


def canonical_pr_identity(
    *,
    owner: str,
    work_type: str,
    task_id: str,
    task_name: str,
    stage: str,
) -> dict[str, str | None]:
    if not GITHUB_LOGIN.fullmatch(owner):
        raise ContractError("owner is not a canonical GitHub login")
    if work_type not in {"pipeline", "generator"}:
        raise ContractError("work_type must be pipeline or generator")
    if not TASK_ID.fullmatch(task_id):
        raise ContractError("task_id must be Task_<number> or S-<number>")
    if not TASK_NAME.fullmatch(task_name):
        raise ContractError(
            "task_name must use only repository-safe letters, digits, underscore, or hyphen"
        )
    if stage not in {"gate-b", "gate-c", "maintenance"}:
        raise ContractError("stage must be gate-b, gate-c, or maintenance")
    task_slug = task_id.lower().replace("_", "-")
    stage_label = {
        "gate-b": "Gate B",
        "gate-c": "Gate C",
        "maintenance": "Maintenance",
    }[stage]
    branch_stage = "maintenance-docs" if stage == "maintenance" else stage
    subject = "Pipeline" if work_type == "pipeline" else "Generator"
    return {
        "branch": f"{owner.lower()}/{work_type}/{task_slug}/{branch_stage}",
        "title": f"[{subject}][{task_id}][{stage_label}] {task_name}",
        "html_path": None if stage == "maintenance" else (
            f"reviews/{work_type}/{task_slug}/{stage}/<evidence-digest>.html"
        ),
    }


def github_projection(state: str, evaluator_login: str) -> dict[str, Any]:
    if not GITHUB_LOGIN.fullmatch(evaluator_login):
        raise ContractError("evaluator_login is not a canonical GitHub login")
    if state in {
        "BUILDING",
        "MACHINE_BLOCKED",
        "OWNER_MEDIA_REQUIRED",
        "OWNER_MEDIA_FAILED",
    }:
        return {
            "draft": True,
            "requested_reviewers": [],
            "next_actor": "owner-agent" if state != "OWNER_MEDIA_REQUIRED" else "owner",
        }
    if state in {"EVALUATOR_MEDIA_REQUIRED", "DECISION_DRAFT_READY"}:
        return {
            "draft": False,
            "requested_reviewers": [evaluator_login],
            "next_actor": "human-evaluator",
        }
    if state in {"READY_TO_MERGE", "READY_TO_PROMOTE"}:
        return {
            "draft": False,
            "requested_reviewers": [],
            "next_actor": "owner-agent",
        }
    if state == "EVALUATOR_MEDIA_FAILED":
        return {
            "draft": True,
            "requested_reviewers": [],
            "next_actor": "owner-agent",
        }
    raise ContractError("state has no Workflow 3.5 GitHub projection")


def validate_pr_envelope(
    *,
    owner: str,
    branch: str,
    title: str,
    body: str,
    changed_paths: Iterable[str] | None = None,
    repository: Path | None = None,
) -> dict[str, str]:
    match = CANONICAL_PR_TITLE.fullmatch(title)
    if match is None:
        maintenance_match = CANONICAL_MAINTENANCE_PR_TITLE.fullmatch(title)
        if maintenance_match is None:
            raise ContractError(
                "task PR title must be "
                "[Pipeline|Generator][Task ID][Gate B|Gate C|Maintenance] "
                "exact_task_name"
            )
        subject, task_id, task_name = maintenance_match.groups()
        work_type = subject.lower()
        if work_type == "pipeline" and not task_id.startswith("Task_"):
            raise ContractError("pipeline title must use a Task_<number> ID")
        expected = canonical_pr_identity(
            owner=owner,
            work_type=work_type,
            task_id=task_id,
            task_name=task_name,
            stage="maintenance",
        )
        if branch != expected["branch"]:
            raise ContractError(
                f"task PR branch differs: expected {expected['branch']}, got {branch}"
            )
        if WORKFLOW not in body:
            raise ContractError(f"task PR body does not declare {WORKFLOW}")
        if "- Stage: `Maintenance`" not in body:
            raise ContractError("task PR body does not declare Stage Maintenance")
        change_values = maintenance_change_field_values(body)
        if len(change_values) != 1:
            raise ContractError(
                "Maintenance PR body must declare exactly one formal "
                "Behavior or data changed field"
            )
        if change_values[0].casefold() != "no":
            raise ContractError(
                "Maintenance PR Behavior or data changed value must be exactly no"
            )
        if changed_paths is None:
            raise ContractError("Maintenance PR requires the complete changed-path list")
        paths = [str(path).strip() for path in changed_paths if str(path).strip()]
        if not paths:
            raise ContractError("Maintenance PR changed-path list is empty")
        collection = "pipelines" if work_type == "pipeline" else "generators"
        task_kind = "pipeline" if work_type == "pipeline" else "generator"
        task_root = (
            f"{collection}/ready/{task_id}_{task_name}_data-{task_kind}"
        )
        allowed_paths = {
            f"{task_root}/{relative}" for relative in MAINTENANCE_DOC_PATHS
        }
        unexpected = sorted(set(paths) - allowed_paths)
        if unexpected:
            raise ContractError(
                "Maintenance PR may change only ready-task documentation; "
                f"unexpected paths: {', '.join(unexpected)}"
            )
        if repository is None:
            raise ContractError(
                "Maintenance PR validation requires the trusted base repository"
            )
        if not (repository / task_root).is_dir():
            raise ContractError(
                "Maintenance PR task root is not already present in ready on the base"
            )
        return {
            "status": "PASS",
            "workflow": WORKFLOW,
            "work_type": work_type,
            "task_id": task_id,
            "task_name": task_name,
            "stage": "maintenance",
            "branch": branch,
            "title": title,
            "task_root": task_root,
        }
    subject, task_id, stage_label, task_name = match.groups()
    work_type = subject.lower()
    stage = "gate-b" if stage_label == "Gate B" else "gate-c"
    if work_type == "pipeline" and not task_id.startswith("Task_"):
        raise ContractError("pipeline title must use a Task_<number> ID")
    expected = canonical_pr_identity(
        owner=owner,
        work_type=work_type,
        task_id=task_id,
        task_name=task_name,
        stage=stage,
    )
    if branch != expected["branch"]:
        raise ContractError(
            f"task PR branch differs: expected {expected['branch']}, got {branch}"
        )
    if WORKFLOW not in body:
        raise ContractError(f"task PR body does not declare {WORKFLOW}")
    if f"- Stage: `{stage_label}`" not in body:
        raise ContractError(f"task PR body does not declare Stage {stage_label}")
    return {
        "status": "PASS",
        "workflow": WORKFLOW,
        "work_type": work_type,
        "task_id": task_id,
        "task_name": task_name,
        "stage": stage,
        "branch": branch,
        "title": title,
    }


def is_git_ancestor(repository: Path, ancestor: str, descendant: str) -> bool:
    require_sha(ancestor, "ancestor")
    require_sha(descendant, "descendant")
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "merge-base",
            "--is-ancestor",
            ancestor,
            descendant,
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def branch_cleanup_plan(
    *,
    repository: Path,
    branch: str,
    branch_head: str,
    dev_head: str,
    replacement_head: str | None,
    open_pr: bool,
    protected: bool,
    allow_legacy_task_branch: bool = False,
) -> dict[str, Any]:
    require_sha(branch_head, "branch_head")
    require_sha(dev_head, "dev_head")
    if replacement_head is not None:
        require_sha(replacement_head, "replacement_head")
    reasons: list[str] = []
    if not TASK_BRANCH.fullmatch(branch) and not allow_legacy_task_branch:
        reasons.append("branch is not a canonical Workflow 3.5 task branch")
    if branch in {"main", "dev"} or any(
        token in branch for token in ("/workflow/", "/skill/", "/tooling/")
    ):
        reasons.append("branch is protected control-plane scope")
    if protected:
        reasons.append("branch is marked protected")
    if open_pr:
        reasons.append("branch still has an open PR")
    reachable_from_dev = is_git_ancestor(repository, branch_head, dev_head)
    reachable_from_replacement = (
        replacement_head is not None
        and is_git_ancestor(repository, branch_head, replacement_head)
    )
    if not reachable_from_dev and not reachable_from_replacement:
        reasons.append("branch head is not retained by dev or replacement head")
    safe = not reasons
    return {
        "status": (
            "DELETE_AFTER_EXPLICIT_AUTHORITY"
            if safe
            else "PRESERVE"
        ),
        "safe_to_delete": safe,
        "branch": branch,
        "branch_head": branch_head,
        "reachable_from_dev": reachable_from_dev,
        "reachable_from_replacement": reachable_from_replacement,
        "legacy_task_branch_explicitly_verified": allow_legacy_task_branch,
        "reasons": reasons,
    }


def normalize_legacy_stage(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    text = re.sub(r"\s+", "-", text)
    aliases = {
        "migration": "migration",
        "migrate": "migration",
        "gate-a": "gate-a",
        "gatea": "gate-a",
        "gate-b": "gate-b",
        "gateb": "gate-b",
        "gate-c": "gate-c",
        "gatec": "gate-c",
        "maintenance": "maintenance",
    }
    return aliases.get(text, "unknown")


def legacy_stage_from_pr(title: str, body: str, branch: str) -> str:
    declarations = re.findall(
        r"(?im)^\s*(?:-\s*)?stage:\s*`?([a-z][a-z _-]*)`?\s*$",
        body,
    )
    for declaration in declarations:
        stage = normalize_legacy_stage(declaration)
        if stage != "unknown":
            return stage
    for label in re.findall(r"(?i)\[(migration|gate[ _-]?[abc])\]", title):
        stage = normalize_legacy_stage(label)
        if stage != "unknown":
            return stage
    lowered = branch.lower()
    if "/not-ready/" in lowered:
        return "migration"
    if "/promote/" in lowered:
        return "gate-c"
    return "unknown"


def legacy_workflow_from_body(body: str) -> str:
    matches = re.findall(r"engineering-workflow/[0-9]+\.[0-9]+\.[0-9]+", body)
    if not matches:
        return "unmarked"
    return matches[-1]


def task_identity_from_files(
    files: list[dict[str, Any]],
) -> tuple[str | None, str | None, str | None, list[str], str]:
    identities: dict[tuple[str, str, str], str] = {}
    roots: set[str] = set()
    locations: set[str] = set()
    for item in files:
        filename = str(item.get("filename") or "")
        match = TASK_DIRECTORY.match(filename)
        if not match:
            continue
        family, location, directory, task_id, task_name, directory_type = (
            match.groups()
        )
        work_type = "pipeline" if family == "pipelines" else "generator"
        if directory_type != work_type:
            continue
        identities[(work_type, task_id, task_name)] = directory
        roots.add(f"{family}/{location}/{directory}")
        locations.add(location)
    if len(identities) != 1:
        return None, None, None, sorted(roots), (
            next(iter(locations)) if len(locations) == 1 else "unknown"
        )
    work_type, task_id, task_name = next(iter(identities))
    return work_type, task_id, task_name, sorted(roots), (
        next(iter(locations)) if len(locations) == 1 else "unknown"
    )


def task_identity_from_body(
    body: str,
) -> tuple[str | None, str | None]:
    matches = re.findall(
        r"\b(Task_[0-9]+|S-[0-9]+)_([a-z0-9_]+)\b",
        body,
    )
    normalized: set[tuple[str, str]] = set()
    for task_id, task_name in matches:
        task_name = re.sub(
            r"_data_(?:pipeline|generator)$",
            "",
            task_name,
        )
        if TASK_NAME.fullmatch(task_name):
            normalized.add((task_id, task_name))
    if len(normalized) != 1:
        return None, None
    return next(iter(normalized))


def build_legacy_pr_snapshot(
    pull: dict[str, Any],
    files: list[dict[str, Any]],
    *,
    github_repository: str,
) -> dict[str, Any]:
    title = str(pull.get("title") or "")
    body = str(pull.get("body") or "")
    branch = str((pull.get("head") or {}).get("ref") or "")
    stage = legacy_stage_from_pr(title, body, branch)
    (
        work_type,
        task_id,
        task_name,
        task_roots,
        task_location,
    ) = task_identity_from_files(files)
    if task_id is None or task_name is None:
        body_id, body_name = task_identity_from_body(body)
        task_id = task_id or body_id
        task_name = task_name or body_name
    contract_work_type = re.findall(
        r"(?im)^\s*(?:-\s*)?work_type:\s*`?(pipeline|generator)`?\s*$",
        body,
    )
    prose_work_type = re.findall(
        r"(?im)^\s*-\s*work type:\s*`?(pipeline|generator)`?\s*$",
        body,
    )
    declared_types = contract_work_type + prose_work_type
    if work_type is None and declared_types:
        work_type = declared_types[-1].lower()
    merged = pull.get("merged_at") is not None
    raw_state = str(pull.get("state") or "").lower()
    state = "merged" if merged else ("closed" if raw_state == "closed" else "open")
    task_scope = (
        work_type in {"pipeline", "generator"}
        and task_id is not None
        and task_name is not None
    )
    implementation_paths = [
        str(item.get("filename") or "")
        for item in files
        if re.search(r"/src/(?:pipeline|generator)/", str(item.get("filename") or ""))
    ]
    return {
        "schema_version": LEGACY_SNAPSHOT_SCHEMA,
        "source": "live-github",
        "collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "github_repository": github_repository,
        "pull_request": {
            "number": int(pull["number"]),
            "url": str(pull.get("html_url") or ""),
            "state": state,
            "draft": bool(pull.get("draft")),
            "base": str((pull.get("base") or {}).get("ref") or ""),
            "base_sha": str((pull.get("base") or {}).get("sha") or "").lower(),
            "head": str((pull.get("head") or {}).get("sha") or "").lower(),
            "branch": branch,
            "owner": str((pull.get("user") or {}).get("login") or ""),
            "title": title,
            "requested_reviewers": [
                str(item.get("login") or "")
                for item in pull.get("requested_reviewers") or []
                if str(item.get("login") or "")
            ],
            "labels": [
                str(item.get("name") or "")
                for item in pull.get("labels") or []
                if str(item.get("name") or "")
            ],
        },
        "scope": "task" if task_scope else "control-plane-or-ambiguous",
        "workflow": legacy_workflow_from_body(body),
        "stage": stage,
        "work_type": work_type,
        "task": (
            {"id": task_id, "name": task_name}
            if task_id is not None and task_name is not None
            else None
        ),
        "task_roots": task_roots,
        "task_location": task_location,
        "implementation_status": (
            "present-in-diff" if implementation_paths else "unknown"
        ),
        "engineering_status": "unknown",
        "full_status": "unknown",
        "replacement": None,
        "legacy_progress_allowed": False,
    }


def legacy_cutover_plan(snapshot: dict[str, Any]) -> dict[str, Any]:
    if snapshot.get("schema_version") != LEGACY_SNAPSHOT_SCHEMA:
        raise ContractError("legacy snapshot schema_version is invalid")
    pull = snapshot.get("pull_request")
    if not isinstance(pull, dict):
        raise ContractError("legacy snapshot pull_request must be an object")
    number = require_integer(
        pull.get("number"),
        "legacy pull_request.number",
        1,
    )
    state = str(pull.get("state") or "")
    if state not in {"open", "closed", "merged"}:
        raise ContractError("legacy pull_request.state is invalid")
    head = require_sha(pull.get("head"), "legacy pull_request.head")
    owner = require_string(pull.get("owner"), "legacy pull_request.owner")
    branch = require_string(pull.get("branch"), "legacy pull_request.branch")
    workflow = require_string(snapshot.get("workflow"), "legacy workflow")
    stage = normalize_legacy_stage(snapshot.get("stage"))
    replacement = snapshot.get("replacement")
    replacement_valid = bool(
        isinstance(replacement, dict) and replacement.get("valid") is True
    )
    if replacement_valid:
        require_integer(
            replacement.get("number"),
            "legacy replacement.number",
            1,
        )
        require_sha(
            replacement.get("head"),
            "legacy replacement.head",
        )

    if snapshot.get("scope") != "task":
        return {
            "workflow": WORKFLOW,
            "legacy_workflow": workflow,
            "pull_request_number": number,
            "legacy_head": head,
            "action": "EXCLUDE_CONTROL_PLANE_OR_INSPECT_AMBIGUITY",
            "external_stage": None,
            "internal_phase": "AGENT_INSPECTION_REQUIRED",
            "legacy_progress_allowed": False,
            "next_actor": "repository-owner-agent",
            "human_technical_action_required": False,
            "replacement": None,
            "old_pr_disposition": "PRESERVE",
            "old_branch_disposition": "PRESERVE",
            "reasons": [
                "repository, workflow, skill, tooling, and ambiguous multi-task PRs are not task cutover inputs"
            ],
        }

    work_type = require_string(snapshot.get("work_type"), "legacy work_type")
    task = snapshot.get("task")
    if not isinstance(task, dict):
        raise ContractError("legacy task identity is missing")
    task_id = require_string(task.get("id"), "legacy task.id")
    task_name = require_string(task.get("name"), "legacy task.name")
    implementation_status = str(snapshot.get("implementation_status") or "unknown")
    engineering_status = str(snapshot.get("engineering_status") or "unknown")
    full_status = str(snapshot.get("full_status") or "unknown")

    action = "AGENT_INSPECTION_REQUIRED"
    external_stage: str | None = None
    internal_phase = "AGENT_INSPECTION_REQUIRED"
    if state == "merged":
        if stage in {"migration", "gate-a"}:
            action = "CONTINUE_GATE_B_FROM_DEV"
            external_stage = "gate-b"
            internal_phase = (
                "IMPLEMENTING"
                if stage == "migration"
                else "VALIDATING"
            )
        elif stage == "gate-b":
            action = "CONTINUE_FULL_FROM_MERGED_GATE_B"
            external_stage = "gate-c"
            internal_phase = "FULL_GENERATING"
        elif stage == "gate-c":
            action = "LEAVE_COMPLETED_UNCHANGED"
            internal_phase = "TASK_COMPLETE"
    elif stage in {"migration", "gate-a", "gate-b"}:
        external_stage = "gate-b"
        if implementation_status == "missing":
            action = "REBUILD_MISSING_IMPLEMENTATION"
            internal_phase = "IMPLEMENTING"
        else:
            action = "CREATE_GATE_B_REPLACEMENT"
            internal_phase = {
                "migration": "IMPORTING",
                "gate-a": "DEFINING_TASK",
                "gate-b": "VALIDATING",
            }[stage]
        if engineering_status in {"failed", "incomplete"}:
            internal_phase = "IMPLEMENTING"
    elif stage == "gate-c" or full_status in {"running", "complete"}:
        action = "CREATE_GATE_C_REPLACEMENT"
        external_stage = "gate-c"
        internal_phase = (
            "FULL_GENERATING"
            if full_status == "running"
            else "FINAL_AUDITING"
        )

    identity = (
        canonical_pr_identity(
            owner=owner,
            work_type=work_type,
            task_id=task_id,
            task_name=task_name,
            stage=external_stage,
        )
        if external_stage in {"gate-b", "gate-c"}
        else None
    )
    if state == "merged":
        old_pr_disposition = "KEEP_MERGED_HISTORY"
    elif state == "closed":
        old_pr_disposition = "KEEP_CLOSED_HISTORY"
    elif replacement_valid:
        old_pr_disposition = "LINK_SUPERSEDED_AND_CLOSE"
    else:
        old_pr_disposition = "PRESERVE_UNTIL_REPLACEMENT_VALID"
    if action == "LEAVE_COMPLETED_UNCHANGED":
        checkpoints: list[str] = []
    elif external_stage == "gate-c":
        checkpoints = ["gate-c-owner", "gate-c-human-evaluator"]
    else:
        checkpoints = [
            "gate-b-owner",
            "gate-b-human-evaluator",
            "gate-c-owner",
            "gate-c-human-evaluator",
        ]
    if old_pr_disposition == "LINK_SUPERSEDED_AND_CLOSE":
        old_pr_operations = [
            "publish exact replacement link",
            "remove requested reviewers",
            "convert to Draft when GitHub permits",
            "close the superseded PR",
        ]
    else:
        old_pr_operations = []
    return {
        "workflow": WORKFLOW,
        "legacy_workflow": workflow,
        "pull_request_number": number,
        "legacy_head": head,
        "legacy_branch": branch,
        "legacy_stage": stage,
        "action": action,
        "external_stage": external_stage,
        "internal_phase": internal_phase,
        "legacy_progress_allowed": False,
        "next_actor": "owner-agent",
        "human_technical_action_required": False,
        "replacement": identity,
        "old_pr_disposition": old_pr_disposition,
        "old_pr_operations": old_pr_operations,
        "old_branch_disposition": (
            "PLAN_EXACT_CLEANUP_AFTER_REPLACEMENT_OR_MERGE"
            if state != "merged"
            else "PLAN_EXACT_CLEANUP_IF_BRANCH_REMAINS"
        ),
        "machine_run_carry_requires_exact_manifest": True,
        "human_decision_carry_allowed": False,
        "required_human_checkpoints": checkpoints,
        "task": {
            "id": task_id,
            "name": task_name,
            "work_type": work_type,
        },
        "reasons": (
            [
                "the old task PR is migration input only and cannot advance under its legacy workflow",
                "the Owner Agent performs all technical migration and repair before the next human HTML checkpoint",
            ]
            if action != "AGENT_INSPECTION_REQUIRED"
            else [
                "the Agent must resolve the task lineage or Stage from live code and history before mutation"
            ]
        ),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"{path} must contain one JSON object")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def require_exact_keys(
    value: Any,
    keys: Iterable[str],
    field: str,
) -> dict[str, Any]:
    expected = set(keys)
    if not isinstance(value, dict):
        raise ContractError(f"{field} must be an object")
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ContractError(f"{field} keys differ: missing={missing} extra={extra}")
    return value


def require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field} must be a non-empty string")
    return value


def require_sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ContractError(f"{field} must be a full lowercase commit SHA")
    return value


def require_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise ContractError(f"{field} must be a lowercase SHA-256")
    return value


def require_integer(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{field} must be an integer >= {minimum}")
    return value


def require_number(value: Any, field: str, minimum: float = 0.0) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ContractError(f"{field} must be a finite number >= {minimum}")
    return float(value)


def require_boolean(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{field} must be boolean")
    return value


def require_timestamp(value: Any, field: str) -> str:
    text = require_string(value, field)
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"{field} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ContractError(f"{field} must include a timezone")
    return text


def require_list(value: Any, field: str, minimum: int = 1) -> list[Any]:
    if not isinstance(value, list) or len(value) < minimum:
        raise ContractError(f"{field} must be a list with at least {minimum} item(s)")
    return value


def validate_check(value: Any, field: str) -> dict[str, Any]:
    check = require_exact_keys(value, ("id", "status", "summary", "evidence"), field)
    identifier = require_string(check["id"], f"{field}.id")
    if not CHECK_ID.fullmatch(identifier):
        raise ContractError(f"{field}.id is not canonical")
    if check["status"] not in {"PASS", "FAIL"}:
        raise ContractError(f"{field}.status must be PASS or FAIL")
    require_string(check["summary"], f"{field}.summary")
    if not isinstance(check["evidence"], (dict, list)) or not check["evidence"]:
        raise ContractError(f"{field}.evidence must be non-empty structured evidence")
    return check


def _metadata_validator(repository: Path):
    module_path = repository / "reference/metadata_contract/core/base.py"
    if not module_path.is_file():
        raise ContractError(f"canonical Metadata validator is missing: {module_path}")
    spec = importlib.util.spec_from_file_location("tv2v_metadata_contract", module_path)
    if spec is None or spec.loader is None:
        raise ContractError("cannot load canonical Metadata validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_metadata


def validate_file_record(value: Any, field: str) -> dict[str, Any]:
    record = require_exact_keys(value, ("bytes", "sha256"), field)
    require_integer(record["bytes"], f"{field}.bytes", 1)
    require_digest(record["sha256"], f"{field}.sha256")
    return record


def validate_media_record(value: Any, field: str) -> dict[str, Any]:
    record = require_exact_keys(
        value,
        ("url", "sha256", "bytes", "width", "height", "fps", "num_frames"),
        field,
    )
    media_url = require_string(record["url"], f"{field}.url")
    if not media_url.startswith(("http://", "https://")):
        raise ContractError(f"{field}.url must use HTTP(S)")
    require_digest(record["sha256"], f"{field}.sha256")
    require_integer(record["bytes"], f"{field}.bytes", 1)
    require_integer(record["width"], f"{field}.width", 1)
    require_integer(record["height"], f"{field}.height", 1)
    if (
        isinstance(record["fps"], bool)
        or not isinstance(record["fps"], (int, float))
        or record["fps"] <= 0
    ):
        raise ContractError(f"{field}.fps must be positive")
    require_integer(record["num_frames"], f"{field}.num_frames", 1)
    return record


def validate_sample(
    value: Any,
    *,
    index: int,
    expected_task_id: str,
    expected_task_name: str,
    expected_commit: str,
    expected_pipeline_name: str,
    expected_pipeline_version: str,
    metadata_validator,
) -> dict[str, Any]:
    field = f"samples[{index}]"
    sample = require_exact_keys(
        value,
        (
            "sample_id",
            "strata",
            "selection_reason",
            "viewing_cues",
            "source",
            "prompt",
            "metadata",
            "metadata_text",
            "files",
            "media",
            "automated_checks",
        ),
        field,
    )
    sample_id = require_string(sample["sample_id"], f"{field}.sample_id")
    strata = require_list(sample["strata"], f"{field}.strata")
    if any(not isinstance(item, str) or not item.strip() for item in strata):
        raise ContractError(f"{field}.strata entries must be non-empty strings")
    if len(strata) != len(set(strata)):
        raise ContractError(f"{field}.strata contains duplicates")
    require_string(sample["selection_reason"], f"{field}.selection_reason")
    cues = require_list(sample["viewing_cues"], f"{field}.viewing_cues")
    if len(cues) > 3:
        raise ContractError(f"{field}.viewing_cues permits at most three cues")
    if any(not isinstance(item, str) or not item.strip() for item in cues):
        raise ContractError(f"{field}.viewing_cues entries must be non-empty strings")

    source = require_exact_keys(
        sample["source"],
        ("dataset", "sample_id", "uri"),
        f"{field}.source",
    )
    for key in source:
        require_string(source[key], f"{field}.source.{key}")
    prompt = require_string(sample["prompt"], f"{field}.prompt")

    files = require_exact_keys(sample["files"], EXPECTED_FILES, f"{field}.files")
    for filename in EXPECTED_FILES:
        validate_file_record(files[filename], f"{field}.files.{filename}")
    prompt_bytes = prompt.encode("utf-8")
    if files["prompt.txt"]["bytes"] != len(prompt_bytes):
        raise ContractError(f"{field}: prompt.txt byte count differs from exact prompt")
    if files["prompt.txt"]["sha256"] != hashlib.sha256(prompt_bytes).hexdigest():
        raise ContractError(f"{field}: prompt.txt SHA-256 differs from exact prompt")

    media = require_exact_keys(sample["media"], ("input", "target"), f"{field}.media")
    for role in ("input", "target"):
        item = validate_media_record(media[role], f"{field}.media.{role}")
        file_record = files[f"{role}_video.mp4"]
        if item["sha256"] != file_record["sha256"] or item["bytes"] != file_record["bytes"]:
            raise ContractError(f"{field}: {role} media and file identity differ")

    metadata = sample["metadata"]
    if not isinstance(metadata, dict):
        raise ContractError(f"{field}.metadata must be an object")
    metadata_text = require_string(
        sample["metadata_text"], f"{field}.metadata_text"
    )
    metadata_bytes = metadata_text.encode("utf-8")
    if files["metadata.json"]["bytes"] != len(metadata_bytes):
        raise ContractError(
            f"{field}: metadata.json byte count differs from exact metadata_text"
        )
    if (
        files["metadata.json"]["sha256"]
        != hashlib.sha256(metadata_bytes).hexdigest()
    ):
        raise ContractError(
            f"{field}: metadata.json SHA-256 differs from exact metadata_text"
        )
    try:
        parsed_metadata = json.loads(metadata_text)
    except json.JSONDecodeError as error:
        raise ContractError(f"{field}.metadata_text is invalid JSON: {error}") from error
    if parsed_metadata != metadata:
        raise ContractError(f"{field}: metadata_text differs from metadata object")
    try:
        metadata_validator(
            metadata,
            sample_id=sample_id,
            expected_commit=expected_commit,
            require_1_2=True,
        )
    except ValueError as error:
        raise ContractError(f"{field}.metadata: {error}") from error
    if metadata["task"]["id"] != expected_task_id:
        raise ContractError(f"{field}: metadata task ID differs from evidence task")
    if metadata["task"]["name"] != expected_task_name:
        raise ContractError(f"{field}: metadata task name differs from evidence task")
    if metadata["pipeline"]["name"] != expected_pipeline_name:
        raise ContractError(f"{field}: metadata pipeline name differs from evidence")
    if metadata["pipeline"]["version"] != expected_pipeline_version:
        raise ContractError(f"{field}: metadata pipeline version differs from evidence")
    if metadata["source"]["dataset"] != source["dataset"]:
        raise ContractError(f"{field}: source dataset differs from metadata")
    if metadata["source"]["sample_id"] != source["sample_id"]:
        raise ContractError(f"{field}: source sample ID differs from metadata")
    if metadata["source"]["uri"] != source["uri"]:
        raise ContractError(f"{field}: source URI differs from metadata")
    for role in ("input", "target"):
        declared = metadata["media"][role]
        observed = media[role]
        for key in ("width", "height", "fps", "num_frames"):
            if declared[key] != observed[key]:
                raise ContractError(
                    f"{field}: metadata.media.{role}.{key} differs from evidence"
                )

    checks = require_list(sample["automated_checks"], f"{field}.automated_checks")
    seen_checks: set[str] = set()
    for check_index, check in enumerate(checks):
        valid = validate_check(check, f"{field}.automated_checks[{check_index}]")
        if valid["id"] in seen_checks:
            raise ContractError(f"{field}.automated_checks contains duplicate IDs")
        seen_checks.add(valid["id"])
    return sample


def generation_run_id(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(manifest["identity"])).hexdigest()


def validate_generation_run_manifest(
    value: dict[str, Any],
    *,
    expected_stage: str | None = None,
    expected_work_type: str | None = None,
    expected_task: dict[str, Any] | None = None,
    expected_commit: str | None = None,
    expected_tree_digest: str | None = None,
    expected_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "run_scope",
            "work_type",
            "task",
            "identity",
            "environment",
            "sources",
            "invocation",
            "outputs",
            "reproducibility",
            "created_at_utc",
            "generation_run_id",
            "manifest_digest",
        ),
        "generation run manifest",
    )
    if manifest["schema_version"] != GENERATION_RUN_SCHEMA:
        raise ContractError("generation run schema_version is invalid")
    if manifest["workflow"] != WORKFLOW:
        raise ContractError("generation run workflow is invalid")
    run_scope = manifest["run_scope"]
    if run_scope not in {"validation", "full"}:
        raise ContractError("generation run run_scope is invalid")
    if expected_stage is not None:
        expected_scope = "validation" if expected_stage == "gate-b" else "full"
        if run_scope != expected_scope:
            raise ContractError("generation run scope differs from Stage")
    if manifest["work_type"] not in {"pipeline", "generator"}:
        raise ContractError("generation run work_type is invalid")
    if expected_work_type is not None and manifest["work_type"] != expected_work_type:
        raise ContractError("generation run work_type differs from evidence")

    task = require_exact_keys(
        manifest["task"],
        ("id", "name", "root"),
        "generation run.task",
    )
    for key in task:
        require_string(task[key], f"generation run.task.{key}")
    if expected_task is not None and task != expected_task:
        raise ContractError("generation run task differs from evidence")

    identity = require_exact_keys(
        manifest["identity"],
        (
            "code_commit",
            "task_tree_sha256",
            "dependency_lock_sha256",
            "container_image_digest",
            "source_inventory_sha256",
            "entrypoint",
            "arguments",
            "config_sha256",
            "seed",
            "order",
        ),
        "generation run.identity",
    )
    commit = require_sha(identity["code_commit"], "generation run.identity.code_commit")
    tree_digest = require_digest(
        identity["task_tree_sha256"],
        "generation run.identity.task_tree_sha256",
    )
    dependency_lock = identity["dependency_lock_sha256"]
    container_image = identity["container_image_digest"]
    if dependency_lock is not None:
        require_digest(
            dependency_lock,
            "generation run.identity.dependency_lock_sha256",
        )
    if container_image is not None:
        text = require_string(
            container_image,
            "generation run.identity.container_image_digest",
        )
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", text):
            raise ContractError(
                "generation run.identity.container_image_digest is invalid"
            )
    if dependency_lock is None and container_image is None:
        raise ContractError(
            "generation run identity requires a dependency lock or container digest"
        )
    require_digest(
        identity["source_inventory_sha256"],
        "generation run.identity.source_inventory_sha256",
    )
    entrypoint = require_string(
        identity["entrypoint"],
        "generation run.identity.entrypoint",
    )
    if entrypoint.startswith(("/", "~")) or ".." in Path(entrypoint).parts:
        raise ContractError("generation run entrypoint must be repository-relative")
    arguments = identity["arguments"]
    if not isinstance(arguments, list) or any(
        not isinstance(item, str) for item in arguments
    ):
        raise ContractError("generation run identity.arguments must be a string list")
    require_digest(identity["config_sha256"], "generation run.identity.config_sha256")
    if not (
        identity["seed"] is None
        or isinstance(identity["seed"], str)
        or (
            isinstance(identity["seed"], int)
            and not isinstance(identity["seed"], bool)
        )
    ):
        raise ContractError("generation run identity.seed is invalid")
    require_string(identity["order"], "generation run.identity.order")
    if expected_commit is not None and commit != expected_commit:
        raise ContractError("generation run code commit differs from evidence")
    if expected_tree_digest is not None and tree_digest != expected_tree_digest:
        raise ContractError("generation run task tree differs from evidence")

    environment = require_exact_keys(
        manifest["environment"],
        ("python", "ffmpeg", "tools"),
        "generation run.environment",
    )
    require_string(environment["python"], "generation run.environment.python")
    require_string(environment["ffmpeg"], "generation run.environment.ffmpeg")
    if not isinstance(environment["tools"], dict) or not environment["tools"]:
        raise ContractError("generation run.environment.tools must be non-empty")
    for name, version in environment["tools"].items():
        require_string(name, "generation run.environment.tools key")
        require_string(version, f"generation run.environment.tools.{name}")

    sources = require_exact_keys(
        manifest["sources"],
        ("inventory_uri", "inventory_sha256", "object_count", "total_bytes", "versioned"),
        "generation run.sources",
    )
    require_string(sources["inventory_uri"], "generation run.sources.inventory_uri")
    inventory_digest = require_digest(
        sources["inventory_sha256"],
        "generation run.sources.inventory_sha256",
    )
    if inventory_digest != identity["source_inventory_sha256"]:
        raise ContractError("generation run source inventory digests differ")
    require_integer(sources["object_count"], "generation run.sources.object_count", 1)
    require_integer(sources["total_bytes"], "generation run.sources.total_bytes", 1)
    if require_boolean(
        sources["versioned"],
        "generation run.sources.versioned",
    ) is not True:
        raise ContractError("generation run.sources.versioned must equal true")

    invocation = require_exact_keys(
        manifest["invocation"],
        ("command", "config", "credentials_mode"),
        "generation run.invocation",
    )
    require_string(invocation["command"], "generation run.invocation.command")
    if not isinstance(invocation["config"], dict):
        raise ContractError("generation run.invocation.config must be an object")
    if (
        hashlib.sha256(canonical_json(invocation["config"])).hexdigest()
        != identity["config_sha256"]
    ):
        raise ContractError("generation run invocation config digest differs")
    if invocation["credentials_mode"] != "environment":
        raise ContractError(
            "generation run credentials_mode must equal environment"
        )

    outputs = require_exact_keys(
        manifest["outputs"],
        (
            "s3_prefix",
            "sample_count",
            "payload_object_count",
            "payload_bytes",
            "inventory_uri",
            "inventory_sha256",
        ),
        "generation run.outputs",
    )
    output_prefix = require_string(
        outputs["s3_prefix"],
        "generation run.outputs.s3_prefix",
    )
    if not output_prefix.startswith("s3://") or not output_prefix.endswith("/"):
        raise ContractError("generation run output prefix must be an S3 URI")
    if run_scope == "full":
        expected_final_prefix = canonical_final_prefix(
            task["id"],
            task["name"],
        )
        if output_prefix != expected_final_prefix:
            raise ContractError(
                "generation run Full output prefix must equal canonical Final "
                f"{expected_final_prefix}"
            )
    require_integer(outputs["sample_count"], "generation run.outputs.sample_count", 1)
    require_integer(
        outputs["payload_object_count"],
        "generation run.outputs.payload_object_count",
        4,
    )
    require_integer(outputs["payload_bytes"], "generation run.outputs.payload_bytes", 1)
    require_string(outputs["inventory_uri"], "generation run.outputs.inventory_uri")
    require_digest(
        outputs["inventory_sha256"],
        "generation run.outputs.inventory_sha256",
    )
    if expected_data is not None:
        expected_outputs = {
            "s3_prefix": expected_data["s3_prefix"],
            "sample_count": expected_data["sample_count"],
            "payload_object_count": expected_data["payload_object_count"],
            "payload_bytes": expected_data["payload_bytes"],
        }
        for key, expected in expected_outputs.items():
            if outputs[key] != expected:
                raise ContractError(
                    f"generation run outputs.{key} differs from evidence"
                )

    reproducibility = require_exact_keys(
        manifest["reproducibility"],
        (
            "resume_verified",
            "no_overwrite_verified",
            "clean_checkout_verified",
            "equivalence",
            "audit_uri",
            "audit_sha256",
        ),
        "generation run.reproducibility",
    )
    for key in (
        "resume_verified",
        "no_overwrite_verified",
        "clean_checkout_verified",
    ):
        if require_boolean(
            reproducibility[key],
            f"generation run.reproducibility.{key}",
        ) is not True:
            raise ContractError(
                f"generation run.reproducibility.{key} must equal true"
            )
    if reproducibility["equivalence"] not in {
        "byte-identical",
        "decoded-frame-identical",
    }:
        raise ContractError("generation run reproducibility.equivalence is invalid")
    require_string(
        reproducibility["audit_uri"],
        "generation run.reproducibility.audit_uri",
    )
    require_digest(
        reproducibility["audit_sha256"],
        "generation run.reproducibility.audit_sha256",
    )
    require_timestamp(manifest["created_at_utc"], "generation run.created_at_utc")
    run_id = require_digest(
        manifest["generation_run_id"],
        "generation run.generation_run_id",
    )
    if run_id != generation_run_id(manifest):
        raise ContractError("generation_run_id differs from canonical identity")
    manifest_digest = require_digest(
        manifest["manifest_digest"],
        "generation run.manifest_digest",
    )
    if manifest_digest != record_digest(manifest, "manifest_digest"):
        raise ContractError("generation run manifest_digest differs")
    return manifest


def validate_evidence(
    value: dict[str, Any],
    *,
    repository: Path,
    contract_repository: Path | None = None,
    require_all_pass: bool = True,
) -> dict[str, Any]:
    trusted_contract_repository = contract_repository or repository
    evidence = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "stage",
            "work_type",
            "human_evaluator_login",
            "task",
            "pull_request",
            "code",
            "data",
            "generation_run",
            "samples",
            "coverage",
            "automated_checks",
            "presentation",
            "audit",
            "generated_at_utc",
            "evidence_digest",
        ),
        "evidence",
    )
    if evidence["schema_version"] != EVIDENCE_SCHEMA:
        raise ContractError("evidence schema_version is not tv2v-stage-evidence/1")
    if evidence["workflow"] != WORKFLOW:
        raise ContractError(f"evidence workflow must equal {WORKFLOW}")
    stage = evidence["stage"]
    if stage not in {"gate-b", "gate-c"}:
        raise ContractError("evidence stage must be gate-b or gate-c")
    work_type = evidence["work_type"]
    if work_type not in {"pipeline", "generator"}:
        raise ContractError("evidence work_type must be pipeline or generator")
    evaluator_login = require_string(
        evidence["human_evaluator_login"], "human_evaluator_login"
    )
    validate_evaluator_assignment(
        evaluator_login,
        contract_repository=trusted_contract_repository,
        new_assignment=False,
    )

    task = require_exact_keys(evidence["task"], ("id", "name", "root"), "task")
    if not isinstance(task["id"], str) or not TASK_ID.fullmatch(task["id"]):
        raise ContractError("task.id must be Task_<number> or S-<number>")
    require_string(task["name"], "task.name")
    root = require_string(task["root"], "task.root")
    prefix = "pipelines/" if work_type == "pipeline" else "generators/"
    if not TASK_ROOT.fullmatch(root) or not root.startswith(prefix):
        raise ContractError("task.root does not match work_type or is unsafe")
    if not Path(root).name.startswith(f"{task['id']}_"):
        raise ContractError("task.root basename does not match task.id")
    expected_location = "/not_ready/" if stage == "gate-b" else "/ready/"
    if expected_location not in f"/{root}/":
        raise ContractError(f"{stage} task.root must use {expected_location.strip('/')}")

    pull_request = require_exact_keys(
        evidence["pull_request"],
        ("number", "base_branch", "base_sha"),
        "pull_request",
    )
    require_integer(pull_request["number"], "pull_request.number", 1)
    if pull_request["base_branch"] != "dev":
        raise ContractError("pull_request.base_branch must equal dev")
    require_sha(pull_request["base_sha"], "pull_request.base_sha")

    code = require_exact_keys(
        evidence["code"],
        (
            "producing_commit",
            "generation_commit",
            "generation_task_root",
            "generation_tree_sha256",
            "pipeline_name",
            "pipeline_version",
            "relevant_paths",
            "relevant_tree_sha256",
        ),
        "code",
    )
    producing_commit = require_sha(code["producing_commit"], "code.producing_commit")
    if stage == "gate-b":
        if code["generation_commit"] is not None:
            raise ContractError("Gate B code.generation_commit must be null")
        if code["generation_task_root"] is not None:
            raise ContractError("Gate B code.generation_task_root must be null")
        if code["generation_tree_sha256"] is not None:
            raise ContractError("Gate B code.generation_tree_sha256 must be null")
        metadata_commit = producing_commit
        run_task = task
        run_tree_digest = None
    else:
        metadata_commit = require_sha(
            code["generation_commit"], "code.generation_commit"
        )
        generation_task_root = require_string(
            code["generation_task_root"],
            "code.generation_task_root",
        )
        if (
            not TASK_ROOT.fullmatch(generation_task_root)
            or "/not_ready/" not in f"/{generation_task_root}/"
            or Path(generation_task_root).name != Path(root).name
            or Path(generation_task_root).parts[0] != Path(root).parts[0]
        ):
            raise ContractError(
                "Gate C generation_task_root must be the same task under not_ready"
            )
        run_tree_digest = require_digest(
            code["generation_tree_sha256"],
            "code.generation_tree_sha256",
        )
        observed_generation_tree = git_tree_digest(
            repository,
            metadata_commit,
            [generation_task_root],
        )
        if observed_generation_tree != run_tree_digest:
            raise ContractError(
                "code.generation_tree_sha256 differs from generation commit task tree"
            )
        run_task = {
            "id": task["id"],
            "name": task["name"],
            "root": generation_task_root,
        }
    require_string(code["pipeline_name"], "code.pipeline_name")
    require_string(code["pipeline_version"], "code.pipeline_version")
    relevant_paths = require_list(code["relevant_paths"], "code.relevant_paths")
    if relevant_paths != [root]:
        raise ContractError("code.relevant_paths must contain exactly task.root")
    relevant_tree_digest = require_digest(
        code["relevant_tree_sha256"], "code.relevant_tree_sha256"
    )
    producing_tree_digest = git_tree_digest(
        repository,
        producing_commit,
        relevant_paths,
    )
    if producing_tree_digest != relevant_tree_digest:
        raise ContractError(
            "code.relevant_tree_sha256 differs from producing_commit task tree"
        )

    data = require_exact_keys(
        evidence["data"],
        (
            "scope",
            "s3_prefix",
            "review_s3_prefix",
            "sample_count",
            "payload_object_count",
            "payload_bytes",
            "auxiliary_object_count",
            "expected_full_units",
            "dataset_identity",
        ),
        "data",
    )
    expected_scope = "validation" if stage == "gate-b" else "final"
    if data["scope"] != expected_scope:
        raise ContractError(f"{stage} data.scope must equal {expected_scope}")
    s3_prefix = require_string(data["s3_prefix"], "data.s3_prefix")
    if not s3_prefix.startswith("s3://") or not s3_prefix.endswith("/"):
        raise ContractError("data.s3_prefix must be a slash-terminated S3 URI")
    review_s3_prefix = require_string(
        data["review_s3_prefix"], "data.review_s3_prefix"
    )
    raw_generation_run = evidence["generation_run"]
    if not isinstance(raw_generation_run, dict):
        raise ContractError("generation_run must be an object")
    raw_run_id = require_digest(
        raw_generation_run.get("generation_run_id"),
        "generation_run.generation_run_id",
    )
    expected_review_suffix = f"/runs/{raw_run_id}/{stage}/"
    if (
        not review_s3_prefix.startswith("s3://__OMNI_TV2V_BUCKET__/validation/")
        or not review_s3_prefix.endswith(expected_review_suffix)
    ):
        raise ContractError(
            "data.review_s3_prefix must bind the generation run and Stage"
        )
    if stage == "gate-b" and s3_prefix != review_s3_prefix:
        raise ContractError("Gate B s3_prefix and review_s3_prefix must match")
    if stage == "gate-c":
        expected_final_prefix = canonical_final_prefix(
            task["id"],
            task["name"],
        )
        if s3_prefix != expected_final_prefix:
            raise ContractError(
                "Gate C data.s3_prefix must equal canonical Final "
                f"{expected_final_prefix}"
            )
    sample_count = require_integer(data["sample_count"], "data.sample_count", 1)
    payload_object_count = require_integer(
        data["payload_object_count"], "data.payload_object_count", 4
    )
    if payload_object_count != sample_count * 4:
        raise ContractError("data.payload_object_count must equal sample_count * 4")
    require_integer(data["payload_bytes"], "data.payload_bytes", 1)
    require_integer(
        data["auxiliary_object_count"], "data.auxiliary_object_count", 0
    )
    expected_units = require_exact_keys(
        data["expected_full_units"],
        ("count", "derivation"),
        "data.expected_full_units",
    )
    require_integer(expected_units["count"], "data.expected_full_units.count", 1)
    require_string(
        expected_units["derivation"], "data.expected_full_units.derivation"
    )
    if stage == "gate-b":
        if data["dataset_identity"] is not None:
            raise ContractError("Gate B data.dataset_identity must be null")
    else:
        require_string(data["dataset_identity"], "data.dataset_identity")

    validate_generation_run_manifest(
        evidence["generation_run"],
        expected_stage=stage,
        expected_work_type=work_type,
        expected_task=run_task,
        expected_commit=metadata_commit,
        expected_tree_digest=run_tree_digest or relevant_tree_digest,
        expected_data=data,
    )

    metadata_validator = _metadata_validator(trusted_contract_repository)
    samples = require_list(evidence["samples"], "samples")
    if stage == "gate-b" and len(samples) != sample_count:
        raise ContractError("Gate B reviewed samples must equal Validation sample_count")
    if stage == "gate-c" and len(samples) > sample_count:
        raise ContractError("Gate C reviewed samples exceed Final sample_count")
    sample_ids: list[str] = []
    fingerprints: list[str] = []
    valid_samples: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        valid = validate_sample(
            sample,
            index=index,
            expected_task_id=task["id"],
            expected_task_name=task["name"],
            expected_commit=metadata_commit,
            expected_pipeline_name=code["pipeline_name"],
            expected_pipeline_version=code["pipeline_version"],
            metadata_validator=metadata_validator,
        )
        sample_ids.append(valid["sample_id"])
        fingerprints.append(valid["metadata"]["identity"]["sample_fingerprint"])
        valid_samples.append(valid)
    if len(sample_ids) != len(set(sample_ids)):
        raise ContractError("evidence contains duplicate sample IDs")
    if len(fingerprints) != len(set(fingerprints)):
        raise ContractError("evidence contains duplicate sample fingerprints")
    if stage == "gate-b":
        observed_payload_bytes = sum(
            int(record["bytes"])
            for sample in valid_samples
            for record in sample["files"].values()
        )
        if observed_payload_bytes != data["payload_bytes"]:
            raise ContractError(
                "Gate B data.payload_bytes differs from reviewed four-file payloads"
            )

    coverage = require_list(evidence["coverage"], "coverage")
    coverage_names: set[str] = set()
    coverage_union: set[str] = set()
    coverage_members: dict[str, set[str]] = {}
    for index, item in enumerate(coverage):
        field = f"coverage[{index}]"
        record = require_exact_keys(item, ("stratum", "count", "sample_ids"), field)
        stratum = require_string(record["stratum"], f"{field}.stratum")
        if stratum in coverage_names:
            raise ContractError("coverage contains duplicate strata")
        coverage_names.add(stratum)
        members = require_list(record["sample_ids"], f"{field}.sample_ids")
        if any(not isinstance(member, str) or member not in sample_ids for member in members):
            raise ContractError(f"{field}.sample_ids contains an unknown sample")
        if len(members) != len(set(members)):
            raise ContractError(f"{field}.sample_ids contains duplicates")
        if require_integer(record["count"], f"{field}.count", 1) != len(members):
            raise ContractError(f"{field}.count differs from sample_ids")
        coverage_union.update(members)
        coverage_members[stratum] = set(members)
    if coverage_union != set(sample_ids):
        raise ContractError("coverage does not cover every reviewed sample")
    for sample in valid_samples:
        for stratum in sample["strata"]:
            if sample["sample_id"] not in coverage_members.get(stratum, set()):
                raise ContractError(
                    f"{sample['sample_id']}: stratum is not represented in coverage"
                )

    checks = require_list(evidence["automated_checks"], "automated_checks")
    check_ids: set[str] = set()
    observed_checks: list[dict[str, Any]] = []
    for index, check in enumerate(checks):
        valid = validate_check(check, f"automated_checks[{index}]")
        if valid["id"] in check_ids:
            raise ContractError("automated_checks contains duplicate IDs")
        check_ids.add(valid["id"])
        observed_checks.append(valid)
    contract_path = (
        trusted_contract_repository
        / "reference/workflow_contract/workflow-3.5.0-stage-contract.json"
    )
    contract = load_json(contract_path)
    if (
        contract.get("schema_version") != "tv2v-workflow-stage-contract/2"
        or contract.get("workflow") != WORKFLOW
    ):
        raise ContractError("Workflow 3.5 Stage contract is missing or incompatible")
    required_checks = set(
        contract.get("stage_evidence", {})
        .get(stage, {})
        .get("required_machine_checks", [])
    )
    missing_checks = sorted(required_checks - check_ids)
    if missing_checks:
        raise ContractError(f"required Stage checks are missing: {missing_checks}")
    all_checks = observed_checks + [
        check
        for sample in valid_samples
        for check in sample["automated_checks"]
    ]
    failures = [check["id"] for check in all_checks if check["status"] != "PASS"]
    if require_all_pass and failures:
        raise ContractError(f"automated checks failed: {sorted(failures)}")

    presentation = require_exact_keys(
        evidence["presentation"],
        ("playback_mode", "privacy_mode", "task_summary", "review_question"),
        "presentation",
    )
    if presentation["playback_mode"] not in {"continuation", "synchronized"}:
        raise ContractError("presentation.playback_mode is invalid")
    if presentation["privacy_mode"] not in {
        "public",
        "restricted",
        "redacted-proxy",
    }:
        raise ContractError("presentation.privacy_mode is invalid")
    require_string(presentation["task_summary"], "presentation.task_summary")
    require_string(presentation["review_question"], "presentation.review_question")

    audit = require_exact_keys(evidence["audit"], ("report_uri", "sha256"), "audit")
    report_uri = require_string(audit["report_uri"], "audit.report_uri")
    if not report_uri.startswith(("s3://", "http://", "https://")):
        raise ContractError("audit.report_uri must use S3 or HTTP(S)")
    require_digest(audit["sha256"], "audit.sha256")
    require_timestamp(evidence["generated_at_utc"], "generated_at_utc")
    digest = require_digest(evidence["evidence_digest"], "evidence_digest")
    if digest != record_digest(evidence, "evidence_digest"):
        raise ContractError("evidence_digest does not match canonical evidence")
    return evidence


def git_output(repository: Path, args: list[str], *, text: bool = True):
    try:
        return subprocess.run(
            ["git", "-C", str(repository), *args],
            check=True,
            capture_output=True,
            text=text,
        ).stdout
    except subprocess.CalledProcessError as error:
        stderr = (
            error.stderr.strip()
            if isinstance(error.stderr, str)
            else error.stderr.decode("utf-8", "replace").strip()
        )
        raise ContractError(f"git {' '.join(args)} failed: {stderr}") from error


def verify_file_at_commit(
    repository: Path,
    path: Path,
    commit: str,
    *,
    field: str,
) -> str:
    repository_root = repository.resolve()
    candidate = path if path.is_absolute() else repository_root / path
    try:
        relative = candidate.resolve().relative_to(repository_root)
    except ValueError as error:
        raise ContractError(
            f"{field} must be a repository-relative committed file"
        ) from error
    relative_text = relative.as_posix()
    committed = git_output(
        repository_root,
        ["show", f"{commit}:{relative_text}"],
        text=False,
    )
    try:
        local = candidate.read_bytes()
    except OSError as error:
        raise ContractError(f"cannot read {field}: {error}") from error
    if local != committed:
        raise ContractError(f"{field} differs from live exact-head Git blob")
    return relative_text


def git_tree_digest(repository: Path, commit: str, paths: list[str]) -> str:
    require_sha(commit, "tree commit")
    if not paths:
        raise ContractError("tree digest requires at least one path")
    output = git_output(
        repository,
        ["ls-tree", "-r", "--full-tree", "-z", commit, "--", *paths],
        text=False,
    )
    records = []
    for raw in output.split(b"\0"):
        if not raw:
            continue
        header, path_bytes = raw.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split()
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path_bytes.decode("utf-8"),
            }
        )
    if not records:
        raise ContractError(f"tree digest paths are empty at {commit}: {paths}")
    return hashlib.sha256(canonical_json(records)).hexdigest()


def git_is_ancestor(repository: Path, ancestor: str, descendant: str) -> bool:
    ancestor = require_sha(ancestor, "ancestor")
    descendant = require_sha(descendant, "descendant")
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "merge-base",
            "--is-ancestor",
            ancestor,
            descendant,
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def verify_repository_binding(
    evidence: dict[str, Any],
    *,
    repository: Path,
    current_head: str,
) -> dict[str, Any]:
    current_head = require_sha(current_head, "current_head")
    code = evidence["code"]
    producing = code["producing_commit"]
    base_sha = evidence["pull_request"]["base_sha"]
    for ancestor, label in ((base_sha, "base_sha"), (producing, "producing_commit")):
        result = subprocess.run(
            ["git", "-C", str(repository), "merge-base", "--is-ancestor", ancestor, current_head],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise ContractError(f"{label} is not an ancestor of current_head")
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "merge-base",
            "--is-ancestor",
            base_sha,
            producing,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ContractError("base_sha is not an ancestor of producing_commit")
    if evidence["stage"] == "gate-c":
        generation = code["generation_commit"]
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "merge-base",
                "--is-ancestor",
                generation,
                current_head,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise ContractError("generation_commit is not an ancestor of current_head")
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "merge-base",
                "--is-ancestor",
                generation,
                base_sha,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise ContractError(
                "generation_commit is not an ancestor of Gate C base_sha"
            )
        observed_generation_tree = git_tree_digest(
            repository,
            generation,
            [code["generation_task_root"]],
        )
        if observed_generation_tree != code["generation_tree_sha256"]:
            raise ContractError(
                "generation_commit task tree differs from Gate C evidence"
            )
    paths = code["relevant_paths"]
    producing_digest = git_tree_digest(repository, producing, paths)
    current_digest = git_tree_digest(repository, current_head, paths)
    expected = code["relevant_tree_sha256"]
    if producing_digest != expected:
        raise ContractError("producing_commit relevant tree differs from evidence")
    if current_digest != expected:
        raise ContractError("current_head changes the evidence-relevant task tree")
    return {
        "current_head": current_head,
        "producing_commit": producing,
        "relevant_tree_sha256": expected,
        "content_equivalent": True,
    }


def validate_publication(
    value: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    publication = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "stage",
            "pull_request_number",
            "producing_commit",
            "evidence_digest",
            "hosted_url",
            "html_sha256",
            "html_bytes",
            "resource_count",
            "resources_sha256",
            "http_verification_digest",
            "http_verified",
            "verified_at_utc",
            "publication_digest",
        ),
        "publication",
    )
    if publication["schema_version"] != PUBLICATION_SCHEMA:
        raise ContractError("publication schema_version is invalid")
    if publication["workflow"] != WORKFLOW:
        raise ContractError("publication workflow is invalid")
    expected_pairs = {
        "stage": evidence["stage"],
        "pull_request_number": evidence["pull_request"]["number"],
        "producing_commit": evidence["code"]["producing_commit"],
        "evidence_digest": evidence["evidence_digest"],
    }
    for key, expected in expected_pairs.items():
        if publication[key] != expected:
            raise ContractError(f"publication.{key} does not match evidence")
    hosted_url = require_string(publication["hosted_url"], "publication.hosted_url")
    if not hosted_url.startswith(("http://", "https://")):
        raise ContractError("publication.hosted_url must use HTTP(S)")
    require_digest(publication["html_sha256"], "publication.html_sha256")
    require_integer(publication["html_bytes"], "publication.html_bytes", 1)
    require_integer(publication["resource_count"], "publication.resource_count", 1)
    require_digest(publication["resources_sha256"], "publication.resources_sha256")
    require_digest(
        publication["http_verification_digest"],
        "publication.http_verification_digest",
    )
    if publication["http_verified"] is not True:
        raise ContractError("publication.http_verified must be true")
    require_timestamp(publication["verified_at_utc"], "publication.verified_at_utc")
    digest = require_digest(
        publication["publication_digest"], "publication.publication_digest"
    )
    if digest != record_digest(publication, "publication_digest"):
        raise ContractError("publication_digest does not match canonical receipt")
    return publication


def validate_publication_bundle(
    publication: dict[str, Any],
    http_report: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    validate_publication(publication, evidence)
    expected_records = resource_records(
        evidence,
        publication["hosted_url"],
        publication["html_sha256"],
        publication["html_bytes"],
    )
    validate_http_verification(
        http_report,
        evidence,
        expected_records=expected_records,
        hosted_url=publication["hosted_url"],
    )
    expected_pairs = {
        "http_verification_digest": http_report["verification_digest"],
        "resource_count": len(expected_records),
        "resources_sha256": hashlib.sha256(
            canonical_json(expected_records)
        ).hexdigest(),
        "verified_at_utc": http_report["completed_at_utc"],
    }
    for key, expected in expected_pairs.items():
        if publication[key] != expected:
            raise ContractError(
                f"publication.{key} does not match HTTP verification report"
            )
    return publication


def validate_playback_exception(value: Any, *, field: str) -> dict[str, Any]:
    exception = require_exact_keys(value, ("kind", "input", "target"), field)
    if exception["kind"] != PLAYBACK_EXCEPTION_KIND:
        raise ContractError(f"{field}.kind must equal {PLAYBACK_EXCEPTION_KIND}")
    for media_role in ("input", "target"):
        telemetry = require_exact_keys(
            exception[media_role],
            ("played_seconds", "duration_seconds", "played_percent"),
            f"{field}.{media_role}",
        )
        played_seconds = require_number(
            telemetry["played_seconds"],
            f"{field}.{media_role}.played_seconds",
        )
        duration_seconds = require_number(
            telemetry["duration_seconds"],
            f"{field}.{media_role}.duration_seconds",
            minimum=0.001,
        )
        played_percent = require_number(
            telemetry["played_percent"],
            f"{field}.{media_role}.played_percent",
        )
        if played_seconds > duration_seconds:
            raise ContractError(
                f"{field}.{media_role}.played_seconds exceeds duration_seconds"
            )
        if played_percent > 100:
            raise ContractError(f"{field}.{media_role}.played_percent exceeds 100")
        expected_percent = played_seconds / duration_seconds * 100
        if abs(played_percent - expected_percent) > 0.01:
            raise ContractError(
                f"{field}.{media_role}.played_percent does not match playback"
            )
    return exception


def validate_human_checklist(
    value: Any,
    evidence: dict[str, Any],
    *,
    field: str,
) -> list[dict[str, Any]]:
    checklist = require_list(value, field)
    expected_sample_ids = [
        sample["sample_id"] for sample in evidence["samples"]
    ]
    if len(checklist) != len(expected_sample_ids):
        raise ContractError(f"{field} must contain every evidence sample exactly once")
    validated: list[dict[str, Any]] = []
    for index, expected_sample_id in enumerate(expected_sample_ids):
        item_field = f"{field}[{index}]"
        item = checklist[index]
        if not isinstance(item, dict):
            raise ContractError(f"{item_field} must be an object")
        required_keys = {"sample_id", "checks"}
        allowed_keys = required_keys | {"playback_exception"}
        if not required_keys.issubset(item) or not set(item).issubset(allowed_keys):
            missing = sorted(required_keys - set(item))
            extra = sorted(set(item) - allowed_keys)
            raise ContractError(
                f"{item_field} keys differ: missing={missing} extra={extra}"
            )
        if item["sample_id"] != expected_sample_id:
            raise ContractError(
                f"{item_field}.sample_id must follow the complete evidence order"
            )
        checks = require_exact_keys(
            item["checks"],
            HUMAN_CHECK_IDS,
            f"{item_field}.checks",
        )
        for check_id in HUMAN_CHECK_IDS:
            if checks[check_id] is not True:
                raise ContractError(
                    f"{item_field}.checks.{check_id} must equal true"
                )
        if "playback_exception" in item:
            validate_playback_exception(
                item["playback_exception"],
                field=f"{item_field}.playback_exception",
            )
        validated.append(item)
    return validated


def human_checklist_digest(checklist: list[dict[str, Any]]) -> str:
    return hashlib.sha256(canonical_json(checklist)).hexdigest()


def validate_review_export(
    value: dict[str, Any],
    evidence: dict[str, Any],
    *,
    expected_role: str | None = None,
) -> dict[str, Any]:
    review_export = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "evidence_digest",
            "reviewed_sample_ids",
            "checklist",
            "checklist_digest",
            "decision",
            "response",
            "exported_at_utc",
            "review_export_digest",
        ),
        "review export",
    )
    if review_export["schema_version"] != REVIEW_EXPORT_SCHEMA:
        raise ContractError("review export schema_version is invalid")
    if review_export["workflow"] != WORKFLOW:
        raise ContractError("review export workflow is invalid")
    role = review_export["role"]
    if role not in {"owner", "human-evaluator"}:
        raise ContractError("review export role is invalid")
    if expected_role is not None and role != expected_role:
        raise ContractError(f"review export role must equal {expected_role}")
    if review_export["evidence_digest"] != evidence["evidence_digest"]:
        raise ContractError("review export evidence_digest differs")
    sample_ids = [sample["sample_id"] for sample in evidence["samples"]]
    if review_export["reviewed_sample_ids"] != sample_ids:
        raise ContractError(
            "review export reviewed_sample_ids must equal the complete evidence order"
        )
    checklist = validate_human_checklist(
        review_export["checklist"],
        evidence,
        field="review export.checklist",
    )
    digest = require_digest(
        review_export["checklist_digest"],
        "review export.checklist_digest",
    )
    if digest != human_checklist_digest(checklist):
        raise ContractError("review export checklist_digest differs")
    if review_export["decision"] not in {"PASS", "FAIL"}:
        raise ContractError("review export decision must be PASS or FAIL")
    require_string(review_export["response"], "review export.response")
    require_timestamp(
        review_export["exported_at_utc"],
        "review export.exported_at_utc",
    )
    export_digest = require_digest(
        review_export["review_export_digest"],
        "review export.review_export_digest",
    )
    if export_digest != record_digest(
        review_export,
        "review_export_digest",
    ):
        raise ContractError("review_export_digest does not match canonical export")
    return review_export


def validate_attestation(
    value: dict[str, Any],
    evidence: dict[str, Any],
    publication: dict[str, Any],
    *,
    expected_role: str,
    current_head: str | None = None,
) -> dict[str, Any]:
    attestation = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "actor",
            "stage",
            "result",
            "pull_request_number",
            "current_head_sha",
            "evidence_digest",
            "publication_digest",
            "hosted_url",
            "reviewed_sample_ids",
            "checklist",
            "checklist_digest",
            "review_exported_at_utc",
            "review_export_digest",
            "response",
            "recorded_at_utc",
            "attestation_digest",
        ),
        f"{expected_role} attestation",
    )
    if attestation["schema_version"] != ATTESTATION_SCHEMA:
        raise ContractError("attestation schema_version is invalid")
    if attestation["workflow"] != WORKFLOW:
        raise ContractError("attestation workflow is invalid")
    if attestation["role"] != expected_role:
        raise ContractError(f"attestation role must equal {expected_role}")
    actor = require_string(attestation["actor"], "attestation.actor")
    if (
        expected_role == "owner"
        and actor.casefold() == evidence["human_evaluator_login"].casefold()
    ):
        raise ContractError(
            "Owner attestation actor must differ from the designated evaluator"
        )
    if (
        expected_role == "human-evaluator"
        and actor != evidence["human_evaluator_login"]
    ):
        raise ContractError(
            "Evaluator attestation actor differs from evidence designation"
        )
    if attestation["result"] not in {"PASS", "FAIL"}:
        raise ContractError("attestation.result must be PASS or FAIL")
    expected_pairs = {
        "stage": evidence["stage"],
        "pull_request_number": evidence["pull_request"]["number"],
        "evidence_digest": evidence["evidence_digest"],
        "publication_digest": publication["publication_digest"],
        "hosted_url": publication["hosted_url"],
    }
    for key, expected in expected_pairs.items():
        if attestation[key] != expected:
            raise ContractError(f"attestation.{key} does not match evidence publication")
    head = require_sha(attestation["current_head_sha"], "attestation.current_head_sha")
    if current_head is not None and head != current_head:
        raise ContractError("attestation current_head_sha is stale")
    sample_ids = [sample["sample_id"] for sample in evidence["samples"]]
    if attestation["reviewed_sample_ids"] != sample_ids:
        raise ContractError("attestation reviewed_sample_ids must equal the complete evidence order")
    checklist = validate_human_checklist(
        attestation["checklist"],
        evidence,
        field="attestation.checklist",
    )
    checklist_digest = require_digest(
        attestation["checklist_digest"],
        "attestation.checklist_digest",
    )
    if checklist_digest != human_checklist_digest(checklist):
        raise ContractError("attestation checklist_digest differs")
    validate_review_export(
        {
            "schema_version": REVIEW_EXPORT_SCHEMA,
            "workflow": attestation["workflow"],
            "role": attestation["role"],
            "evidence_digest": attestation["evidence_digest"],
            "reviewed_sample_ids": attestation["reviewed_sample_ids"],
            "checklist": attestation["checklist"],
            "checklist_digest": attestation["checklist_digest"],
            "decision": attestation["result"],
            "response": attestation["response"],
            "exported_at_utc": attestation["review_exported_at_utc"],
            "review_export_digest": attestation["review_export_digest"],
        },
        evidence,
        expected_role=expected_role,
    )
    require_string(attestation["response"], "attestation.response")
    require_timestamp(attestation["recorded_at_utc"], "attestation.recorded_at_utc")
    digest = require_digest(
        attestation["attestation_digest"], "attestation.attestation_digest"
    )
    if digest != record_digest(attestation, "attestation_digest"):
        raise ContractError("attestation_digest does not match canonical attestation")
    return attestation


def attest_current_head_or_carry_forward(
    attestation: dict[str, Any],
    evidence: dict[str, Any],
    publication: dict[str, Any],
    repository_binding: dict[str, Any],
    *,
    repository: Path,
    current_head: str,
) -> dict[str, Any] | None:
    """Return a machine proof when an unchanged same-PR decision can carry."""
    current_head = require_sha(current_head, "current_head")
    reviewed_head = require_sha(
        attestation["current_head_sha"],
        "attestation.current_head_sha",
    )
    if reviewed_head == current_head:
        return None
    if repository_binding.get("content_equivalent") is not True:
        raise ContractError(
            "stale head lacks content-equivalent repository binding"
        )
    expected_tree = require_digest(
        evidence["code"]["relevant_tree_sha256"],
        "evidence.code.relevant_tree_sha256",
    )
    if repository_binding.get("relevant_tree_sha256") != expected_tree:
        raise ContractError("stale head relevant task tree is not equivalent")
    producing_commit = require_sha(
        evidence["code"]["producing_commit"],
        "evidence.code.producing_commit",
    )
    if not git_is_ancestor(repository, producing_commit, reviewed_head):
        raise ContractError(
            "stale head predates the evidence-producing commit"
        )
    if not git_is_ancestor(repository, reviewed_head, current_head):
        raise ContractError(
            "stale head is not an ancestor of the current PR head"
        )
    record = {
        "schema_version": ATTESTATION_CARRY_FORWARD_SCHEMA,
        "workflow": WORKFLOW,
        "role": attestation["role"],
        "actor": attestation["actor"],
        "result": attestation["result"],
        "pull_request_number": evidence["pull_request"]["number"],
        "reviewed_head_sha": reviewed_head,
        "current_head_sha": current_head,
        "attestation_digest": attestation["attestation_digest"],
        "evidence_digest": evidence["evidence_digest"],
        "publication_digest": publication["publication_digest"],
        "relevant_tree_sha256": expected_tree,
        "content_equivalent": True,
        "reason": "same-pr-content-equivalent-descendant",
    }
    record["carry_forward_digest"] = record_digest(
        record,
        "carry_forward_digest",
    )
    return record


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _check_rows(checks: list[dict[str, Any]]) -> str:
    return "".join(
        "<tr>"
        f"<td><code>{_e(item['id'])}</code></td>"
        f"<td><span class=\"status {item['status'].lower()}\">{_e(item['status'])}</span></td>"
        f"<td>{_e(item['summary'])}</td>"
        "</tr>"
        for item in checks
    )


def _human_check_rows(sample_id: str) -> str:
    rows: list[str] = []
    for check_id in HUMAN_CHECK_IDS:
        rows.append(
            "<tr>"
            f"<td>{_e(HUMAN_CHECK_QUESTIONS[check_id])}</td>"
            "<td class=\"human-cell\"><input type=\"checkbox\" "
            f"aria-label=\"Owner: {_e(HUMAN_CHECK_QUESTIONS[check_id])}\" "
            f"data-human-check data-review-role=\"owner\" "
            f"data-check-id=\"{_e(check_id)}\" "
            f"data-check-sample=\"{_e(sample_id)}\"></td>"
            "<td class=\"human-cell\"><input type=\"checkbox\" "
            f"aria-label=\"Human Evaluator: {_e(HUMAN_CHECK_QUESTIONS[check_id])}\" "
            f"data-human-check data-review-role=\"human-evaluator\" "
            f"data-check-id=\"{_e(check_id)}\" "
            f"data-check-sample=\"{_e(sample_id)}\"></td>"
            "</tr>"
        )
    return "".join(rows)


def render_html(evidence: dict[str, Any]) -> str:
    sample_sections: list[str] = []
    for index, sample in enumerate(evidence["samples"], start=1):
        media = sample["media"]
        metadata = _e(sample["metadata_text"])
        cues = "".join(f"<li>{_e(cue)}</li>" for cue in sample["viewing_cues"])
        strata = "".join(f"<span class=\"chip\">{_e(item)}</span>" for item in sample["strata"])
        sample_sections.append(
            f"""
<article class="sample" data-sample="{_e(sample['sample_id'])}">
  <header class="sample-head">
    <div><span class="eyebrow">SAMPLE {index:02d}</span>
      <h2>{_e(sample['sample_id'])}</h2>
      <div class="chips">{strata}</div>
    </div>
    <span class="completion" data-completion>not fully played</span>
  </header>
  <p><b>Source:</b> {_e(sample['source']['dataset'])} ·
    <code>{_e(sample['source']['sample_id'])}</code><br>
    <b>Selection:</b> {_e(sample['selection_reason'])}</p>
  <div class="playbar">
    <button type="button" data-start>Start complete review</button>
    <button type="button" data-replay>Replay pair</button>
    <button type="button" data-playback-exception>
      Video stalled — record partial playback
    </button>
    <span data-play-status>Input and Target not completed.</span>
  </div>
  <div class="pair">
    <figure data-media-shell><figcaption><b>INPUT</b> · {media['input']['num_frames']} frames ·
      {media['input']['fps']} fps · Fit to screen · source {media['input']['width']}×{media['input']['height']}</figcaption>
      <video controls playsinline preload="none"
        data-role="input" data-fps="{media['input']['fps']}"
        src="{_e(media['input']['url'])}"
        data-src="{_e(media['input']['url'])}"></video>
      <div class="media-controls" data-media-controls>
        <button type="button" data-media-toggle aria-label="Play Input video">Play</button>
        <input type="range" min="0" max="1000" value="0" step="1"
          data-media-seek aria-label="Input video playback position">
        <span class="media-time" data-media-time>0:00 / --:--</span>
        <button type="button" data-media-mute aria-label="Mute Input video">Mute</button>
        <button type="button" data-media-expand aria-label="Enlarge Input video">Enlarge</button>
      </div>
    </figure>
    <figure data-media-shell><figcaption><b>TARGET</b> · {media['target']['num_frames']} frames ·
      {media['target']['fps']} fps · Fit to screen · source {media['target']['width']}×{media['target']['height']}</figcaption>
      <video controls playsinline preload="none"
        data-role="target" data-fps="{media['target']['fps']}"
        src="{_e(media['target']['url'])}"
        data-src="{_e(media['target']['url'])}"></video>
      <div class="media-controls" data-media-controls>
        <button type="button" data-media-toggle aria-label="Play Target video">Play</button>
        <input type="range" min="0" max="1000" value="0" step="1"
          data-media-seek aria-label="Target video playback position">
        <span class="media-time" data-media-time>0:00 / --:--</span>
        <button type="button" data-media-mute aria-label="Mute Target video">Mute</button>
        <button type="button" data-media-expand aria-label="Enlarge Target video">Enlarge</button>
      </div>
    </figure>
  </div>
  <section class="prompt"><span>EXACT PROMPT</span>{_e(sample['prompt'])}</section>
  <section class="cues"><b>Watch for</b><ol>{cues}</ol></section>
  <details><summary>Complete exact metadata.json</summary><pre>{metadata}</pre></details>
  <details><summary>Per-sample automated checks</summary>
    <table><thead><tr><th>Check</th><th>Status</th><th>Summary</th></tr></thead>
    <tbody>{_check_rows(sample['automated_checks'])}</tbody></table>
  </details>
  <section class="human-checklist" aria-label="Human review checklist">
    <h3>Required human checks</h3>
    <p>Exactly three checks are required for this sample. The active human may
      check only their own column. Complete playback is the default; use the
      visible video-stalled control only when playback cannot continue. Its
      Input/Target positions are exported with the review evidence.</p>
    <div class="sample-check-actions">
      <button type="button" data-complete-sample="{_e(sample['sample_id'])}">
        ✓ Check all for this sample
      </button>
      <span data-sample-check-state>0 / {len(HUMAN_CHECK_IDS)} checks complete</span>
    </div>
    <table>
      <thead><tr><th>Question</th><th>Owner</th><th>Human Evaluator</th></tr></thead>
      <tbody>{_human_check_rows(sample['sample_id'])}</tbody>
    </table>
  </section>
</article>"""
        )
    coverage_rows = "".join(
        f"<tr><td>{_e(item['stratum'])}</td><td>{item['count']}</td>"
        f"<td><code>{_e(', '.join(item['sample_ids']))}</code></td></tr>"
        for item in evidence["coverage"]
    )
    data = evidence["data"]
    generation_run = evidence["generation_run"]
    code = evidence["code"]
    task = evidence["task"]
    stage_label = "Gate B" if evidence["stage"] == "gate-b" else "Gate C"
    generation = code["generation_commit"] or "not applicable at Gate B"
    mode_text = (
        "Continuation mode: Start plays the complete Input first, then Target."
        if evidence["presentation"]["playback_mode"] == "continuation"
        else "Synchronized mode: Start, pause, and seek keep Input and Target aligned."
    )
    privacy = evidence["presentation"]["privacy_mode"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{_e(task['id'])} · {stage_label} · TV2V Workflow {WORKFLOW_RELEASE_LABEL}</title>
  <style>
    :root{{--bg:#071019;--panel:#0e2030;--panel2:#132b3e;--line:#2d526d;--text:#edf8ff;--muted:#a8bdcc;--cyan:#62dcff;--green:#56e0a4;--amber:#ffd06b;--red:#ff7c83}}
    *{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(circle at 12% 0,#174767 0,transparent 28%),var(--bg);color:var(--text);font:15px/1.55 Inter,ui-sans-serif,system-ui,sans-serif}}
    main,.top{{width:min(1440px,94vw);margin:auto}} .top{{padding:42px 0 18px}} h1{{font-size:clamp(34px,5vw,66px);line-height:1.02;margin:.15em 0}} h2{{overflow-wrap:anywhere}}
    .eyebrow{{font:800 11px ui-monospace,monospace;letter-spacing:.12em;color:var(--cyan)}} .lede{{font-size:18px;max-width:1050px;color:#d7e6ef}}
    .notice{{padding:14px 16px;border:1px solid #84671e;background:#2b210c;border-radius:13px;color:#ffe5a6}}
    .metrics{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:18px 0}} .metric,.identity{{border:1px solid var(--line);border-radius:14px;background:#091a28;padding:14px}}
    .metric b{{display:block;color:var(--cyan);font-size:25px}} code{{overflow-wrap:anywhere;color:#ccecff}} .identity{{display:grid;grid-template-columns:180px 1fr;gap:6px 12px}}
    table{{width:100%;border-collapse:collapse}} th,td{{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{color:var(--muted);font-size:12px}}
    .status{{font:800 11px ui-monospace,monospace;padding:3px 7px;border-radius:999px}} .status.pass{{color:var(--green);border:1px solid #278c68}} .status.fail{{color:var(--red);border:1px solid #9a3f47}}
    .sample{{margin:28px 0;padding:20px;border:1px solid var(--line);border-radius:19px;background:linear-gradient(145deg,var(--panel2),#081622)}} .sample-head{{display:flex;justify-content:space-between;gap:18px;align-items:flex-start}}
    .chip{{display:inline-block;margin:0 6px 5px 0;padding:3px 8px;border:1px solid #3e6f8f;border-radius:999px;color:#c8e5f5;font:700 11px ui-monospace,monospace}}
    .completion{{color:var(--amber);font:700 12px ui-monospace,monospace}} .completion.done{{color:var(--green)}} .completion.exception{{color:var(--amber)}} .playbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px;margin:14px 0;background:#06131e;border-radius:11px}} .playbar [data-playback-exception]{{border-color:#a77922;background:#332308;color:#ffe0a2}}
    button{{border:1px solid #477693;border-radius:9px;background:#123a54;color:var(--text);padding:9px 12px;font-weight:700;cursor:pointer}} button:disabled{{opacity:.35;cursor:not-allowed}}
    .pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}} figure{{min-width:0;margin:0;overflow:hidden;border:1px solid var(--line);border-radius:12px;background:#02070b}} figcaption{{padding:9px 11px;color:var(--muted)}} video{{display:block;width:100%;height:auto;max-width:100%;max-height:min(560px,62vh);object-fit:contain;background:#000}}
    .media-controls{{display:grid;grid-template-columns:auto minmax(120px,1fr) auto auto auto;gap:8px;align-items:center;padding:10px;background:#07131d;border-top:1px solid var(--line)}} .media-controls input[type="range"]{{width:100%;accent-color:var(--cyan)}} .media-time{{min-width:86px;color:var(--muted);font:700 11px ui-monospace,monospace;text-align:center}}
    figure:fullscreen,figure.media-expanded{{display:flex;flex-direction:column;width:100%;height:100%;background:#000}} figure:fullscreen video,figure.media-expanded video{{flex:1 1 auto;width:100%;height:100%;max-width:100%;max-height:none;min-height:0;object-fit:contain}} figure:fullscreen figcaption,figure.media-expanded figcaption,figure:fullscreen .media-controls,figure.media-expanded .media-controls{{flex:0 0 auto}} figure.media-expanded{{position:fixed;inset:max(8px,env(safe-area-inset-top)) max(8px,env(safe-area-inset-right)) max(8px,env(safe-area-inset-bottom)) max(8px,env(safe-area-inset-left));z-index:1200;border-radius:14px;box-shadow:0 24px 80px #000}}
    .prompt{{margin:14px 0;padding:15px;border-left:4px solid var(--cyan);background:#071824;font-size:18px;white-space:pre-wrap}} .prompt span{{display:block;color:var(--cyan);font:800 11px ui-monospace,monospace;margin-bottom:5px}}
    .cues{{padding:12px 15px;background:#0a1a27;border-radius:10px}} details{{margin-top:12px;border:1px solid var(--line);border-radius:10px;padding:10px}} summary{{cursor:pointer;font-weight:700}} pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#03101a;padding:12px;border-radius:8px}}
    .role-panel,.human-checklist{{margin-top:14px;padding:14px;border:1px solid var(--line);border-radius:12px;background:#071824}} .role-controls,.sample-check-actions{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}} .sample-check-actions{{margin:10px 0}} .sample-check-actions span{{color:var(--muted);font:700 12px ui-monospace,monospace}} .sample-check-actions button.done{{border-color:#278c68;background:#123f32;color:var(--green)}} .role-controls button.active{{outline:3px solid var(--cyan)}} .human-cell{{width:150px;text-align:center}} .human-cell input{{width:22px;height:22px;accent-color:var(--green)}} .human-cell input:disabled{{opacity:.55}} .official{{color:var(--green);font:700 12px ui-monospace,monospace}}
    .decision{{position:sticky;bottom:12px;margin:35px 0;padding:17px;border:1px solid #4d7996;border-radius:16px;background:#071723ee;backdrop-filter:blur(12px);z-index:20;box-shadow:0 16px 42px #0008}} .decision-head{{display:flex;align-items:center;justify-content:space-between;gap:12px}} .decision-head h2{{margin:.15em 0}} .decision-controls{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}} .decision button.selected{{outline:3px solid var(--green)}}
    .decision.is-collapsed{{position:fixed;right:max(12px,env(safe-area-inset-right));bottom:calc(76px + env(safe-area-inset-bottom));width:54px;height:54px;margin:0;padding:0;border-radius:50%;z-index:1000}} .decision.is-collapsed .decision-body,.decision.is-collapsed h2{{display:none}} .decision.is-collapsed .decision-head{{width:100%;height:100%;display:block}} .decision.is-collapsed #decision-toggle{{width:100%;height:100%;padding:0;border:0;border-radius:50%;font-size:22px}}
    .next-incomplete{{position:fixed;right:max(12px,env(safe-area-inset-right));bottom:calc(12px + env(safe-area-inset-bottom));width:54px;height:54px;padding:0;border-radius:50%;z-index:1000;font-size:21px;box-shadow:0 10px 28px #0009}} .sr-only{{position:absolute!important;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}} .review-focus{{outline:4px solid var(--amber)!important;outline-offset:5px;animation:review-pulse 1.2s ease-out}} @keyframes review-pulse{{0%{{box-shadow:0 0 0 0 #ffd06baa}}100%{{box-shadow:0 0 0 18px transparent}}}}
    @media(max-width:900px){{main,.top{{width:min(100% - 24px,1440px)}}.metrics,.pair{{grid-template-columns:1fr}}.identity{{grid-template-columns:1fr}}.sample-head{{display:block}}video{{max-height:min(72vh,720px)}}.media-controls{{grid-template-columns:auto minmax(90px,1fr) auto auto}}.media-time{{grid-column:2 / 3;grid-row:2}}}}
    @media(max-width:520px){{.sample{{padding:12px}}.media-controls{{grid-template-columns:auto minmax(0,1fr) auto}}.media-time{{grid-column:1 / -1;grid-row:auto}}.media-controls [data-media-expand]{{grid-column:3}}figure:fullscreen .media-controls,figure.media-expanded .media-controls{{padding:max(8px,env(safe-area-inset-bottom)) 8px}}}}
  </style>
</head>
<body data-mode="{_e(evidence['presentation']['playback_mode'])}"
  data-evidence="{_e(evidence['evidence_digest'])}"
  data-workflow="{WORKFLOW}"
  data-workflow-release="{WORKFLOW_RELEASE}">
<header class="top">
  <span class="eyebrow">OMNI-REASON · TV2V · WORKFLOW {WORKFLOW_RELEASE_LABEL} · {stage_label.upper()}</span>
  <h1>{_e(task['id'])}<br>{_e(task['name'])}</h1>
  <p class="lede">{_e(evidence['presentation']['task_summary'])}</p>
  <p class="notice"><b>{_e(privacy)} review evidence.</b> {mode_text}
    Owner must complete this page before requesting the Human Evaluator. Both people answer the
    same evidence-bound PASS/FAIL question.</p>
  <div class="metrics">
    <div class="metric"><b>{data['sample_count']:,}</b>{_e(data['scope'])} data units</div>
    <div class="metric"><b>{data['payload_object_count']:,}</b>four-file objects</div>
    <div class="metric"><b>{data['payload_bytes']:,}</b>payload bytes</div>
    <div class="metric"><b>{len(evidence['samples'])}</b>review samples</div>
    <div class="metric"><b>{len(evidence['coverage'])}</b>declared strata</div>
  </div>
  <div class="identity">
    <b>Repository / PR</b><span>example-org/tv2v-reasoning · #{evidence['pull_request']['number']}</span>
    <b>Human Evaluator</b><code>{_e(evidence['human_evaluator_login'])}</code>
    <b>Producing commit</b><code>{_e(code['producing_commit'])}</code>
    <b>Full generation commit</b><code>{_e(generation)}</code>
    <b>Full generation task root</b><code>{_e(code['generation_task_root'] or 'not applicable at Gate B')}</code>
    <b>Full generation tree</b><code>{_e(code['generation_tree_sha256'] or 'not applicable at Gate B')}</code>
    <b>Pipeline</b><span>{_e(code['pipeline_name'])} · {_e(code['pipeline_version'])}</span>
    <b>Generation run</b><code>{_e(generation_run['generation_run_id'])}</code>
    <b>Run manifest</b><code>{_e(generation_run['manifest_digest'])}</code>
    <b>Canonical data identity</b><code>{_e(data['s3_prefix'])}</code>
    <b>Review evidence identity</b><code>{_e(data['review_s3_prefix'])}</code>
    <b>Dataset identity</b><code>{_e(data['dataset_identity'] or 'not applicable at Gate B')}</code>
    <b>Evidence digest</b><code>{_e(evidence['evidence_digest'])}</code>
    <b>Generated</b><span>{_e(evidence['generated_at_utc'])}</span>
  </div>
</header>
<main>
  <section class="role-panel">
    <h2>Reviewer role</h2>
    <p>The page stores each role separately in this browser. Owner completion
      must be imported from the official Owner attestation before the Human
      Evaluator column becomes editable.</p>
    <div class="role-controls">
      <button type="button" id="role-owner">Owner</button>
      <button type="button" id="role-evaluator">Human Evaluator</button>
      <label>Import official attestation
        <input type="file" id="import-attestation" accept="application/json">
      </label>
      <span id="role-state"></span>
    </div>
  </section>
  <section>
    <h2>Machine result</h2>
    <table><thead><tr><th>Check</th><th>Status</th><th>Summary</th></tr></thead>
      <tbody>{_check_rows(evidence['automated_checks'])}</tbody></table>
  </section>
  <section>
    <h2>Coverage</h2>
    <p>Expected full units: <b>{data['expected_full_units']['count']:,}</b> ·
      {_e(data['expected_full_units']['derivation'])}</p>
    <table><thead><tr><th>Stratum</th><th>Count</th><th>Complete sample IDs</th></tr></thead>
      <tbody>{coverage_rows}</tbody></table>
  </section>
  {''.join(sample_sections)}
  <section class="decision" id="review-decision">
    <div class="decision-head">
      <h2>One decision</h2>
      <button type="button" id="decision-toggle" aria-expanded="true"
        aria-controls="decision-body" title="Collapse decision panel">Collapse</button>
    </div>
    <div class="decision-body" id="decision-body">
      <p><b>{_e(evidence['presentation']['review_question'])}</b></p>
      <p><span id="complete-count">0</span> / {len(evidence['samples'])} samples fully played;
        <span id="playback-exception-count">0</span> video-stalled exceptions recorded;
        <span id="check-count">0</span> / {len(evidence['samples']) * len(HUMAN_CHECK_IDS)}
        required checks complete for the active role. PASS/FAIL remain disabled
        until all three checks are complete for every sample.</p>
      <div class="decision-controls">
        <button type="button" id="pass" disabled>PASS</button>
        <button type="button" id="fail" disabled>FAIL</button>
        <button type="button" id="export" disabled>Export evidence-bound response</button>
        <span id="decision-state">No decision selected.</span>
      </div>
    </div>
  </section>
  <button type="button" class="next-incomplete" id="next-incomplete"
    aria-label="Go to nearest incomplete review item"
    title="Go to nearest incomplete review item">⌖</button>
  <span class="sr-only" id="review-nav-status" role="status" aria-live="polite"></span>
</main>
<script>
(() => {{
  const schema = "{REVIEW_EXPORT_SCHEMA}";
  const workflow = document.body.dataset.workflow;
  const digest = document.body.dataset.evidence;
  const mode = document.body.dataset.mode;
  const storageKey = `tv2v-review-${{digest}}`;
  const uiStorageKey = `tv2v-review-ui-${{digest}}`;
  const cards = [...document.querySelectorAll("[data-sample]")];
  const sampleIds = cards.map(card => card.dataset.sample);
  const checkIds = {json.dumps(list(HUMAN_CHECK_IDS))};
  let saved = {{}};
  let uiSaved = {{}};
  try {{
    saved = JSON.parse(localStorage.getItem(storageKey) || "{{}}");
  }} catch (_error) {{
    saved = {{}};
  }}
  try {{
    uiSaved = JSON.parse(localStorage.getItem(uiStorageKey) || "{{}}");
  }} catch (_error) {{
    uiSaved = {{}};
  }}
  saved.roles ||= {{}};
  saved.official ||= {{}};
  let activeRole = location.hash.includes("role=human-evaluator")
    ? "human-evaluator"
    : (saved.activeRole || "owner");
  const roleState = role => {{
    saved.roles[role] ||= {{completed: {{}}, checks: {{}}, decision: ""}};
    return saved.roles[role];
  }};
  const ensureLoaded = video => {{
    if (!video.src) {{
      video.src = video.dataset.src;
    }}
    if (video.dataset.metadataRequested !== "true") {{
      video.dataset.metadataRequested = "true";
      video.load();
    }}
  }};
  const mediaRoleLabel = video =>
    video.dataset.role === "input" ? "Input" : "Target";
  const mediaFailureText = (video, action) =>
    `${{mediaRoleLabel(video)}} video failed to ${{action}}. `+
    "Input and Target were stopped; refresh and retry.";
  const stopPairWithError = (card, input, target, message) => {{
    cancelPairSession(card);
    input.pause();
    target.pause();
    card.dataset.playbackError = message;
    card.querySelector("[data-play-status]").textContent = message;
  }};
  const prepareForPlayback = video => {{
    ensureLoaded(video);
    video.preload = "auto";
    if (video.error) {{
      return Promise.reject(new Error(mediaFailureText(video, "load")));
    }}
    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {{
      return Promise.resolve();
    }}
    return new Promise((resolve, reject) => {{
      let timeoutId;
      const cleanup = () => {{
        clearTimeout(timeoutId);
        video.removeEventListener("loadeddata", ready);
        video.removeEventListener("canplay", ready);
        video.removeEventListener("error", failed);
      }};
      const ready = () => {{
        cleanup();
        resolve();
      }};
      const failed = () => {{
        cleanup();
        reject(new Error(mediaFailureText(video, "load")));
      }};
      video.addEventListener("loadeddata", ready);
      video.addEventListener("canplay", ready);
      video.addEventListener("error", failed);
      timeoutId = setTimeout(failed, 30000);
      video.load();
    }});
  }};
  const preparePair = async (card, input, target) => {{
    delete card.dataset.playbackError;
    card.querySelector("[data-play-status]").textContent =
      "Loading Input and Target…";
    await Promise.all([
      prepareForPlayback(input),
      prepareForPlayback(target)
    ]);
    input.pause();
    target.pause();
    input.currentTime = 0;
    target.currentTime = 0;
  }};
  const playPreparedVideo = async video => {{
    try {{
      await video.play();
    }} catch (_error) {{
      throw new Error(mediaFailureText(video, "play"));
    }}
  }};
  const playSynchronizedPair = async (card, input, target) => {{
    try {{
      await Promise.all([
        prepareForPlayback(input),
        prepareForPlayback(target)
      ]);
      target.currentTime = Math.min(
        input.currentTime,
        target.duration || input.currentTime
      );
      await Promise.all([
        playPreparedVideo(input),
        playPreparedVideo(target)
      ]);
    }} catch (error) {{
      const message = error instanceof Error && error.message
        ? error.message
        : "Input or Target failed to play. Input and Target were stopped; refresh and retry.";
      stopPairWithError(card, input, target, message);
      return false;
    }}
    if (Math.abs(target.currentTime - input.currentTime) > .04) {{
      target.currentTime = Math.min(
        input.currentTime,
        target.duration || input.currentTime
      );
    }}
    card.querySelector("[data-play-status]").textContent =
      "Input and Target are playing together.";
    return true;
  }};
  const persist = () => {{
    saved.activeRole = activeRole;
    try {{
      localStorage.setItem(storageKey, JSON.stringify(saved));
    }} catch (_error) {{
      document.getElementById("role-state").textContent =
        "Browser storage unavailable; export before leaving.";
    }}
  }};
  const persistUI = () => {{
    try {{
      localStorage.setItem(uiStorageKey, JSON.stringify(uiSaved));
    }} catch (_error) {{
      // UI preferences are optional and never part of review evidence.
    }}
  }};
  const decisionPanel = document.getElementById("review-decision");
  const decisionToggle = document.getElementById("decision-toggle");
  const setDecisionCollapsed = collapsed => {{
    uiSaved.decisionCollapsed = Boolean(collapsed);
    decisionPanel.classList.toggle("is-collapsed", uiSaved.decisionCollapsed);
    decisionToggle.setAttribute("aria-expanded", String(!uiSaved.decisionCollapsed));
    decisionToggle.setAttribute(
      "title",
      uiSaved.decisionCollapsed ? "Open decision panel" : "Collapse decision panel"
    );
    decisionToggle.setAttribute(
      "aria-label",
      uiSaved.decisionCollapsed ? "Open decision panel" : "Collapse decision panel"
    );
    decisionToggle.textContent = uiSaved.decisionCollapsed ? "✎" : "Collapse";
    persistUI();
  }};
  const roleLabel = role => role === "owner" ? "Owner" : "Human Evaluator";
  const roleAdmitted = role => role === "owner"
    || saved.official.owner?.result === "PASS";
  const isOfficial = role => Boolean(saved.official[role]);
  const completionFor = (role, sampleId) =>
    roleState(role).completed?.[sampleId] || null;
  const playbackExceptionFor = (role, sampleId) =>
    completionFor(role, sampleId)?.playback_exception || null;
  const completeFor = (role, sampleId) => Boolean(
    completionFor(role, sampleId)?.pair
  );
  const fullyPlayedFor = (role, sampleId) =>
    completeFor(role, sampleId) && !playbackExceptionFor(role, sampleId);
  const checklistFor = role => sampleIds.map(sampleId => {{
    const item = {{
      sample_id: sampleId,
      checks: Object.fromEntries(checkIds.map(checkId => [
        checkId,
        Boolean(roleState(role).checks?.[sampleId]?.[checkId])
      ]))
    }};
    const playbackException = playbackExceptionFor(role, sampleId);
    if (playbackException) item.playback_exception = playbackException;
    return item;
  }});
  const validPlaybackTelemetry = value => {{
    if (!value || typeof value !== "object") return false;
    const {{played_seconds, duration_seconds, played_percent}} = value;
    return [played_seconds, duration_seconds, played_percent].every(
      number => typeof number === "number" && Number.isFinite(number)
    ) && played_seconds >= 0
      && duration_seconds > 0
      && played_seconds <= duration_seconds
      && played_percent >= 0
      && played_percent <= 100
      && Math.abs(played_percent - played_seconds / duration_seconds * 100) <= .01;
  }};
  const validPlaybackException = value => Boolean(
    value && typeof value === "object"
      && value.kind === "{PLAYBACK_EXCEPTION_KIND}"
      && validPlaybackTelemetry(value.input)
      && validPlaybackTelemetry(value.target)
      && Object.keys(value).length === 3
  );
  const allChecksFor = role => checklistFor(role).every(item =>
    checkIds.every(checkId => item.checks[checkId] === true)
  );
  const decisionResponse = decision => decision
    ? `Decision selected in the Gate review page: ${{decision}}.`
    : "";
  const buildExport = () => {{
    const state = roleState(activeRole);
    if (!roleAdmitted(activeRole)) throw new Error("Owner official PASS is not imported.");
    if (!sampleIds.every(sampleId => completeFor(activeRole, sampleId))) {{
      throw new Error("Complete Input and Target playback is required for every sample.");
    }}
    if (!allChecksFor(activeRole)) {{
      throw new Error("All three checks are required for every sample.");
    }}
    if (!["PASS", "FAIL"].includes(state.decision)) {{
      throw new Error("Select PASS or FAIL.");
    }}
    return {{
      schema_version: schema,
      workflow,
      role: activeRole,
      evidence_digest: digest,
      reviewed_sample_ids: sampleIds,
      checklist: checklistFor(activeRole),
      checklist_digest: null,
      decision: state.decision,
      response: decisionResponse(state.decision),
      exported_at_utc: new Date().toISOString(),
      review_export_digest: null
    }};
  }};
  const importAttestation = value => {{
    if (!value || value.schema_version !== "{ATTESTATION_SCHEMA}") {{
      throw new Error("Not a Workflow 3.5 human attestation.");
    }}
    if (value.workflow !== workflow || value.evidence_digest !== digest) {{
      throw new Error("Attestation does not bind this workflow/evidence.");
    }}
    if (!["owner", "human-evaluator"].includes(value.role)) {{
      throw new Error("Attestation role is invalid.");
    }}
    if (!["PASS", "FAIL"].includes(value.result)) {{
      throw new Error("Attestation result is invalid.");
    }}
    if (JSON.stringify(value.reviewed_sample_ids) !== JSON.stringify(sampleIds)) {{
      throw new Error("Attestation sample order differs.");
    }}
    if (!Array.isArray(value.checklist) || value.checklist.length !== sampleIds.length) {{
      throw new Error("Attestation checklist is incomplete.");
    }}
    value.checklist.forEach((item, index) => {{
      if (item.sample_id !== sampleIds[index]
          || !checkIds.every(checkId => item.checks?.[checkId] === true)
          || ("playback_exception" in item
            && !validPlaybackException(item.playback_exception))) {{
        throw new Error("Attestation checklist content differs.");
      }}
    }});
    saved.official[value.role] = value;
    const state = roleState(value.role);
    value.checklist.forEach(item => {{
      state.checks[item.sample_id] = Object.fromEntries(
        checkIds.map(checkId => [checkId, true])
      );
      state.completed[item.sample_id] = item.playback_exception
        ? {{
            pair: true,
            mode: "official-playback-exception",
            playback_exception: item.playback_exception
          }}
        : {{pair: true, mode: "official-attestation"}};
    }});
    state.decision = value.result;
    persist();
    update();
    return getState();
  }};
  const setRole = role => {{
    if (!["owner", "human-evaluator"].includes(role)) {{
      throw new Error("Unknown review role.");
    }}
    cards.forEach(card => {{
      const session = playbackSessions.get(card);
      if (session) session.active = false;
      playbackSessions.delete(card);
      card.querySelectorAll("video").forEach(video => video.pause());
    }});
    activeRole = role;
    update();
    return getState();
  }};
  const getState = () => {{
    const state = roleState(activeRole);
    const fullyPlayed = sampleIds.filter(sampleId =>
      fullyPlayedFor(activeRole, sampleId)
    ).length;
    const playbackExceptions = sampleIds.filter(sampleId =>
      Boolean(playbackExceptionFor(activeRole, sampleId))
    );
    const reviewedPlayback = fullyPlayed + playbackExceptions.length;
    const checked = checklistFor(activeRole).reduce(
      (total, item) => total + checkIds.filter(checkId => item.checks[checkId]).length,
      0
    );
    return JSON.parse(JSON.stringify({{
      schema_version: "tv2v-human-review-page-state/1",
      workflow,
      evidence_digest: digest,
      active_role: activeRole,
      admitted: roleAdmitted(activeRole),
      official_owner_pass: saved.official.owner?.result === "PASS",
      official_evaluator_pass: saved.official["human-evaluator"]?.result === "PASS",
      sample_count: sampleIds.length,
      played_sample_count: fullyPlayed,
      playback_exception_sample_count: playbackExceptions.length,
      playback_exception_sample_ids: playbackExceptions,
      required_check_count: sampleIds.length * checkIds.length,
      completed_check_count: checked,
      decision: state.decision,
      response: decisionResponse(state.decision),
      export_ready: reviewedPlayback === sampleIds.length
        && checked === sampleIds.length * checkIds.length
        && ["PASS", "FAIL"].includes(state.decision),
      checklist: checklistFor(activeRole)
    }}));
  }};
  const distanceFromViewport = element => {{
    const rect = element.getBoundingClientRect();
    if (rect.bottom < 0) return -rect.bottom;
    if (rect.top > window.innerHeight) return rect.top - window.innerHeight;
    return Math.abs((rect.top + rect.bottom) / 2 - window.innerHeight / 2) / 1000;
  }};
  const nearestIncomplete = () => {{
    const status = document.getElementById("review-nav-status");
    if (!roleAdmitted(activeRole)) {{
      status.textContent = `${{roleLabel(activeRole)}} review is currently locked.`;
      return null;
    }}
    const candidates = [];
    cards.forEach((card, order) => {{
      const sampleId = card.dataset.sample;
      if (!completeFor(activeRole, sampleId)) {{
        candidates.push({{
          element: card.querySelector(".playbar"),
          label: `${{sampleId}} complete playback`,
          order
        }});
        return;
      }}
      const box = checkIds.map(checkId => card.querySelector(
        `[data-human-check][data-review-role="${{activeRole}}"]`+
        `[data-check-id="${{checkId}}"]`
      )).find(candidate => candidate && !candidate.checked);
      if (box) {{
        candidates.push({{
          element: box.closest("tr"),
          label: `${{sampleId}} · ${{box.getAttribute("aria-label")}}`,
          order
        }});
      }}
    }});
    if (!candidates.length) {{
      status.textContent = `All required ${{roleLabel(activeRole)}} review items are complete.`;
      return null;
    }}
    candidates.sort((left, right) =>
      distanceFromViewport(left.element) - distanceFromViewport(right.element)
      || left.order - right.order
    );
    const selected = candidates[0];
    selected.element.scrollIntoView({{
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "center"
    }});
    selected.element.setAttribute("tabindex", "-1");
    selected.element.focus({{preventScroll: true}});
    selected.element.classList.remove("review-focus");
    void selected.element.offsetWidth;
    selected.element.classList.add("review-focus");
    setTimeout(() => {{
      selected.element.classList.remove("review-focus");
      selected.element.removeAttribute("tabindex");
    }}, 1400);
    status.textContent = `Moved to nearest incomplete item: ${{selected.label}}.`;
    return selected.element;
  }};
  const update = () => {{
    const state = roleState(activeRole);
    let fullyPlayedCount = 0;
    let playbackExceptionCount = 0;
    cards.forEach(card => {{
      const id = card.dataset.sample;
      const complete = completeFor(activeRole, id);
      const playbackException = playbackExceptionFor(activeRole, id);
      const badge = card.querySelector("[data-completion]");
      badge.textContent = playbackException
        ? `${{roleLabel(activeRole)}} video-stalled exception recorded`
        : (complete
          ? `${{roleLabel(activeRole)}} complete playback recorded`
          : `${{roleLabel(activeRole)}} has not fully played this pair`);
      badge.classList.toggle("done", Boolean(complete && !playbackException));
      badge.classList.toggle("exception", Boolean(playbackException));
      card.querySelector("[data-play-status]").textContent = playbackException
        ? `Video-stalled exception recorded: Input ${{formatPlaybackTelemetry(playbackException.input)}}; Target ${{formatPlaybackTelemetry(playbackException.target)}}.`
        : (card.dataset.playbackError
          || (complete
            ? "Input and Target completed."
            : "Input and Target not completed."));
      if (playbackException) playbackExceptionCount += 1;
      else if (complete) fullyPlayedCount += 1;
    }});
    let checkCount = 0;
    document.querySelectorAll("[data-human-check]").forEach(box => {{
      const role = box.dataset.reviewRole;
      const sampleId = box.dataset.checkSample;
      const checkId = box.dataset.checkId;
      const official = isOfficial(role);
      const checked = official
        ? true
        : Boolean(roleState(role).checks?.[sampleId]?.[checkId]);
      box.checked = checked;
      const playbackLocked = checkId === "complete-playback"
        && !completeFor(role, sampleId);
      box.disabled = role !== activeRole
        || official
        || !roleAdmitted(role)
        || playbackLocked;
      if (role === activeRole && checked) checkCount += 1;
    }});
    document.querySelectorAll("[data-complete-sample]").forEach(button => {{
      const sampleId = button.dataset.completeSample;
      const completed = checkIds.filter(checkId =>
        Boolean(roleState(activeRole).checks?.[sampleId]?.[checkId])
        || isOfficial(activeRole)
      ).length;
      const allComplete = completed === checkIds.length;
      button.disabled = !roleAdmitted(activeRole)
        || isOfficial(activeRole)
        || !completeFor(activeRole, sampleId)
        || allComplete;
      button.classList.toggle("done", allComplete);
      button.textContent = allComplete
        ? "✓ Sample checks complete"
        : "✓ Check all for this sample";
      const stateLabel = button.parentElement.querySelector("[data-sample-check-state]");
      stateLabel.textContent = `${{completed}} / ${{checkIds.length}} checks complete`;
    }});
    document.querySelectorAll("[data-playback-exception]").forEach(button => {{
      const card = button.closest("[data-sample]");
      const sampleId = card.dataset.sample;
      const playbackException = playbackExceptionFor(activeRole, sampleId);
      button.disabled = !roleAdmitted(activeRole)
        || isOfficial(activeRole)
        || fullyPlayedFor(activeRole, sampleId);
      button.textContent = playbackException
        ? "✓ Partial playback exception recorded"
        : "Video stalled — record partial playback";
    }});
    const admitted = roleAdmitted(activeRole);
    const reviewPlaybackComplete = fullyPlayedCount + playbackExceptionCount === cards.length;
    const complete = reviewPlaybackComplete
      && checkCount === cards.length * checkIds.length;
    document.getElementById("complete-count").textContent = fullyPlayedCount;
    document.getElementById("playback-exception-count").textContent = playbackExceptionCount;
    document.getElementById("check-count").textContent = checkCount;
    document.getElementById("pass").disabled = !admitted || !complete || isOfficial(activeRole);
    document.getElementById("fail").disabled = !admitted || !complete || isOfficial(activeRole);
    document.getElementById("export").disabled = !admitted
      || !complete
      || !state.decision
      || isOfficial(activeRole);
    document.getElementById("decision-state").textContent =
      isOfficial(activeRole)
        ? `${{roleLabel(activeRole)}} official ${{saved.official[activeRole].result}} imported.`
        : (state.decision ? `${{state.decision}} selected.` : "No decision selected.");
    ["pass","fail"].forEach(id => document.getElementById(id).classList.toggle(
      "selected", state.decision === id.toUpperCase()));
    document.getElementById("role-owner").classList.toggle("active", activeRole === "owner");
    document.getElementById("role-evaluator").classList.toggle(
      "active", activeRole === "human-evaluator"
    );
    document.getElementById("role-state").textContent = !admitted
      ? "Human Evaluator is locked until an official Owner PASS is imported."
      : `${{roleLabel(activeRole)}} · ${{isOfficial(activeRole) ? "official record" : "local draft"}}`;
    persist();
  }};
  const playbackSessions = new WeakMap();
  const pairEndTolerance = video => {{
    const fps = Number(video.dataset.fps);
    const frameSeconds = Number.isFinite(fps) && fps > 0 ? 1 / fps : .06;
    return Math.min(.125, Math.max(.06, frameSeconds));
  }};
  const activePairSession = card => {{
    const session = playbackSessions.get(card);
    if (!session || !session.active || session.role !== activeRole) return null;
    return session;
  }};
  const cancelPairSession = card => {{
    const session = playbackSessions.get(card);
    if (session) session.active = false;
    playbackSessions.delete(card);
  }};
  const markPairCompleted = (card, session) => {{
    if (activePairSession(card) !== session) return;
    const id = card.dataset.sample;
    const state = roleState(session.role);
    state.completed[id] = {{pair: true, mode: session.mode}};
    session.active = false;
    playbackSessions.delete(card);
    update();
  }};
  const atPlaybackEnd = video => video.ended || (
    video.paused
    && Number.isFinite(video.duration)
    && video.duration > 0
    && video.currentTime >= 0
    && video.duration - video.currentTime >= 0
    && video.duration - video.currentTime <= pairEndTolerance(video)
  );
  const formatMediaTime = seconds => {{
    if (!Number.isFinite(seconds) || seconds < 0) return "--:--";
    const rounded = Math.floor(seconds);
    const minutes = Math.floor(rounded / 60);
    return `${{minutes}}:${{String(rounded % 60).padStart(2, "0")}}`;
  }};
  const roundPlaybackValue = (value, places) => {{
    const scale = 10 ** places;
    return Math.round(value * scale) / scale;
  }};
  const capturePlaybackTelemetry = video => {{
    const duration = Number(video.duration);
    if (!Number.isFinite(duration) || duration <= 0) {{
      throw new Error(
        `${{mediaRoleLabel(video)}} duration is unavailable; wait for metadata before recording a playback exception.`
      );
    }}
    const played = Math.min(Math.max(Number(video.currentTime) || 0, 0), duration);
    const durationSeconds = roundPlaybackValue(duration, 3);
    const playedSeconds = Math.min(roundPlaybackValue(played, 3), durationSeconds);
    return {{
      played_seconds: playedSeconds,
      duration_seconds: durationSeconds,
      played_percent: roundPlaybackValue(playedSeconds / durationSeconds * 100, 2)
    }};
  }};
  const formatPlaybackTelemetry = telemetry =>
    `${{formatMediaTime(telemetry.played_seconds)}} / ${{formatMediaTime(telemetry.duration_seconds)}} (${{telemetry.played_percent.toFixed(2)}}%)`;
  const capturePlaybackException = card => {{
    const input = capturePlaybackTelemetry(card.querySelector('[data-role="input"]'));
    const target = capturePlaybackTelemetry(card.querySelector('[data-role="target"]'));
    return {{kind: "{PLAYBACK_EXCEPTION_KIND}", input, target}};
  }};
  const updateMediaControls = video => {{
    const shell = video.closest("[data-media-shell]");
    const controls = shell.querySelector("[data-media-controls]");
    const toggle = controls.querySelector("[data-media-toggle]");
    const seek = controls.querySelector("[data-media-seek]");
    const mute = controls.querySelector("[data-media-mute]");
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    seek.value = duration > 0 ? String(Math.round(video.currentTime / duration * 1000)) : "0";
    seek.disabled = duration <= 0;
    controls.querySelector("[data-media-time]").textContent =
      `${{formatMediaTime(video.currentTime)}} / ${{formatMediaTime(video.duration)}}`;
    toggle.textContent = video.paused ? "Play" : "Pause";
    toggle.setAttribute("aria-label", `${{video.paused ? "Play" : "Pause"}} ${{video.dataset.role}} video`);
    mute.textContent = video.muted ? "Unmute" : "Mute";
    mute.setAttribute("aria-label", `${{video.muted ? "Unmute" : "Mute"}} ${{video.dataset.role}} video`);
  }};
  let fallbackExpandedShell = null;
  let lastExpandButton = null;
  const updateExpandControls = () => {{
    document.querySelectorAll("[data-media-shell]").forEach(shell => {{
      const button = shell.querySelector("[data-media-expand]");
      const expanded = document.fullscreenElement === shell
        || shell.classList.contains("media-expanded");
      button.textContent = expanded ? "Close" : "Enlarge";
      button.setAttribute(
        "aria-label",
        `${{expanded ? "Close enlarged" : "Enlarge"}} ${{shell.querySelector("video").dataset.role}} video`
      );
      button.setAttribute("aria-pressed", String(expanded));
    }});
  }};
  const closeFallbackExpanded = () => {{
    if (!fallbackExpandedShell) return;
    fallbackExpandedShell.classList.remove("media-expanded");
    fallbackExpandedShell = null;
    document.body.style.overflow = "";
    updateExpandControls();
    lastExpandButton?.focus();
    lastExpandButton = null;
  }};
  const toggleExpanded = async (shell, button) => {{
    lastExpandButton = button;
    if (document.fullscreenElement === shell) {{
      await document.exitFullscreen();
      return;
    }}
    if (shell.classList.contains("media-expanded")) {{
      closeFallbackExpanded();
      return;
    }}
    try {{
      if (!shell.requestFullscreen) throw new Error("Fullscreen API unavailable");
      await shell.requestFullscreen();
      updateExpandControls();
    }} catch (_error) {{
      closeFallbackExpanded();
      fallbackExpandedShell = shell;
      shell.classList.add("media-expanded");
      document.body.style.overflow = "hidden";
      updateExpandControls();
    }}
  }};
  const bindMediaControls = (card, video) => {{
    const shell = video.closest("[data-media-shell]");
    const controls = shell.querySelector("[data-media-controls]");
    const input = card.querySelector('[data-role="input"]');
    const target = card.querySelector('[data-role="target"]');
    controls.querySelector("[data-media-toggle]").addEventListener("click", async () => {{
      const session = activePairSession(card);
      if (mode === "continuation" && session) {{
        const expectedRole = session.phase === "input" ? "input" : "target";
        if (video.dataset.role !== expectedRole) cancelPairSession(card);
      }}
      const master = mode === "synchronized" ? input : video;
      [input, target].forEach(ensureLoaded);
      if (master.paused) {{
        if (mode === "synchronized") {{
          await playSynchronizedPair(card, input, target);
        }} else {{
          await master.play().catch(() => {{
            stopPairWithError(
              card,
              input,
              target,
              mediaFailureText(master, "play")
            );
          }});
        }}
      }} else if (mode === "synchronized") {{
        input.pause();
        target.pause();
      }} else {{
        master.pause();
      }}
    }});
    controls.querySelector("[data-media-seek]").addEventListener("input", event => {{
      cancelPairSession(card);
      [input, target].forEach(ensureLoaded);
      const master = mode === "synchronized" ? input : video;
      if (!Number.isFinite(master.duration) || master.duration <= 0) return;
      const nextTime = master.duration * Number(event.target.value) / 1000;
      master.currentTime = nextTime;
      if (mode === "synchronized" && Number.isFinite(target.duration)) {{
        target.currentTime = Math.min(nextTime, target.duration);
      }}
    }});
    controls.querySelector("[data-media-mute]").addEventListener("click", () => {{
      video.muted = !video.muted;
      updateMediaControls(video);
    }});
    controls.querySelector("[data-media-expand]").addEventListener(
      "click",
      event => toggleExpanded(shell, event.currentTarget)
    );
    ["loadedmetadata", "durationchange", "timeupdate", "play", "pause", "ended", "volumechange"]
      .forEach(name => video.addEventListener(name, () => updateMediaControls(video)));
    video.addEventListener("error", () => {{
      stopPairWithError(
        card,
        input,
        target,
        mediaFailureText(video, "load")
      );
    }});
    video.controls = false;
    updateMediaControls(video);
  }};
  const startCard = async card => {{
    const input = card.querySelector('[data-role="input"]');
    const target = card.querySelector('[data-role="target"]');
    cancelPairSession(card);
    const session = {{
      active: true,
      role: activeRole,
      mode,
      phase: "preparing",
      inputEnded: false,
      targetEnded: false
    }};
    playbackSessions.set(card, session);
    const currentSession = () => activePairSession(card) === session;
    try {{
      await preparePair(card, input, target);
    }} catch (error) {{
      if (currentSession()) {{
        const message = error instanceof Error && error.message
          ? error.message
          : "Input or Target failed to load. Input and Target were stopped; refresh and retry.";
        stopPairWithError(card, input, target, message);
      }}
      return;
    }}
    if (!currentSession()) return;
    session.phase = mode === "continuation" ? "input" : "synchronized";
    if (mode === "continuation") {{
      const advanceToTarget = async () => {{
        if (!currentSession() || session.phase !== "input") return;
        if (!atPlaybackEnd(input)) return;
        session.inputEnded = true;
        session.phase = "target";
        target.currentTime = 0;
        await target.play().catch(() => {{
          stopPairWithError(
            card,
            input,
            target,
            mediaFailureText(target, "play")
          );
        }});
      }};
      const completeTarget = () => {{
        if (!currentSession() || session.phase !== "target" || !session.inputEnded) return;
        if (!atPlaybackEnd(target)) return;
        session.targetEnded = true;
        markPairCompleted(card, session);
      }};
      input.onended = advanceToTarget;
      input.onpause = advanceToTarget;
      target.onended = completeTarget;
      target.onpause = completeTarget;
      await input.play().catch(() => {{
        stopPairWithError(
          card,
          input,
          target,
          mediaFailureText(input, "play")
        );
      }});
    }} else {{
      session.phase = "starting";
      const sync = () => {{
        if (!currentSession() || session.inputEnded || session.targetEnded
            || input.ended || target.ended) return;
        if (Math.abs(target.currentTime - input.currentTime) > .04) {{
          target.currentTime = Math.min(input.currentTime, target.duration || input.currentTime);
        }}
      }};
      const finishIfReady = () => {{
        if (currentSession() && session.inputEnded && session.targetEnded) {{
          markPairCompleted(card, session);
        }}
      }};
      input.onseeking = sync;
      input.ontimeupdate = sync;
      input.onpause = () => {{
        if (!currentSession()) return;
        if (session.phase === "starting") return;
        if (atPlaybackEnd(input)) {{
          session.inputEnded = true;
          if (!session.targetEnded && !target.ended) target.play().catch(() => {{
            stopPairWithError(
              card,
              input,
              target,
              mediaFailureText(target, "play")
            );
          }});
          finishIfReady();
        }} else {{
          target.pause();
        }}
      }};
      input.onplay = () => {{
        if (currentSession() && session.phase !== "starting"
            && !session.targetEnded && !target.ended) {{
          target.play().catch(() => {{
            stopPairWithError(
              card,
              input,
              target,
              mediaFailureText(target, "play")
            );
          }});
        }}
      }};
      input.onended = () => {{
        if (!currentSession()) return;
        session.inputEnded = true;
        if (!session.targetEnded && !target.ended) target.play().catch(() => {{
          stopPairWithError(
            card,
            input,
            target,
            mediaFailureText(target, "play")
          );
        }});
        finishIfReady();
      }};
      const handleSynchronizedTargetPause = () => {{
        if (!currentSession()) return;
        if (session.phase === "starting") return;
        if (atPlaybackEnd(target)) {{
          session.targetEnded = true;
          finishIfReady();
        }} else {{
          input.pause();
        }}
      }};
      target.onended = handleSynchronizedTargetPause;
      target.onpause = handleSynchronizedTargetPause;
      const started = await playSynchronizedPair(card, input, target);
      if (started && currentSession()) session.phase = "synchronized";
    }}
  }};
  cards.forEach(card => {{
    card.querySelector("[data-start]").onclick = () => startCard(card);
    card.querySelector("[data-replay]").onclick = () => startCard(card);
    card.querySelectorAll("video").forEach(video => {{
      bindMediaControls(card, video);
    }});
  }});
  document.querySelectorAll("[data-playback-exception]").forEach(button => {{
    button.addEventListener("click", () => {{
      const card = button.closest("[data-sample]");
      const sampleId = card.dataset.sample;
      if (!roleAdmitted(activeRole) || isOfficial(activeRole)
          || fullyPlayedFor(activeRole, sampleId)) return;
      let playbackException;
      try {{
        playbackException = capturePlaybackException(card);
      }} catch (error) {{
        alert(error.message);
        return;
      }}
      const message = [
        "Record a video-stalled exception for this sample?",
        `Input: ${{formatPlaybackTelemetry(playbackException.input)}}`,
        `Target: ${{formatPlaybackTelemetry(playbackException.target)}}`,
        "This telemetry will be included in the exported JSON and attestation."
      ].join("\\n");
      if (!window.confirm(message)) return;
      const state = roleState(activeRole);
      state.completed[sampleId] = {{
        pair: true,
        mode: "{PLAYBACK_EXCEPTION_KIND}",
        playback_exception: playbackException
      }};
      update();
    }});
  }});
  decisionToggle.addEventListener("click", () => {{
    setDecisionCollapsed(!decisionPanel.classList.contains("is-collapsed"));
  }});
  document.getElementById("next-incomplete").addEventListener(
    "click",
    nearestIncomplete
  );
  document.addEventListener("fullscreenchange", () => {{
    updateExpandControls();
    if (!document.fullscreenElement && lastExpandButton) {{
      lastExpandButton.focus();
      lastExpandButton = null;
    }}
  }});
  document.addEventListener("keydown", event => {{
    if (event.key === "Escape" && fallbackExpandedShell) closeFallbackExpanded();
  }});
  document.querySelectorAll("[data-human-check]").forEach(box => {{
    box.addEventListener("change", () => {{
      const state = roleState(activeRole);
      const sampleId = box.dataset.checkSample;
      const checkId = box.dataset.checkId;
      state.checks[sampleId] ||= {{}};
      state.checks[sampleId][checkId] = box.checked;
      update();
    }});
  }});
  document.querySelectorAll("[data-complete-sample]").forEach(button => {{
    button.addEventListener("click", () => {{
      const sampleId = button.dataset.completeSample;
      if (!roleAdmitted(activeRole) || isOfficial(activeRole)) return;
      if (!completeFor(activeRole, sampleId)) {{
        throw new Error("Complete Input and Target playback before checking this sample.");
      }}
      const state = roleState(activeRole);
      state.checks[sampleId] = Object.fromEntries(
        checkIds.map(checkId => [checkId, true])
      );
      update();
    }});
  }});
  document.getElementById("role-owner").onclick = () => setRole("owner");
  document.getElementById("role-evaluator").onclick = () => setRole("human-evaluator");
  document.getElementById("pass").onclick = () => {{
    roleState(activeRole).decision = "PASS";
    update();
  }};
  document.getElementById("fail").onclick = () => {{
    roleState(activeRole).decision = "FAIL";
    update();
  }};
  document.getElementById("export").onclick = () => {{
    const value = buildExport();
    const blob = new Blob([JSON.stringify(value,null,2)+"\\n"],{{type:"application/json"}});
    const link=document.createElement("a");
    link.href=URL.createObjectURL(blob);
    link.download=`tv2v-${{digest.slice(0,12)}}-${{activeRole}}-${{
      value.decision.toLowerCase()
    }}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  }};
  document.getElementById("import-attestation").addEventListener("change", async event => {{
    const file = event.target.files?.[0];
    if (!file) return;
    try {{
      importAttestation(JSON.parse(await file.text()));
    }} catch (error) {{
      alert(error.message);
    }} finally {{
      event.target.value = "";
    }}
  }});
  window.tv2vReview = Object.freeze({{
    getState,
    setRole,
    importAttestation,
    buildExport
  }});
  window.tv2vReviewState = getState;
  setDecisionCollapsed(Boolean(uiSaved.decisionCollapsed));
  updateExpandControls();
  update();
}})();
</script>
</body>
</html>
"""


def resource_records(
    evidence: dict[str, Any],
    hosted_url: str,
    html_digest: str,
    html_bytes: int,
):
    records = [
        {
            "kind": "html",
            "sample_id": None,
            "url": hosted_url,
            "bytes": html_bytes,
            "sha256": html_digest,
        }
    ]
    for sample in evidence["samples"]:
        for role in ("input", "target"):
            media = sample["media"][role]
            records.append(
                {
                    "kind": role,
                    "sample_id": sample["sample_id"],
                    "url": media["url"],
                    "bytes": media["bytes"],
                    "sha256": media["sha256"],
                }
            )
    return records


def validate_http_verification(
    value: dict[str, Any],
    evidence: dict[str, Any],
    *,
    expected_records: list[dict[str, Any]],
    hosted_url: str,
) -> dict[str, Any]:
    report = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "evidence_digest",
            "hosted_url",
            "resources",
            "completed_at_utc",
            "verification_digest",
        ),
        "HTTP verification",
    )
    if report["schema_version"] != HTTP_VERIFICATION_SCHEMA:
        raise ContractError("HTTP verification schema_version is invalid")
    if report["workflow"] != WORKFLOW:
        raise ContractError("HTTP verification workflow is invalid")
    if report["evidence_digest"] != evidence["evidence_digest"]:
        raise ContractError("HTTP verification evidence_digest differs")
    if report["hosted_url"] != hosted_url:
        raise ContractError("HTTP verification hosted_url differs")
    resources = require_list(report["resources"], "HTTP verification.resources")
    normalized: list[dict[str, Any]] = []
    for index, value in enumerate(resources):
        field = f"HTTP verification.resources[{index}]"
        record = require_exact_keys(
            value,
            ("kind", "sample_id", "url", "bytes", "sha256", "status"),
            field,
        )
        if record["kind"] not in {"html", "input", "target"}:
            raise ContractError(f"{field}.kind is invalid")
        if record["sample_id"] is not None:
            require_string(record["sample_id"], f"{field}.sample_id")
        url = require_string(record["url"], f"{field}.url")
        if not url.startswith(("http://", "https://")):
            raise ContractError(f"{field}.url must use HTTP(S)")
        require_integer(record["bytes"], f"{field}.bytes", 1)
        require_digest(record["sha256"], f"{field}.sha256")
        if record["status"] != "PASS":
            raise ContractError(f"{field}.status must equal PASS")
        normalized.append(
            {
                "kind": record["kind"],
                "sample_id": record["sample_id"],
                "url": record["url"],
                "bytes": record["bytes"],
                "sha256": record["sha256"],
            }
        )
    if normalized != expected_records:
        raise ContractError(
            "HTTP verification resources differ from complete expected resource order"
        )
    require_timestamp(report["completed_at_utc"], "HTTP verification.completed_at_utc")
    digest = require_digest(
        report["verification_digest"], "HTTP verification.verification_digest"
    )
    if digest != record_digest(report, "verification_digest"):
        raise ContractError("HTTP verification digest does not match canonical report")
    return report


def stream_http_identity(url: str, *, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "tv2v-workflow-3.5-http-verifier/1"},
    )
    hostname = urllib.parse.urlparse(url).hostname
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if hostname in {"127.0.0.1", "::1", "localhost"}
        else None
    )
    digest = hashlib.sha256()
    size = 0
    try:
        response_open = opener.open if opener is not None else urllib.request.urlopen
        with response_open(request, timeout=timeout) as response:
            status = response.getcode()
            if status != 200:
                raise ContractError(f"HTTP {status} for {url}")
            for block in iter(lambda: response.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,
    ) as error:
        raise ContractError(f"HTTP read failed for {url}: {error}") from error
    if size <= 0:
        raise ContractError(f"HTTP resource is empty: {url}")
    return {"bytes": size, "sha256": digest.hexdigest()}


def verify_live_http_records(
    expected_records: list[dict[str, Any]],
    *,
    timeout: float,
) -> list[dict[str, Any]]:
    observed_records: list[dict[str, Any]] = []
    for expected in expected_records:
        observed = stream_http_identity(expected["url"], timeout=timeout)
        if observed["bytes"] != expected["bytes"]:
            raise ContractError(
                f"HTTP bytes differ for {expected['url']}: "
                f"expected={expected['bytes']} observed={observed['bytes']}"
            )
        if observed["sha256"] != expected["sha256"]:
            raise ContractError(f"HTTP SHA-256 differs for {expected['url']}")
        observed_records.append({**expected, "status": "PASS"})
    return observed_records


def attestation_markdown(attestation: dict[str, Any]) -> str:
    title = (
        "Owner media decision"
        if attestation["role"] == "owner"
        else "Human Evaluator media decision"
    )
    payload = json.dumps(attestation, ensure_ascii=False, indent=2)
    return (
        f"## {title} — {attestation['result']}\n\n"
        f"- Workflow: `{attestation['workflow']}`\n"
        f"- Stage: `{attestation['stage']}`\n"
        f"- Current head: `{attestation['current_head_sha']}`\n"
        f"- Evidence: `{attestation['evidence_digest']}`\n"
        f"- Publication: `{attestation['publication_digest']}`\n"
        f"- Hosted HTML: {attestation['hosted_url']}\n"
        f"- Complete reviewed samples: {len(attestation['reviewed_sample_ids'])}\n"
        f"- Checks per sample: {len(HUMAN_CHECK_IDS)}\n"
        f"- Checklist: `{attestation['checklist_digest']}`\n"
        f"- Review export: `{attestation['review_export_digest']}`\n"
        f"- Response: {attestation['response']}\n\n"
        "<!-- tv2v-human-attestation:start -->\n"
        "```json\n"
        f"{payload}\n"
        "```\n"
        "<!-- tv2v-human-attestation:end -->\n"
    )


def extract_attestations(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, str) or not body:
        return []
    values: list[dict[str, Any]] = []
    for match in ATTESTATION_BLOCK.finditer(body):
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError as error:
            raise ContractError(
                f"GitHub attestation block contains invalid JSON: {error}"
            ) from error
        if not isinstance(value, dict):
            raise ContractError("GitHub attestation block must contain one object")
        values.append(value)
    return values


def _github_actor(record: dict[str, Any], field: str) -> str:
    user = record.get("user")
    if not isinstance(user, dict):
        raise ContractError(f"{field}.user is missing")
    return require_string(user.get("login"), f"{field}.user.login")


def _event_time(value: Any, field: str) -> dt.datetime:
    text = require_timestamp(value, field)
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def select_github_attestations(
    pull_request: dict[str, Any],
    comments: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
    evidence: dict[str, Any],
    publication: dict[str, Any],
    *,
    current_head: str,
    evaluator_login: str,
    repository: Path | None = None,
    repository_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pr_user = pull_request.get("user")
    if not isinstance(pr_user, dict):
        raise ContractError("GitHub pull request user is missing")
    owner_login = require_string(
        pr_user.get("login"), "GitHub pull request user.login"
    )
    if owner_login.casefold() == evaluator_login.casefold():
        raise ContractError(
            "designated Human Evaluator must differ from the PR author"
        )
    diagnostics: list[dict[str, Any]] = []
    owner_candidates: list[
        tuple[dt.datetime, dict[str, Any], int | None, dict[str, Any] | None]
    ] = []
    evaluator_candidates: list[
        tuple[dt.datetime, dict[str, Any], int | None, dict[str, Any] | None]
    ] = []

    for index, comment in enumerate(comments):
        try:
            blocks = extract_attestations(comment.get("body"))
        except ContractError as error:
            diagnostics.append(
                {
                    "surface": "issue-comment",
                    "id": comment.get("id"),
                    "reason": str(error),
                }
            )
            continue
        for value in blocks:
            try:
                actor = _github_actor(comment, f"comments[{index}]")
                if actor != owner_login:
                    raise ContractError(
                        "Owner attestation must be posted by the PR author"
                    )
                if value.get("actor") != actor:
                    raise ContractError(
                        "Owner attestation actor differs from GitHub actor"
                    )
                validated = validate_attestation(
                    value,
                    evidence,
                    publication,
                    expected_role="owner",
                )
                carry_forward = None
                if validated["current_head_sha"] != current_head:
                    if repository is None or repository_binding is None:
                        raise ContractError("attestation current_head_sha is stale")
                    carry_forward = attest_current_head_or_carry_forward(
                        validated,
                        evidence,
                        publication,
                        repository_binding,
                        repository=repository,
                        current_head=current_head,
                    )
                submitted = _event_time(
                    comment.get("created_at"),
                    f"comments[{index}].created_at",
                )
                owner_candidates.append(
                    (submitted, validated, comment.get("id"), carry_forward)
                )
            except ContractError as error:
                diagnostics.append(
                    {
                        "surface": "issue-comment",
                        "id": comment.get("id"),
                        "reason": str(error),
                    }
                )

    expected_review_state = {
        "PASS": "APPROVED",
        "FAIL": "CHANGES_REQUESTED",
    }
    for index, review in enumerate(reviews):
        try:
            blocks = extract_attestations(review.get("body"))
        except ContractError as error:
            diagnostics.append(
                {
                    "surface": "pull-request-review",
                    "id": review.get("id"),
                    "reason": str(error),
                }
            )
            continue
        for value in blocks:
            try:
                actor = _github_actor(review, f"reviews[{index}]")
                if actor != evaluator_login:
                    raise ContractError(
                        "Evaluator review actor differs from designated evaluator"
                    )
                if value.get("actor") != actor:
                    raise ContractError(
                        "Evaluator attestation actor differs from GitHub actor"
                    )
                validated = validate_attestation(
                    value,
                    evidence,
                    publication,
                    expected_role="human-evaluator",
                )
                if review.get("commit_id") not in {
                    validated["current_head_sha"],
                    current_head,
                }:
                    raise ContractError(
                        "Evaluator formal review is on a stale head or differs "
                        "from its attestation"
                    )
                carry_forward = None
                if validated["current_head_sha"] != current_head:
                    if repository is None or repository_binding is None:
                        raise ContractError(
                            "Evaluator formal review is on a stale head"
                        )
                    carry_forward = attest_current_head_or_carry_forward(
                        validated,
                        evidence,
                        publication,
                        repository_binding,
                        repository=repository,
                        current_head=current_head,
                    )
                expected = expected_review_state[validated["result"]]
                if review.get("state") != expected:
                    raise ContractError(
                        f"Evaluator {validated['result']} requires GitHub "
                        f"review state {expected}"
                    )
                submitted = _event_time(
                    review.get("submitted_at"),
                    f"reviews[{index}].submitted_at",
                )
                evaluator_candidates.append(
                    (submitted, validated, review.get("id"), carry_forward)
                )
            except ContractError as error:
                diagnostics.append(
                    {
                        "surface": "pull-request-review",
                        "id": review.get("id"),
                        "reason": str(error),
                    }
                )

    owner_candidates.sort(key=lambda item: item[0])
    evaluator_candidates.sort(key=lambda item: item[0])
    owner_record = owner_candidates[-1] if owner_candidates else None
    evaluator_record = (
        evaluator_candidates[-1] if evaluator_candidates else None
    )
    if owner_record is not None and evaluator_record is not None:
        if evaluator_record[0] < owner_record[0]:
            diagnostics.append(
                {
                    "surface": "pull-request-review",
                    "id": evaluator_record[2],
                    "reason": "Evaluator review predates current Owner attestation",
                }
            )
            evaluator_record = None
    return {
        "owner": owner_record[1] if owner_record else None,
        "owner_comment_id": owner_record[2] if owner_record else None,
        "owner_carry_forward": owner_record[3] if owner_record else None,
        "evaluator": evaluator_record[1] if evaluator_record else None,
        "evaluator_review_id": evaluator_record[2] if evaluator_record else None,
        "evaluator_carry_forward": (
            evaluator_record[3] if evaluator_record else None
        ),
        "carry_forward_records": [
            record
            for record in (
                owner_record[3] if owner_record else None,
                evaluator_record[3] if evaluator_record else None,
            )
            if record is not None
        ],
        "invalid_records": diagnostics,
    }


def derive_state(
    evidence: dict[str, Any],
    publication: dict[str, Any],
    repository_binding: dict[str, Any],
    *,
    current_head: str,
    owner: dict[str, Any] | None,
    evaluator: dict[str, Any] | None,
    official_github: bool = False,
) -> dict[str, Any]:
    if owner is None:
        state = "OWNER_MEDIA_REQUIRED"
        next_actor = "owner"
        ready = False
    elif owner["result"] == "FAIL":
        state = "OWNER_MEDIA_FAILED"
        next_actor = "owner-agent"
        ready = False
    elif evaluator is None:
        state = "EVALUATOR_MEDIA_REQUIRED"
        next_actor = "human-evaluator"
        ready = False
    elif evaluator["result"] == "FAIL":
        state = "EVALUATOR_MEDIA_FAILED"
        next_actor = "owner-agent"
        ready = False
    elif not official_github:
        state = "DECISION_DRAFT_READY"
        next_actor = "human-evaluator"
        ready = False
    else:
        state = (
            "READY_TO_MERGE"
            if evidence["stage"] == "gate-b"
            else "READY_TO_PROMOTE"
        )
        next_actor = "owner-agent"
        ready = True
    return {
        "workflow": WORKFLOW,
        "work_type": evidence["work_type"],
        "task": evidence["task"],
        "stage": evidence["stage"],
        "state": state,
        "next_actor": next_actor,
        "ready_to_advance": ready,
        "current_head": current_head,
        "evidence_digest": evidence["evidence_digest"],
        "publication_digest": publication["publication_digest"],
        "repository_binding": repository_binding,
        "owner_result": owner["result"] if owner else None,
        "evaluator_result": evaluator["result"] if evaluator else None,
    }


def validate_task_completion(
    gate_b: dict[str, Any],
    gate_c: dict[str, Any],
) -> dict[str, Any]:
    expected = (
        (gate_b, "gate-b", "READY_TO_MERGE"),
        (gate_c, "gate-c", "READY_TO_PROMOTE"),
    )
    for value, stage, state in expected:
        if value.get("workflow") != WORKFLOW:
            raise ContractError(f"{stage} task state workflow differs")
        if value.get("stage") != stage:
            raise ContractError(f"{stage} task state Stage differs")
        if value.get("state") != state or value.get("ready_to_advance") is not True:
            raise ContractError(f"{stage} official state is not ready")
        if value.get("owner_result") != "PASS":
            raise ContractError(f"{stage} Owner result is not PASS")
        if value.get("evaluator_result") != "PASS":
            raise ContractError(f"{stage} evaluator result is not PASS")
        require_sha(value.get("current_head"), f"{stage} current_head")
        require_digest(value.get("evidence_digest"), f"{stage} evidence_digest")
        require_digest(
            value.get("publication_digest"),
            f"{stage} publication_digest",
        )
        require_integer(
            value.get("pull_request_number"),
            f"{stage} pull_request_number",
            1,
        )
        require_string(
            value.get("github_repository"),
            f"{stage} github_repository",
        )
    gate_b_task = gate_b.get("task")
    gate_c_task = gate_c.get("task")
    if not isinstance(gate_b_task, dict) or not isinstance(gate_c_task, dict):
        raise ContractError("Gate B and Gate C task identities are missing")
    if (
        gate_b_task.get("id") != gate_c_task.get("id")
        or gate_b_task.get("name") != gate_c_task.get("name")
    ):
        raise ContractError("Gate B and Gate C task identities differ")
    gate_b_root = require_string(gate_b_task.get("root"), "gate-b task.root")
    gate_c_root = require_string(gate_c_task.get("root"), "gate-c task.root")
    if (
        "/not_ready/" not in f"/{gate_b_root}/"
        or "/ready/" not in f"/{gate_c_root}/"
        or Path(gate_b_root).name != Path(gate_c_root).name
    ):
        raise ContractError("Gate B and Gate C task roots do not form one promotion")
    if gate_b.get("work_type") != gate_c.get("work_type"):
        raise ContractError("Gate B and Gate C work types differ")
    if gate_b.get("github_repository") != gate_c.get("github_repository"):
        raise ContractError("Gate B and Gate C repositories differ")
    if gate_b["pull_request_number"] == gate_c["pull_request_number"]:
        raise ContractError("Gate B and Gate C must use separate PRs")
    completion = {
        "schema_version": TASK_COMPLETION_SCHEMA,
        "workflow": WORKFLOW,
        "status": "TASK_HUMAN_COMPLETE",
        "fully_ready": True,
        "github_repository": gate_b["github_repository"],
        "work_type": gate_b["work_type"],
        "task": {
            "id": gate_b_task["id"],
            "name": gate_b_task["name"],
            "gate_b_root": gate_b_root,
            "gate_c_root": gate_c_root,
        },
        "gate_b": {
            "pull_request_number": gate_b["pull_request_number"],
            "head": gate_b["current_head"],
            "state": gate_b["state"],
            "evidence_digest": gate_b["evidence_digest"],
            "publication_digest": gate_b["publication_digest"],
        },
        "gate_c": {
            "pull_request_number": gate_c["pull_request_number"],
            "head": gate_c["current_head"],
            "state": gate_c["state"],
            "evidence_digest": gate_c["evidence_digest"],
            "publication_digest": gate_c["publication_digest"],
        },
    }
    completion["final_write_lock"] = build_final_write_lock(
        github_repository=completion["github_repository"],
        work_type=completion["work_type"],
        task=completion["task"],
        gate_b=completion["gate_b"],
        gate_c=completion["gate_c"],
    )
    completion["task_completion_digest"] = record_digest(
        completion,
        "task_completion_digest",
    )
    return completion


def github_api_json(arguments: list[str]) -> Any:
    try:
        result = subprocess.run(
            ["gh", "api", *arguments],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise ContractError(
            f"cannot run read-only GitHub API client: {error}"
        ) from error
    if result.returncode != 0:
        message = result.stderr.strip() or "unknown gh api error"
        raise ContractError(f"read-only GitHub API call failed: {message}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ContractError("read-only GitHub API returned invalid JSON") from error


def github_paginated_list(endpoint: str) -> list[dict[str, Any]]:
    pages = github_api_json(["--paginate", "--slurp", endpoint])
    if not isinstance(pages, list):
        raise ContractError(f"GitHub API {endpoint} did not return pages")
    values: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, list) or not all(
            isinstance(item, dict) for item in page
        ):
            raise ContractError(f"GitHub API {endpoint} page is invalid")
        values.extend(page)
    return values


def review_contract_bundle_digest(contract_repository: Path) -> str:
    root = contract_repository.resolve()
    records: list[dict[str, str]] = []
    for relative in REVIEW_CONTRACT_PATHS:
        path = root / relative
        if not path.is_file():
            raise ContractError(f"trusted review contract file is missing: {relative}")
        records.append({"path": relative, "sha256": file_sha256(path)})
    return hashlib.sha256(canonical_json(records)).hexdigest()


def github_pull_identity(pull_request: dict[str, Any]) -> dict[str, Any]:
    head = pull_request.get("head")
    if not isinstance(head, dict):
        raise ContractError("GitHub pull request head is missing")
    user = pull_request.get("user")
    if not isinstance(user, dict):
        raise ContractError("GitHub pull request user is missing")
    draft = pull_request.get("draft")
    if not isinstance(draft, bool):
        raise ContractError("GitHub pull request draft state is missing")
    reviewers = pull_request.get("requested_reviewers")
    if not isinstance(reviewers, list):
        raise ContractError("GitHub requested_reviewers is missing")
    reviewer_logins: list[str] = []
    for index, reviewer in enumerate(reviewers):
        if not isinstance(reviewer, dict):
            raise ContractError(
                f"GitHub requested_reviewers[{index}] must be an object"
            )
        reviewer_logins.append(
            require_string(
                reviewer.get("login"),
                f"GitHub requested_reviewers[{index}].login",
            )
        )
    return {
        "current_head": require_sha(
            head.get("sha"), "GitHub pull request head.sha"
        ),
        "owner_login": require_string(
            user.get("login"), "GitHub pull request user.login"
        ),
        "draft": draft,
        "requested_reviewers": sorted(reviewer_logins, key=str.lower),
    }


def read_github_surface(
    *,
    github_repository: str,
    pr_number: int,
    evidence: dict[str, Any],
    publication: dict[str, Any],
    repository: Path,
    record_files: dict[str, tuple[Path, str]] | None = None,
) -> dict[str, Any]:
    prefix = f"repos/{github_repository}"
    pull_request = github_api_json([f"{prefix}/pulls/{pr_number}"])
    if not isinstance(pull_request, dict):
        raise ContractError("GitHub pull request response is invalid")
    pull_identity = github_pull_identity(pull_request)
    current_head = pull_identity["current_head"]
    record_paths: dict[str, str] = {}
    for name, (path, label) in (record_files or {}).items():
        record_paths[name] = verify_file_at_commit(
            repository,
            path,
            current_head,
            field=label,
        )
    repository_binding = verify_repository_binding(
        evidence,
        repository=repository,
        current_head=current_head,
    )
    comments = github_paginated_list(
        f"{prefix}/issues/{pr_number}/comments?per_page=100"
    )
    reviews = github_paginated_list(
        f"{prefix}/pulls/{pr_number}/reviews?per_page=100"
    )
    selected = select_github_attestations(
        pull_request,
        comments,
        reviews,
        evidence,
        publication,
        current_head=current_head,
        evaluator_login=evidence["human_evaluator_login"],
        repository=repository,
        repository_binding=repository_binding,
    )
    state = derive_state(
        evidence,
        publication,
        repository_binding,
        current_head=current_head,
        owner=selected["owner"],
        evaluator=selected["evaluator"],
        official_github=True,
    )
    return {
        **pull_identity,
        "pull_request": pull_request,
        "selected": selected,
        "state": state,
        "record_paths": record_paths,
    }


def github_surface_identity(surface: dict[str, Any]) -> dict[str, Any]:
    selected = surface["selected"]
    owner = selected["owner"]
    evaluator = selected["evaluator"]
    owner_carry_forward = selected.get("owner_carry_forward")
    evaluator_carry_forward = selected.get("evaluator_carry_forward")
    return {
        "current_head": surface["current_head"],
        "owner_login": surface["owner_login"],
        "draft": surface["draft"],
        "requested_reviewers": surface["requested_reviewers"],
        "state": surface["state"]["state"],
        "owner_comment_id": selected["owner_comment_id"],
        "owner_attestation_digest": (
            owner["attestation_digest"] if owner is not None else None
        ),
        "evaluator_review_id": selected["evaluator_review_id"],
        "evaluator_attestation_digest": (
            evaluator["attestation_digest"] if evaluator is not None else None
        ),
        "owner_carry_forward_digest": (
            owner_carry_forward["carry_forward_digest"]
            if owner_carry_forward is not None
            else None
        ),
        "evaluator_carry_forward_digest": (
            evaluator_carry_forward["carry_forward_digest"]
            if evaluator_carry_forward is not None
            else None
        ),
    }


def validate_github_projection(
    surface: dict[str, Any],
    *,
    evaluator_login: str,
) -> None:
    state = surface["state"]["state"]
    expected = github_projection(state, evaluator_login)
    observed_reviewers = sorted(
        login.lower() for login in surface["requested_reviewers"]
    )
    expected_reviewers = sorted(
        login.lower() for login in expected["requested_reviewers"]
    )
    if surface["draft"] is not expected["draft"]:
        raise ContractError(
            f"GitHub Draft/Ready projection differs for {state}: "
            f"expected draft={expected['draft']} observed draft={surface['draft']}"
        )
    if observed_reviewers != expected_reviewers:
        raise ContractError(
            f"GitHub requested reviewer projection differs for {state}: "
            f"expected={expected['requested_reviewers']} "
            f"observed={surface['requested_reviewers']}"
        )


def create_review_checkpoint_receipt(
    *,
    surface: dict[str, Any],
    evidence: dict[str, Any],
    publication: dict[str, Any],
    expected_records: list[dict[str, Any]],
    github_repository: str,
    contract_repository: Path,
    purpose: str,
    verified_at: dt.datetime | None = None,
) -> dict[str, Any]:
    if purpose not in {"presentation", "decision-publication"}:
        raise ContractError("review checkpoint purpose is invalid")
    now = verified_at or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        raise ContractError("review checkpoint time must include a timezone")
    now = now.astimezone(dt.timezone.utc)
    expires = now + dt.timedelta(seconds=REVIEW_CHECKPOINT_TTL_SECONDS)
    identity = github_surface_identity(surface)
    value = {
        "schema_version": REVIEW_CHECKPOINT_SCHEMA,
        "workflow": WORKFLOW,
        "usage_scope": "same-agent-local",
        "externalization_allowed": False,
        "verification_basis": REVIEW_CHECKPOINT_VERIFICATION_BASIS,
        "hosted_resources_streamed": False,
        "purpose": purpose,
        "github_repository": github_repository,
        "pull_request_number": evidence["pull_request"]["number"],
        "stage": evidence["stage"],
        "current_head": identity["current_head"],
        "evidence_digest": evidence["evidence_digest"],
        "publication_digest": publication["publication_digest"],
        "hosted_url": publication["hosted_url"],
        "http_verification_digest": publication["http_verification_digest"],
        "resource_count": len(expected_records),
        "resources_sha256": hashlib.sha256(
            canonical_json(expected_records)
        ).hexdigest(),
        "contract_bundle_sha256": review_contract_bundle_digest(
            contract_repository
        ),
        "state": identity["state"],
        "owner_login": identity["owner_login"],
        "evaluator_login": evidence["human_evaluator_login"],
        "draft": identity["draft"],
        "requested_reviewers": identity["requested_reviewers"],
        "owner_comment_id": identity["owner_comment_id"],
        "owner_attestation_digest": identity["owner_attestation_digest"],
        "evaluator_review_id": identity["evaluator_review_id"],
        "evaluator_attestation_digest": identity[
            "evaluator_attestation_digest"
        ],
        "verified_at_utc": now.isoformat(),
        "expires_at_utc": expires.isoformat(),
    }
    value["checkpoint_digest"] = record_digest(value, "checkpoint_digest")
    return value


def _require_optional_integer(value: Any, field: str) -> int | None:
    if value is None:
        return None
    return require_integer(value, field, 1)


def _require_optional_digest(value: Any, field: str) -> str | None:
    if value is None:
        return None
    return require_digest(value, field)


def validate_review_checkpoint_receipt(
    value: Any,
    *,
    evidence: dict[str, Any],
    publication: dict[str, Any],
    expected_records: list[dict[str, Any]],
    github_repository: str,
    contract_repository: Path,
    expected_purpose: str,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    receipt = require_exact_keys(
        value,
        (
            "schema_version",
            "workflow",
            "usage_scope",
            "externalization_allowed",
            "verification_basis",
            "hosted_resources_streamed",
            "purpose",
            "github_repository",
            "pull_request_number",
            "stage",
            "current_head",
            "evidence_digest",
            "publication_digest",
            "hosted_url",
            "http_verification_digest",
            "resource_count",
            "resources_sha256",
            "contract_bundle_sha256",
            "state",
            "owner_login",
            "evaluator_login",
            "draft",
            "requested_reviewers",
            "owner_comment_id",
            "owner_attestation_digest",
            "evaluator_review_id",
            "evaluator_attestation_digest",
            "verified_at_utc",
            "expires_at_utc",
            "checkpoint_digest",
        ),
        "review checkpoint",
    )
    if receipt["schema_version"] != REVIEW_CHECKPOINT_SCHEMA:
        raise ContractError("review checkpoint schema_version is invalid")
    if receipt["workflow"] != WORKFLOW:
        raise ContractError("review checkpoint workflow is invalid")
    if receipt["usage_scope"] != "same-agent-local":
        raise ContractError("review checkpoint usage scope is invalid")
    if receipt["externalization_allowed"] is not False:
        raise ContractError("review checkpoint must remain local to one Agent")
    if receipt["verification_basis"] != REVIEW_CHECKPOINT_VERIFICATION_BASIS:
        raise ContractError("review checkpoint verification basis is invalid")
    if receipt["hosted_resources_streamed"] is not False:
        raise ContractError("review checkpoint must not restream hosted resources")
    if receipt["purpose"] != expected_purpose:
        raise ContractError(
            f"review checkpoint purpose must equal {expected_purpose}"
        )
    if receipt["github_repository"] != github_repository:
        raise ContractError("review checkpoint GitHub repository differs")
    require_string(
        receipt["github_repository"], "review checkpoint github_repository"
    )
    require_integer(
        receipt["pull_request_number"],
        "review checkpoint pull_request_number",
        1,
    )
    if receipt["pull_request_number"] != evidence["pull_request"]["number"]:
        raise ContractError("review checkpoint pull request differs")
    if receipt["stage"] != evidence["stage"]:
        raise ContractError("review checkpoint Stage differs")
    require_sha(receipt["current_head"], "review checkpoint current_head")
    if receipt["evidence_digest"] != evidence["evidence_digest"]:
        raise ContractError("review checkpoint evidence digest differs")
    if receipt["publication_digest"] != publication["publication_digest"]:
        raise ContractError("review checkpoint publication digest differs")
    if receipt["hosted_url"] != publication["hosted_url"]:
        raise ContractError("review checkpoint hosted URL differs")
    if (
        receipt["http_verification_digest"]
        != publication["http_verification_digest"]
    ):
        raise ContractError("review checkpoint HTTP report digest differs")
    if receipt["resource_count"] != len(expected_records):
        raise ContractError("review checkpoint resource count differs")
    resources_digest = hashlib.sha256(canonical_json(expected_records)).hexdigest()
    if receipt["resources_sha256"] != resources_digest:
        raise ContractError("review checkpoint resource set differs")
    contract_digest = review_contract_bundle_digest(contract_repository)
    if receipt["contract_bundle_sha256"] != contract_digest:
        raise ContractError("review checkpoint trusted contract bundle differs")
    if receipt["state"] not in {
        "OWNER_MEDIA_REQUIRED",
        "EVALUATOR_MEDIA_REQUIRED",
    }:
        raise ContractError("review checkpoint state is invalid")
    require_string(receipt["owner_login"], "review checkpoint owner_login")
    if receipt["evaluator_login"] != evidence["human_evaluator_login"]:
        raise ContractError("review checkpoint evaluator identity differs")
    require_boolean(receipt["draft"], "review checkpoint draft")
    reviewers = require_list(
        receipt["requested_reviewers"],
        "review checkpoint requested_reviewers",
        minimum=0,
    )
    if not all(isinstance(item, str) and item for item in reviewers):
        raise ContractError("review checkpoint requested_reviewers is invalid")
    if reviewers != sorted(reviewers, key=str.lower):
        raise ContractError("review checkpoint requested_reviewers is not canonical")
    owner_id = _require_optional_integer(
        receipt["owner_comment_id"], "review checkpoint owner_comment_id"
    )
    owner_digest = _require_optional_digest(
        receipt["owner_attestation_digest"],
        "review checkpoint owner_attestation_digest",
    )
    evaluator_id = _require_optional_integer(
        receipt["evaluator_review_id"], "review checkpoint evaluator_review_id"
    )
    evaluator_digest = _require_optional_digest(
        receipt["evaluator_attestation_digest"],
        "review checkpoint evaluator_attestation_digest",
    )
    if (owner_id is None) != (owner_digest is None):
        raise ContractError("review checkpoint Owner record is incomplete")
    if (evaluator_id is None) != (evaluator_digest is None):
        raise ContractError("review checkpoint evaluator record is incomplete")
    if receipt["state"] == "OWNER_MEDIA_REQUIRED" and owner_digest is not None:
        raise ContractError("Owner-required checkpoint already contains Owner record")
    if receipt["state"] == "EVALUATOR_MEDIA_REQUIRED" and owner_digest is None:
        raise ContractError("evaluator checkpoint is missing Owner record")
    if evaluator_digest is not None:
        raise ContractError("review checkpoint already contains evaluator decision")
    verified = _event_time(
        receipt["verified_at_utc"], "review checkpoint verified_at_utc"
    )
    expires = _event_time(
        receipt["expires_at_utc"], "review checkpoint expires_at_utc"
    )
    if expires - verified != dt.timedelta(seconds=REVIEW_CHECKPOINT_TTL_SECONDS):
        raise ContractError("review checkpoint validity window differs")
    current = now or dt.datetime.now(dt.timezone.utc)
    if current.tzinfo is None:
        raise ContractError("review checkpoint validation time needs a timezone")
    current = current.astimezone(dt.timezone.utc)
    if verified > current + dt.timedelta(seconds=60):
        raise ContractError("review checkpoint verification time is in the future")
    if current > expires:
        raise ContractError(
            "review checkpoint expired; do not mutate the PR head or publish "
            "a duplicate human record to refresh it: before publication rerun "
            "the same-purpose checkpoint, and after publication run "
            "github-state without --checkpoint-receipt"
        )
    digest = require_digest(
        receipt["checkpoint_digest"], "review checkpoint checkpoint_digest"
    )
    if digest != record_digest(receipt, "checkpoint_digest"):
        raise ContractError("review checkpoint digest does not match canonical receipt")
    return receipt


def validate_checkpoint_surface_transition(
    receipt: dict[str, Any],
    surface: dict[str, Any],
) -> None:
    identity = github_surface_identity(surface)
    for field in ("current_head", "owner_login"):
        if identity[field] != receipt[field]:
            raise ContractError(f"review checkpoint {field} drifted")
    for role in ("owner", "evaluator"):
        digest_field = f"{role}_attestation_digest"
        id_field = "owner_comment_id" if role == "owner" else "evaluator_review_id"
        if receipt[digest_field] is not None:
            if identity[digest_field] != receipt[digest_field]:
                raise ContractError(f"review checkpoint {role} attestation drifted")
            if identity[id_field] != receipt[id_field]:
                raise ContractError(f"review checkpoint {role} GitHub record drifted")
    allowed_transitions = {
        "OWNER_MEDIA_REQUIRED": {
            "OWNER_MEDIA_REQUIRED",
            "OWNER_MEDIA_FAILED",
            "EVALUATOR_MEDIA_REQUIRED",
        },
        "EVALUATOR_MEDIA_REQUIRED": {
            "EVALUATOR_MEDIA_REQUIRED",
            "EVALUATOR_MEDIA_FAILED",
            "READY_TO_MERGE",
            "READY_TO_PROMOTE",
        },
    }
    allowed = allowed_transitions.get(receipt["state"], {receipt["state"]})
    if identity["state"] not in allowed:
        raise ContractError(
            "review checkpoint GitHub state changed outside the allowed "
            f"decision transition: {receipt['state']} -> {identity['state']}"
        )
    if identity["state"] == receipt["state"]:
        if identity["draft"] is not receipt["draft"]:
            raise ContractError("review checkpoint Draft/Ready state drifted")
        if identity["requested_reviewers"] != receipt["requested_reviewers"]:
            raise ContractError("review checkpoint requested reviewers drifted")


def command_contract_repository(args: argparse.Namespace) -> Path:
    return (args.contract_repository or args.repository).resolve()


def command_path(args: argparse.Namespace, path: Path) -> Path:
    return path if path.is_absolute() else args.repository.resolve() / path


def command_seal_evidence(args: argparse.Namespace) -> dict[str, Any]:
    input_path = command_path(args, args.input)
    output_path = command_path(args, args.output)
    value = load_json(input_path)
    value["evidence_digest"] = record_digest(value, "evidence_digest")
    validate_evidence(
        value,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
        require_all_pass=not args.allow_failures,
    )
    write_json(output_path, value)
    return {
        "status": "SEALED",
        "output": str(output_path),
        "evidence_digest": value["evidence_digest"],
    }


def command_validate_evidence(args: argparse.Namespace) -> dict[str, Any]:
    value = load_json(command_path(args, args.evidence))
    validate_evidence(
        value,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
        require_all_pass=not args.allow_failures,
    )
    binding = None
    if args.current_head:
        binding = verify_repository_binding(
            value,
            repository=args.repository,
            current_head=args.current_head,
        )
    return {
        "status": "PASS",
        "stage": value["stage"],
        "evidence_digest": value["evidence_digest"],
        "sample_count": len(value["samples"]),
        "repository_binding": binding,
    }


def command_tree_digest(args: argparse.Namespace) -> dict[str, Any]:
    digest = git_tree_digest(args.repository, args.commit, args.path)
    return {"commit": args.commit, "paths": args.path, "sha256": digest}


def command_plan_pr(args: argparse.Namespace) -> dict[str, Any]:
    if args.stage == "maintenance":
        if args.state:
            raise ContractError(
                "Maintenance has no Gate B/C human-media GitHub projection"
            )
        if args.evaluator_login:
            raise ContractError("Maintenance does not designate a Human Evaluator")
        evaluator = None
    else:
        if not args.evaluator_login:
            raise ContractError(
                "Gate B/C plan-pr requires explicit --evaluator-login"
            )
        evaluator = validate_evaluator_assignment(
            args.evaluator_login,
            contract_repository=args.contract_repository.resolve(),
            owner_login=args.owner,
            new_assignment=True,
        )
    identity = canonical_pr_identity(
        owner=args.owner,
        work_type=args.work_type,
        task_id=args.task_id,
        task_name=args.task_name,
        stage=args.stage,
    )
    result: dict[str, Any] = {
        "workflow": WORKFLOW,
        "status": "PLANNED",
        **identity,
        "base_branch": "dev",
        "branch_is_routing_hint_only": True,
        "actual_state_source": (
            "validated Stage evidence plus official current-head GitHub attestations"
        ),
        "designated_evaluator": (
            evaluator["github_login"] if evaluator is not None else None
        ),
        "evaluator_roster": EVALUATOR_ROSTER_PATH,
    }
    if args.state:
        result["github_projection"] = github_projection(
            args.state,
            evaluator["github_login"],
        )
    return result


def command_list_evaluators(args: argparse.Namespace) -> dict[str, Any]:
    evaluators = eligible_evaluators(
        contract_repository=args.contract_repository.resolve(),
        owner_login=args.owner,
    )
    return {
        "workflow": WORKFLOW,
        "status": "PASS",
        "selection_mode": "explicit-owner-selection",
        "owner": args.owner,
        "roster": EVALUATOR_ROSTER_PATH,
        "eligible_evaluators": evaluators,
    }


def command_check_evaluator_access(args: argparse.Namespace) -> dict[str, Any]:
    evaluator = validate_evaluator_assignment(
        args.evaluator_login,
        contract_repository=args.contract_repository.resolve(),
        owner_login=args.owner,
        new_assignment=True,
    )
    endpoint = (
        f"repos/{args.github_repository}/collaborators/"
        f"{evaluator['github_login']}/permission"
    )
    permission = github_api_json([endpoint])
    if not isinstance(permission, dict):
        raise ContractError("GitHub collaborator permission response is invalid")
    user = permission.get("user")
    if not isinstance(user, dict):
        raise ContractError("GitHub collaborator permission user is missing")
    observed_login = require_string(
        user.get("login"), "GitHub collaborator permission user.login"
    )
    if observed_login.casefold() != evaluator["github_login"].casefold():
        raise ContractError("GitHub collaborator identity differs from evaluator")
    permission_name = require_string(
        permission.get("permission"),
        "GitHub collaborator permission",
    )
    if permission_name not in {
        "read",
        "pull",
        "triage",
        "write",
        "push",
        "maintain",
        "admin",
    }:
        raise ContractError(
            "evaluator does not yet have requestable GitHub repository access"
        )
    role_name = permission.get("role_name") or permission_name
    if not isinstance(role_name, str):
        raise ContractError("GitHub collaborator role is invalid")
    return {
        "workflow": WORKFLOW,
        "status": "PASS",
        "github_repository": args.github_repository,
        "owner": args.owner,
        "evaluator_login": evaluator["github_login"],
        "permission": permission_name,
        "role_name": role_name,
        "requestable_reviewer": True,
    }


def command_plan_final_output(args: argparse.Namespace) -> dict[str, Any]:
    receipt_path = (
        command_path(args, args.completed_task_receipt)
        if args.completed_task_receipt is not None
        else None
    )
    if receipt_path is None:
        receipt_path = (
            args.repository.resolve()
            / ".tv2v"
            / "completions"
            / f"{args.task_id}_{args.task_name}.json"
        )
        if not receipt_path.is_file():
            receipt_path = None
    completion_receipt = load_json(receipt_path) if receipt_path is not None else None
    return final_output_plan(
        task_id=args.task_id,
        task_name=args.task_name,
        existing_object_count=args.existing_object_count,
        validated_resume=args.validated_resume,
        completed_task_receipt=completion_receipt,
    )


def command_validate_pr_envelope(args: argparse.Namespace) -> dict[str, Any]:
    changed_paths = None
    if args.changed_paths is not None:
        changed_paths = args.changed_paths.read_text(encoding="utf-8").splitlines()
    return validate_pr_envelope(
        owner=args.owner,
        branch=args.branch,
        title=args.title,
        body=args.body,
        changed_paths=changed_paths,
        repository=args.repository,
    )


def live_pull_snapshot(
    github_repository: str,
    pull_request_number: int,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", github_repository):
        raise ContractError("github_repository must be owner/repository")
    pull = github_api_json(
        [f"repos/{github_repository}/pulls/{pull_request_number}"]
    )
    if not isinstance(pull, dict):
        raise ContractError("GitHub pull request response is invalid")
    files = github_paginated_list(
        f"repos/{github_repository}/pulls/{pull_request_number}/files?per_page=100"
    )
    return build_legacy_pr_snapshot(
        pull,
        files,
        github_repository=github_repository,
    )


def command_inventory_legacy_prs(args: argparse.Namespace) -> dict[str, Any]:
    pulls = github_paginated_list(
        f"repos/{args.github_repository}/pulls?state=open&base=dev&per_page=100"
    )
    snapshots: list[dict[str, Any]] = []
    for pull in sorted(pulls, key=lambda value: int(value["number"])):
        snapshot = build_legacy_pr_snapshot(
            pull,
            [],
            github_repository=args.github_repository,
        )
        if snapshot["scope"] != "task":
            files = github_paginated_list(
                f"repos/{args.github_repository}/pulls/{int(pull['number'])}/files?per_page=100"
            )
            snapshot = build_legacy_pr_snapshot(
                pull,
                files,
                github_repository=args.github_repository,
            )
        if snapshot["workflow"] == WORKFLOW:
            continue
        snapshots.append(snapshot)
    result = {
        "schema_version": "tv2v-legacy-pr-inventory/1",
        "workflow": WORKFLOW,
        "github_repository": args.github_repository,
        "collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "legacy_progress_allowed": False,
        "count": len(snapshots),
        "pull_requests": snapshots,
    }
    if args.output:
        write_json(command_path(args, args.output), result)
    return result


def command_plan_cutover(args: argparse.Namespace) -> dict[str, Any]:
    if args.snapshot:
        snapshot = load_json(command_path(args, args.snapshot))
    else:
        snapshot = live_pull_snapshot(
            args.github_repository,
            args.pull_request,
        )
    if args.implementation_status:
        snapshot["implementation_status"] = args.implementation_status
    if args.engineering_status:
        snapshot["engineering_status"] = args.engineering_status
    if args.full_status:
        snapshot["full_status"] = args.full_status
    if args.replacement_pr is not None:
        snapshot["replacement"] = {
            "number": args.replacement_pr,
            "head": args.replacement_head,
            "valid": bool(args.replacement_valid),
        }
    plan = legacy_cutover_plan(snapshot)
    if args.output:
        write_json(command_path(args, args.output), plan)
    return plan


def command_plan_branch_cleanup(args: argparse.Namespace) -> dict[str, Any]:
    return branch_cleanup_plan(
        repository=args.repository,
        branch=args.branch,
        branch_head=args.branch_head,
        dev_head=args.dev_head,
        replacement_head=args.replacement_head,
        open_pr=args.open_pr,
        protected=args.protected,
        allow_legacy_task_branch=args.allow_legacy_task_branch,
    )


def command_seal_run_manifest(args: argparse.Namespace) -> dict[str, Any]:
    manifest = load_json(command_path(args, args.input))
    manifest["generation_run_id"] = generation_run_id(manifest)
    manifest["manifest_digest"] = record_digest(manifest, "manifest_digest")
    validate_generation_run_manifest(manifest)
    output_path = command_path(args, args.output)
    write_json(output_path, manifest)
    return {
        "status": "SEALED",
        "output": str(output_path),
        "generation_run_id": manifest["generation_run_id"],
        "manifest_digest": manifest["manifest_digest"],
    }


def command_validate_run_manifest(args: argparse.Namespace) -> dict[str, Any]:
    manifest = validate_generation_run_manifest(
        load_json(command_path(args, args.manifest))
    )
    return {
        "status": "PASS",
        "run_scope": manifest["run_scope"],
        "generation_run_id": manifest["generation_run_id"],
        "manifest_digest": manifest["manifest_digest"],
        "sample_count": manifest["outputs"]["sample_count"],
    }


def command_render(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    page = render_html(evidence)
    output_path = command_path(args, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page, encoding="utf-8")
    return {
        "status": "RENDERED",
        "output": str(output_path),
        "html_sha256": file_sha256(output_path),
        "evidence_digest": evidence["evidence_digest"],
        "sample_count": len(evidence["samples"]),
        "playback_mode": evidence["presentation"]["playback_mode"],
    }


def command_verify_http(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    html_path = command_path(args, args.html)
    output_path = command_path(args, args.output)
    html_digest = file_sha256(html_path)
    html_bytes = html_path.stat().st_size
    expected_records = resource_records(
        evidence,
        args.hosted_url,
        html_digest,
        html_bytes,
    )
    resources = verify_live_http_records(
        expected_records,
        timeout=args.timeout,
    )
    report = {
        "schema_version": HTTP_VERIFICATION_SCHEMA,
        "workflow": WORKFLOW,
        "evidence_digest": evidence["evidence_digest"],
        "hosted_url": args.hosted_url,
        "resources": resources,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    report["verification_digest"] = record_digest(
        report, "verification_digest"
    )
    validate_http_verification(
        report,
        evidence,
        expected_records=expected_records,
        hosted_url=args.hosted_url,
    )
    write_json(output_path, report)
    return {
        "status": "PASS",
        "output": str(output_path),
        "verification_digest": report["verification_digest"],
        "resource_count": len(resources),
    }


def command_check_http(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    publication = load_json(command_path(args, args.publication))
    http_report = load_json(command_path(args, args.http_report))
    validate_publication_bundle(publication, http_report, evidence)
    expected_records = resource_records(
        evidence,
        publication["hosted_url"],
        publication["html_sha256"],
        publication["html_bytes"],
    )
    observed = verify_live_http_records(
        expected_records,
        timeout=args.timeout,
    )
    return {
        "status": "PASS",
        "hosted_url": publication["hosted_url"],
        "resource_count": len(observed),
        "publication_digest": publication["publication_digest"],
    }


def command_seal_publication(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    html_path = command_path(args, args.html)
    output_path = command_path(args, args.output)
    html_digest = file_sha256(html_path)
    html_bytes = html_path.stat().st_size
    records = resource_records(
        evidence,
        args.hosted_url,
        html_digest,
        html_bytes,
    )
    http_report = load_json(command_path(args, args.http_report))
    validate_http_verification(
        http_report,
        evidence,
        expected_records=records,
        hosted_url=args.hosted_url,
    )
    value = {
        "schema_version": PUBLICATION_SCHEMA,
        "workflow": WORKFLOW,
        "stage": evidence["stage"],
        "pull_request_number": evidence["pull_request"]["number"],
        "producing_commit": evidence["code"]["producing_commit"],
        "evidence_digest": evidence["evidence_digest"],
        "hosted_url": args.hosted_url,
        "html_sha256": html_digest,
        "html_bytes": html_bytes,
        "resource_count": len(records),
        "resources_sha256": hashlib.sha256(canonical_json(records)).hexdigest(),
        "http_verification_digest": http_report["verification_digest"],
        "http_verified": True,
        "verified_at_utc": http_report["completed_at_utc"],
    }
    value["publication_digest"] = record_digest(value, "publication_digest")
    validate_publication_bundle(value, http_report, evidence)
    write_json(output_path, value)
    return {
        "status": "SEALED",
        "output": str(output_path),
        "publication_digest": value["publication_digest"],
        "resource_count": value["resource_count"],
    }


def command_validate_publication(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    publication = load_json(command_path(args, args.publication))
    http_report = load_json(command_path(args, args.http_report))
    validate_publication_bundle(publication, http_report, evidence)
    html_path = command_path(args, args.html) if args.html else None
    if html_path and file_sha256(html_path) != publication["html_sha256"]:
        raise ContractError("local HTML SHA-256 differs from publication receipt")
    if html_path and html_path.stat().st_size != publication["html_bytes"]:
        raise ContractError("local HTML byte count differs from publication receipt")
    return {
        "status": "PASS",
        "publication_digest": publication["publication_digest"],
        "hosted_url": publication["hosted_url"],
    }


def command_validate_review_export(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    review_export = validate_review_export(
        load_json(command_path(args, args.review_export)),
        evidence,
        expected_role=args.role,
    )
    return {
        "status": "PASS",
        "role": review_export["role"],
        "decision": review_export["decision"],
        "sample_count": len(review_export["reviewed_sample_ids"]),
        "check_count": len(review_export["reviewed_sample_ids"])
        * len(HUMAN_CHECK_IDS),
        "checklist_digest": review_export["checklist_digest"],
        "review_export_digest": review_export["review_export_digest"],
    }


def command_seal_review_export(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    review_export = load_json(command_path(args, args.input))
    require_exact_keys(
        review_export,
        (
            "schema_version",
            "workflow",
            "role",
            "evidence_digest",
            "reviewed_sample_ids",
            "checklist",
            "checklist_digest",
            "decision",
            "response",
            "exported_at_utc",
            "review_export_digest",
        ),
        "review export",
    )
    checklist = validate_human_checklist(
        review_export["checklist"],
        evidence,
        field="review export.checklist",
    )
    review_export["checklist_digest"] = human_checklist_digest(checklist)
    review_export["review_export_digest"] = record_digest(
        review_export,
        "review_export_digest",
    )
    validate_review_export(
        review_export,
        evidence,
        expected_role=args.role,
    )
    output_path = command_path(args, args.output)
    write_json(output_path, review_export)
    return {
        "status": "SEALED",
        "output": str(output_path),
        "role": review_export["role"],
        "decision": review_export["decision"],
        "checklist_digest": review_export["checklist_digest"],
        "review_export_digest": review_export["review_export_digest"],
    }


def command_create_attestation(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    publication = load_json(command_path(args, args.publication))
    http_report = load_json(command_path(args, args.http_report))
    validate_publication_bundle(publication, http_report, evidence)
    review_export = validate_review_export(
        load_json(command_path(args, args.review_export)),
        evidence,
        expected_role=args.role,
    )
    value = {
        "schema_version": ATTESTATION_SCHEMA,
        "workflow": WORKFLOW,
        "role": args.role,
        "actor": args.actor,
        "stage": evidence["stage"],
        "result": review_export["decision"],
        "pull_request_number": evidence["pull_request"]["number"],
        "current_head_sha": args.current_head,
        "evidence_digest": evidence["evidence_digest"],
        "publication_digest": publication["publication_digest"],
        "hosted_url": publication["hosted_url"],
        "reviewed_sample_ids": review_export["reviewed_sample_ids"],
        "checklist": review_export["checklist"],
        "checklist_digest": review_export["checklist_digest"],
        "review_exported_at_utc": review_export["exported_at_utc"],
        "review_export_digest": review_export["review_export_digest"],
        "response": review_export["response"],
        "recorded_at_utc": args.recorded_at
        or dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    value["attestation_digest"] = record_digest(value, "attestation_digest")
    validate_attestation(
        value,
        evidence,
        publication,
        expected_role=args.role,
        current_head=args.current_head,
    )
    output_path = command_path(args, args.output)
    write_json(output_path, value)
    if args.markdown_output:
        markdown_path = command_path(args, args.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(attestation_markdown(value), encoding="utf-8")
    return {
        "status": "RECORDED",
        "output": str(output_path),
        "attestation_digest": value["attestation_digest"],
        "role": value["role"],
        "result": value["result"],
        "review_export_digest": value["review_export_digest"],
    }


def command_state(args: argparse.Namespace) -> dict[str, Any]:
    evidence = load_json(command_path(args, args.evidence))
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    repository_binding = verify_repository_binding(
        evidence,
        repository=args.repository,
        current_head=args.current_head,
    )
    publication = load_json(command_path(args, args.publication))
    http_report = load_json(command_path(args, args.http_report))
    validate_publication_bundle(publication, http_report, evidence)
    owner = None
    evaluator = None
    if args.owner_attestation:
        owner = validate_attestation(
            load_json(command_path(args, args.owner_attestation)),
            evidence,
            publication,
            expected_role="owner",
            current_head=args.current_head,
        )
    if args.evaluator_attestation:
        evaluator = validate_attestation(
            load_json(command_path(args, args.evaluator_attestation)),
            evidence,
            publication,
            expected_role="human-evaluator",
            current_head=args.current_head,
        )
    if owner is not None and evaluator is not None:
        if _event_time(
            evaluator["recorded_at_utc"], "evaluator recorded_at_utc"
        ) < _event_time(owner["recorded_at_utc"], "owner recorded_at_utc"):
            raise ContractError("Evaluator attestation predates Owner attestation")
    return derive_state(
        evidence,
        publication,
        repository_binding,
        current_head=args.current_head,
        owner=owner,
        evaluator=evaluator,
    )


def _official_github_state_result(
    surface: dict[str, Any],
    *,
    args: argparse.Namespace,
    evidence: dict[str, Any],
    media_verification: str,
) -> dict[str, Any]:
    selected = surface["selected"]
    state = dict(surface["state"])
    state.update(
        {
            "github_repository": args.github_repository,
            "pull_request_number": evidence["pull_request"]["number"],
            "owner_login": surface["owner_login"],
            "evaluator_login": evidence["human_evaluator_login"],
            "draft": surface["draft"],
            "requested_reviewers": surface["requested_reviewers"],
            "owner_comment_id": selected["owner_comment_id"],
            "evaluator_review_id": selected["evaluator_review_id"],
            "attestation_carry_forward": selected.get(
                "carry_forward_records",
                [],
            ),
            "invalid_github_attestations": selected["invalid_records"],
            "record_paths": surface["record_paths"],
            "media_verification": media_verification,
        }
    )
    return state


def _load_github_bundle(
    args: argparse.Namespace,
) -> tuple[
    Path,
    Path,
    Path,
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
]:
    evidence_path = command_path(args, args.evidence)
    publication_path = command_path(args, args.publication)
    http_report_path = command_path(args, args.http_report)
    evidence = load_json(evidence_path)
    validate_evidence(
        evidence,
        repository=args.repository,
        contract_repository=command_contract_repository(args),
    )
    publication = load_json(publication_path)
    http_report = load_json(http_report_path)
    validate_publication_bundle(publication, http_report, evidence)
    pr_number = evidence["pull_request"]["number"]
    if args.pr != pr_number:
        raise ContractError("--pr differs from evidence pull_request.number")
    expected_records = resource_records(
        evidence,
        publication["hosted_url"],
        publication["html_sha256"],
        publication["html_bytes"],
    )
    return (
        evidence_path,
        publication_path,
        http_report_path,
        evidence,
        publication,
        expected_records,
    )


def command_review_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    (
        evidence_path,
        publication_path,
        http_report_path,
        evidence,
        publication,
        expected_records,
    ) = _load_github_bundle(args)
    record_files = {
        "evidence": (evidence_path, "evidence"),
        "http_report": (http_report_path, "HTTP verification report"),
        "publication": (publication_path, "publication receipt"),
    }
    before = read_github_surface(
        github_repository=args.github_repository,
        pr_number=args.pr,
        evidence=evidence,
        publication=publication,
        repository=args.repository,
        record_files=record_files,
    )
    if before["state"]["state"] != args.expected_state:
        raise ContractError(
            "review checkpoint state differs: "
            f"expected={args.expected_state} observed={before['state']['state']}"
        )
    validate_github_projection(
        before,
        evaluator_login=evidence["human_evaluator_login"],
    )
    after = read_github_surface(
        github_repository=args.github_repository,
        pr_number=args.pr,
        evidence=evidence,
        publication=publication,
        repository=args.repository,
    )
    before_identity = github_surface_identity(before)
    after_identity = github_surface_identity(after)
    if after_identity != before_identity:
        changed = sorted(
            key
            for key in before_identity
            if before_identity[key] != after_identity[key]
        )
        raise ContractError(
            "GitHub surface drifted during review checkpoint: "
            + ", ".join(changed)
        )
    receipt = create_review_checkpoint_receipt(
        surface=after,
        evidence=evidence,
        publication=publication,
        expected_records=expected_records,
        github_repository=args.github_repository,
        contract_repository=command_contract_repository(args),
        purpose=args.purpose,
    )
    owner_path = None
    owner = None
    if args.owner_attestation_output:
        owner = after["selected"]["owner"]
        if owner is None:
            raise ContractError(
                "official Owner attestation is unavailable for requested output"
            )
        owner_path = command_path(args, args.owner_attestation_output)
    receipt_path = command_path(args, args.output)
    write_json(receipt_path, receipt)
    if owner_path is not None:
        write_json(owner_path, owner)
    result = _official_github_state_result(
        {**after, "record_paths": before["record_paths"]},
        args=args,
        evidence=evidence,
        media_verification=REVIEW_CHECKPOINT_VERIFICATION_BASIS,
    )
    result.update(
        {
            "status": "PASS",
            "checkpoint_purpose": args.purpose,
            "checkpoint_receipt": str(receipt_path),
            "checkpoint_digest": receipt["checkpoint_digest"],
            "checkpoint_expires_at_utc": receipt["expires_at_utc"],
            "checkpoint_usage_scope": receipt["usage_scope"],
            "checkpoint_externalization_allowed": receipt[
                "externalization_allowed"
            ],
            "checkpoint_verification_basis": receipt["verification_basis"],
            "checkpoint_hosted_resources_streamed": receipt[
                "hosted_resources_streamed"
            ],
            "owner_attestation_output": (
                str(owner_path) if owner_path is not None else None
            ),
        }
    )
    return result


def command_github_state(args: argparse.Namespace) -> dict[str, Any]:
    (
        evidence_path,
        publication_path,
        http_report_path,
        evidence,
        publication,
        expected_records,
    ) = _load_github_bundle(args)
    record_files = {
        "evidence": (evidence_path, "evidence"),
        "http_report": (http_report_path, "HTTP verification report"),
        "publication": (publication_path, "publication receipt"),
    }
    if args.checkpoint_receipt:
        receipt = validate_review_checkpoint_receipt(
            load_json(command_path(args, args.checkpoint_receipt)),
            evidence=evidence,
            publication=publication,
            expected_records=expected_records,
            github_repository=args.github_repository,
            contract_repository=command_contract_repository(args),
            expected_purpose="decision-publication",
        )
        surface = read_github_surface(
            github_repository=args.github_repository,
            pr_number=args.pr,
            evidence=evidence,
            publication=publication,
            repository=args.repository,
            record_files=record_files,
        )
        final_surface = read_github_surface(
            github_repository=args.github_repository,
            pr_number=args.pr,
            evidence=evidence,
            publication=publication,
            repository=args.repository,
        )
        if github_surface_identity(final_surface) != github_surface_identity(surface):
            raise ContractError(
                "GitHub surface drifted during checkpoint-backed state read"
            )
        validate_review_checkpoint_receipt(
            receipt,
            evidence=evidence,
            publication=publication,
            expected_records=expected_records,
            github_repository=args.github_repository,
            contract_repository=command_contract_repository(args),
            expected_purpose="decision-publication",
        )
        final_surface["record_paths"] = surface["record_paths"]
        validate_checkpoint_surface_transition(receipt, final_surface)
        return _official_github_state_result(
            final_surface,
            args=args,
            evidence=evidence,
            media_verification=REVIEW_CHECKPOINT_VERIFICATION_BASIS,
        )

    before = read_github_surface(
        github_repository=args.github_repository,
        pr_number=args.pr,
        evidence=evidence,
        publication=publication,
        repository=args.repository,
        record_files=record_files,
    )
    after = read_github_surface(
        github_repository=args.github_repository,
        pr_number=args.pr,
        evidence=evidence,
        publication=publication,
        repository=args.repository,
    )
    if github_surface_identity(after) != github_surface_identity(before):
        raise ContractError("GitHub surface drifted during fresh state read")
    return _official_github_state_result(
        {**after, "record_paths": before["record_paths"]},
        args=args,
        evidence=evidence,
        media_verification=REVIEW_CHECKPOINT_VERIFICATION_BASIS,
    )


def command_task_completion(args: argparse.Namespace) -> dict[str, Any]:
    completion = validate_task_completion(
        load_json(args.gate_b_state),
        load_json(args.gate_c_state),
    )
    if args.output is not None:
        output_path = command_path(args, args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(output_path, completion)
    return completion


def add_repository(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument(
        "--contract-repository",
        type=Path,
        help="trusted Workflow/Metadata checkout; defaults to --repository",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    seal = subparsers.add_parser("seal-evidence")
    seal.add_argument("--input", type=Path, required=True)
    seal.add_argument("--output", type=Path, required=True)
    seal.add_argument("--allow-failures", action="store_true")
    add_repository(seal)
    seal.set_defaults(handler=command_seal_evidence)

    validate = subparsers.add_parser("validate-evidence")
    validate.add_argument("--evidence", type=Path, required=True)
    validate.add_argument("--current-head")
    validate.add_argument("--allow-failures", action="store_true")
    add_repository(validate)
    validate.set_defaults(handler=command_validate_evidence)

    tree = subparsers.add_parser("tree-digest")
    tree.add_argument("--commit", required=True)
    tree.add_argument("--path", action="append", required=True)
    add_repository(tree)
    tree.set_defaults(handler=command_tree_digest)

    plan_pr = subparsers.add_parser("plan-pr")
    plan_pr.add_argument("--owner", required=True)
    plan_pr.add_argument(
        "--work-type",
        choices=["pipeline", "generator"],
        required=True,
    )
    plan_pr.add_argument("--task-id", required=True)
    plan_pr.add_argument("--task-name", required=True)
    plan_pr.add_argument(
        "--stage",
        choices=["gate-b", "gate-c", "maintenance"],
        required=True,
    )
    plan_pr.add_argument(
        "--state",
        choices=[
            "BUILDING",
            "MACHINE_BLOCKED",
            "OWNER_MEDIA_REQUIRED",
            "OWNER_MEDIA_FAILED",
            "EVALUATOR_MEDIA_REQUIRED",
            "EVALUATOR_MEDIA_FAILED",
            "DECISION_DRAFT_READY",
            "READY_TO_MERGE",
            "READY_TO_PROMOTE",
        ],
    )
    plan_pr.add_argument("--evaluator-login")
    plan_pr.add_argument(
        "--contract-repository",
        type=Path,
        default=Path.cwd(),
        help="trusted origin/dev checkout containing the evaluator roster",
    )
    plan_pr.set_defaults(handler=command_plan_pr)

    list_evaluators = subparsers.add_parser("list-evaluators")
    list_evaluators.add_argument("--owner", required=True)
    list_evaluators.add_argument(
        "--contract-repository",
        type=Path,
        default=Path.cwd(),
        help="trusted origin/dev checkout containing the evaluator roster",
    )
    list_evaluators.set_defaults(handler=command_list_evaluators)

    check_evaluator_access = subparsers.add_parser("check-evaluator-access")
    check_evaluator_access.add_argument("--owner", required=True)
    check_evaluator_access.add_argument("--evaluator-login", required=True)
    check_evaluator_access.add_argument(
        "--github-repository",
        default="example-org/tv2v-reasoning",
    )
    check_evaluator_access.add_argument(
        "--contract-repository",
        type=Path,
        default=Path.cwd(),
        help="trusted origin/dev checkout containing the evaluator roster",
    )
    check_evaluator_access.set_defaults(handler=command_check_evaluator_access)

    plan_final = subparsers.add_parser("plan-final-output")
    plan_final.add_argument("--task-id", required=True)
    plan_final.add_argument("--task-name", required=True)
    plan_final.add_argument(
        "--existing-object-count",
        type=int,
        required=True,
        help="read-only count observed under the exact canonical Final prefix",
    )
    plan_final.add_argument(
        "--validated-resume",
        action="store_true",
        help="set only after exact manifest/inventory identity proves a safe resume",
    )
    plan_final.add_argument(
        "--completed-task-receipt",
        type=Path,
        help=(
            "sealed TASK_HUMAN_COMPLETE receipt; a matching receipt locks Final "
            "writes and makes this planner fail closed (auto-discovered from "
            ".tv2v/completions/<ID>_<task_name>.json when omitted)"
        ),
    )
    plan_final.add_argument(
        "--repository",
        type=Path,
        default=Path.cwd(),
        help="repository used to auto-discover a stored task-completion receipt",
    )
    plan_final.set_defaults(handler=command_plan_final_output)

    validate_pr = subparsers.add_parser("validate-pr-envelope")
    validate_pr.add_argument("--owner", required=True)
    validate_pr.add_argument("--branch", required=True)
    validate_pr.add_argument("--title", required=True)
    validate_pr.add_argument("--body", required=True)
    validate_pr.add_argument("--changed-paths", type=Path)
    validate_pr.add_argument(
        "--pull-request-number",
        type=int,
        help=(
            "legacy optional CI envelope input; "
            "not used by the active 3.6.0 envelope contract"
        ),
    )
    validate_pr.add_argument("--repository", type=Path)
    validate_pr.set_defaults(handler=command_validate_pr_envelope)

    inventory = subparsers.add_parser("inventory-legacy-prs")
    inventory.add_argument(
        "--github-repository",
        default="example-org/tv2v-reasoning",
    )
    inventory.add_argument("--output", type=Path)
    add_repository(inventory)
    inventory.set_defaults(handler=command_inventory_legacy_prs)

    cutover = subparsers.add_parser("plan-cutover")
    source = cutover.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--pull-request", type=int)
    cutover.add_argument(
        "--github-repository",
        default="example-org/tv2v-reasoning",
    )
    cutover.add_argument(
        "--implementation-status",
        choices=["present", "present-in-diff", "partial", "missing", "unknown"],
    )
    cutover.add_argument(
        "--engineering-status",
        choices=["healthy", "incomplete", "failed", "unknown"],
    )
    cutover.add_argument(
        "--full-status",
        choices=["not-started", "running", "complete", "unknown"],
    )
    cutover.add_argument("--replacement-pr", type=int)
    cutover.add_argument("--replacement-head")
    cutover.add_argument("--replacement-valid", action="store_true")
    cutover.add_argument("--output", type=Path)
    add_repository(cutover)
    cutover.set_defaults(handler=command_plan_cutover)

    cleanup = subparsers.add_parser("plan-branch-cleanup")
    cleanup.add_argument("--branch", required=True)
    cleanup.add_argument("--branch-head", required=True)
    cleanup.add_argument("--dev-head", required=True)
    cleanup.add_argument("--replacement-head")
    cleanup.add_argument("--open-pr", action="store_true")
    cleanup.add_argument("--protected", action="store_true")
    cleanup.add_argument(
        "--allow-legacy-task-branch",
        action="store_true",
        help="use only after verifying this exact old branch belongs to the superseded task PR",
    )
    add_repository(cleanup)
    cleanup.set_defaults(handler=command_plan_branch_cleanup)

    seal_run = subparsers.add_parser("seal-run-manifest")
    seal_run.add_argument("--input", type=Path, required=True)
    seal_run.add_argument("--output", type=Path, required=True)
    add_repository(seal_run)
    seal_run.set_defaults(handler=command_seal_run_manifest)

    validate_run = subparsers.add_parser("validate-run-manifest")
    validate_run.add_argument("--manifest", type=Path, required=True)
    add_repository(validate_run)
    validate_run.set_defaults(handler=command_validate_run_manifest)

    render = subparsers.add_parser("render")
    render.add_argument("--evidence", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    add_repository(render)
    render.set_defaults(handler=command_render)

    publication = subparsers.add_parser("seal-publication")
    publication.add_argument("--evidence", type=Path, required=True)
    publication.add_argument("--html", type=Path, required=True)
    publication.add_argument("--hosted-url", required=True)
    publication.add_argument("--http-report", type=Path, required=True)
    publication.add_argument("--output", type=Path, required=True)
    add_repository(publication)
    publication.set_defaults(handler=command_seal_publication)

    http_verification = subparsers.add_parser("verify-http")
    http_verification.add_argument("--evidence", type=Path, required=True)
    http_verification.add_argument("--html", type=Path, required=True)
    http_verification.add_argument("--hosted-url", required=True)
    http_verification.add_argument("--timeout", type=float, default=30.0)
    http_verification.add_argument("--output", type=Path, required=True)
    add_repository(http_verification)
    http_verification.set_defaults(handler=command_verify_http)

    check_http = subparsers.add_parser("check-http")
    check_http.add_argument("--evidence", type=Path, required=True)
    check_http.add_argument("--publication", type=Path, required=True)
    check_http.add_argument("--http-report", type=Path, required=True)
    check_http.add_argument("--timeout", type=float, default=30.0)
    add_repository(check_http)
    check_http.set_defaults(handler=command_check_http)

    validate_publication_parser = subparsers.add_parser("validate-publication")
    validate_publication_parser.add_argument("--evidence", type=Path, required=True)
    validate_publication_parser.add_argument("--publication", type=Path, required=True)
    validate_publication_parser.add_argument(
        "--http-report", type=Path, required=True
    )
    validate_publication_parser.add_argument("--html", type=Path)
    add_repository(validate_publication_parser)
    validate_publication_parser.set_defaults(handler=command_validate_publication)

    review_export = subparsers.add_parser("validate-review-export")
    review_export.add_argument("--evidence", type=Path, required=True)
    review_export.add_argument("--review-export", type=Path, required=True)
    review_export.add_argument(
        "--role",
        choices=["owner", "human-evaluator"],
        required=True,
    )
    add_repository(review_export)
    review_export.set_defaults(handler=command_validate_review_export)

    seal_review_export = subparsers.add_parser("seal-review-export")
    seal_review_export.add_argument("--evidence", type=Path, required=True)
    seal_review_export.add_argument("--input", type=Path, required=True)
    seal_review_export.add_argument("--output", type=Path, required=True)
    seal_review_export.add_argument(
        "--role",
        choices=["owner", "human-evaluator"],
        required=True,
    )
    add_repository(seal_review_export)
    seal_review_export.set_defaults(handler=command_seal_review_export)

    attestation = subparsers.add_parser("create-attestation")
    attestation.add_argument("--evidence", type=Path, required=True)
    attestation.add_argument("--publication", type=Path, required=True)
    attestation.add_argument("--http-report", type=Path, required=True)
    attestation.add_argument("--role", choices=["owner", "human-evaluator"], required=True)
    attestation.add_argument("--actor", required=True)
    attestation.add_argument("--current-head", required=True)
    attestation.add_argument("--review-export", type=Path, required=True)
    attestation.add_argument("--recorded-at")
    attestation.add_argument("--output", type=Path, required=True)
    attestation.add_argument("--markdown-output", type=Path)
    add_repository(attestation)
    attestation.set_defaults(handler=command_create_attestation)

    state = subparsers.add_parser("state")
    state.add_argument("--evidence", type=Path, required=True)
    state.add_argument("--publication", type=Path, required=True)
    state.add_argument("--http-report", type=Path, required=True)
    state.add_argument("--owner-attestation", type=Path)
    state.add_argument("--evaluator-attestation", type=Path)
    state.add_argument("--current-head", required=True)
    add_repository(state)
    state.set_defaults(handler=command_state)

    review_checkpoint = subparsers.add_parser("review-checkpoint")
    review_checkpoint.add_argument("--evidence", type=Path, required=True)
    review_checkpoint.add_argument("--publication", type=Path, required=True)
    review_checkpoint.add_argument("--http-report", type=Path, required=True)
    review_checkpoint.add_argument("--github-repository", required=True)
    review_checkpoint.add_argument("--pr", type=int, required=True)
    review_checkpoint.add_argument(
        "--expected-state",
        choices=["OWNER_MEDIA_REQUIRED", "EVALUATOR_MEDIA_REQUIRED"],
        required=True,
    )
    review_checkpoint.add_argument(
        "--purpose",
        choices=["presentation", "decision-publication"],
        required=True,
    )
    review_checkpoint.add_argument("--timeout", type=float, default=30.0)
    review_checkpoint.add_argument("--output", type=Path, required=True)
    review_checkpoint.add_argument("--owner-attestation-output", type=Path)
    add_repository(review_checkpoint)
    review_checkpoint.set_defaults(handler=command_review_checkpoint)

    github_state = subparsers.add_parser("github-state")
    github_state.add_argument("--evidence", type=Path, required=True)
    github_state.add_argument("--publication", type=Path, required=True)
    github_state.add_argument("--http-report", type=Path, required=True)
    github_state.add_argument("--github-repository", required=True)
    github_state.add_argument("--pr", type=int, required=True)
    github_state.add_argument("--timeout", type=float, default=30.0)
    github_state.add_argument("--checkpoint-receipt", type=Path)
    add_repository(github_state)
    github_state.set_defaults(handler=command_github_state)

    task_completion = subparsers.add_parser("task-completion")
    task_completion.add_argument("--gate-b-state", type=Path, required=True)
    task_completion.add_argument("--gate-c-state", type=Path, required=True)
    task_completion.add_argument(
        "--output",
        type=Path,
        help=(
            "write the sealed completion receipt; store it at "
            ".tv2v/completions/<Task_ID>_<task_name>.json so later Final "
            "planners can be given the exact lock"
        ),
    )
    add_repository(task_completion)
    task_completion.set_defaults(handler=command_task_completion)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (ContractError, OSError) as error:
        print(
            json.dumps(
                {"status": "FAIL", "error": str(error)},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
