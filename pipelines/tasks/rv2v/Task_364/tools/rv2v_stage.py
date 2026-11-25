#!/usr/bin/env python3
"""Validate RV2V Stage evidence and render a Reference-aware review page."""

from __future__ import annotations

import argparse
import hashlib
import html
import http.client
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.metadata_contract.core.base import validate_metadata  # noqa: E402


WORKFLOW = "engineering-workflow/3.5.0"
WORKFLOW_RELEASE = "engineering-workflow/3.6.1"
WORKFLOW_RELEASE_LABEL = "3.6.1"
LEGACY_EVIDENCE_SCHEMA = "rv2v-stage-evidence/1"
EVIDENCE_SCHEMA = "rv2v-stage-evidence/2"
SCHEMA = LEGACY_EVIDENCE_SCHEMA
GENERATION_RUN_SCHEMA = "rv2v-generation-run-manifest/2"
REVIEW_EXPORT_SCHEMA = "rv2v-review-export/1"
HTTP_VERIFICATION_SCHEMA = "rv2v-http-verification/1"
PUBLICATION_SCHEMA = "rv2v-publication-receipt/1"
ATTESTATION_SCHEMA = "rv2v-human-attestation/1"
CARRY_FORWARD_SCHEMA = "rv2v-human-attestation-carry-forward/1"
DIGEST_LENGTH = 64
REPOSITORY = "example-org/rv2v-reasoning"
CORE_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
REVIEW_CHECKS = (
    "complete_media_review",
    "prompt_task_semantics",
    "metadata_automated_agreement",
)
ATTESTATION_PATTERN = re.compile(
    r"<!-- rv2v-human-attestation:start -->\s*```json\s*(\{.*?\})\s*```\s*"
    r"<!-- rv2v-human-attestation:end -->",
    re.DOTALL,
)
MODEL_PREDICTION_CHECK_ID = "target-blind-model-prediction"
MODEL_PREDICTION_SCHEMA = "rv2v-model-prediction/1"
PLAYBACK_EXCEPTION_KIND = "video-stalled"


class ContractError(ValueError):
    """Raised when sealed Stage evidence violates the RV2V contract."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def record_digest(value: dict[str, Any], digest_field: str) -> str:
    """Digest a record after removing only its self-referential digest field."""
    return digest_json({key: item for key, item in value.items() if key != digest_field})


def evidence_identity(evidence: dict[str, Any]) -> str:
    """Return the frozen v1 digest or the self-excluding v2 evidence digest."""
    if evidence.get("schema_version") == LEGACY_EVIDENCE_SCHEMA:
        return digest_json(evidence)
    if evidence.get("schema_version") == EVIDENCE_SCHEMA:
        return record_digest(evidence, "evidence_digest")
    raise ContractError("evidence.schema_version is unsupported")


def generation_run_id(manifest: dict[str, Any]) -> str:
    """Bind one formal run to its complete canonical execution identity."""
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ContractError("generation_run.identity must be an object")
    return digest_json(identity)


def require_keys(value: Any, keys: tuple[str, ...], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ContractError(f"{field} must contain exactly {', '.join(keys)}")
    return value


def require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field} must be a non-empty string")
    return value


def require_integer(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{field} must be an integer >= {minimum}")
    return value


def require_number(value: Any, field: str, minimum: float = 0.0) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not float("-inf") < float(value) < float("inf")
        or value < minimum
    ):
        raise ContractError(f"{field} must be a finite number >= {minimum}")
    return float(value)


def require_digest(value: Any, field: str) -> str:
    digest = require_string(value, field)
    if len(digest) != DIGEST_LENGTH or any(char not in "0123456789abcdef" for char in digest):
        raise ContractError(f"{field} must be lowercase SHA-256")
    return digest


def require_commit(value: Any, field: str) -> str:
    commit = require_string(value, field)
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ContractError(f"{field} must be a full lowercase commit")
    return commit


def require_timestamp(value: Any, field: str) -> str:
    timestamp_text = require_string(value, field)
    try:
        timestamp = datetime.fromisoformat(timestamp_text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"{field} must be ISO 8601") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
        raise ContractError(f"{field} must use UTC")
    return timestamp_text


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_web_url(value: Any, field: str) -> str:
    url = require_string(value, field)
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ContractError(f"{field} must be an HTTP(S) URL")
    return url


def require_url(value: Any, field: str) -> str:
    url = require_string(value, field)
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ContractError(f"{field} must be an https URL")
    return url


def validate_file(value: Any, field: str) -> dict[str, Any]:
    record = require_keys(value, ("bytes", "sha256"), field)
    require_integer(record["bytes"], f"{field}.bytes", 1)
    require_digest(record["sha256"], f"{field}.sha256")
    return record


def validate_media(value: Any, field: str) -> dict[str, Any]:
    record = require_keys(
        value,
        ("url", "bytes", "sha256", "width", "height", "fps", "num_frames"),
        field,
    )
    require_url(record["url"], f"{field}.url")
    require_integer(record["bytes"], f"{field}.bytes", 1)
    require_digest(record["sha256"], f"{field}.sha256")
    for key in ("width", "height", "num_frames"):
        require_integer(record[key], f"{field}.{key}", 1)
    if isinstance(record["fps"], bool) or not isinstance(record["fps"], (int, float)):
        raise ContractError(f"{field}.fps must be numeric")
    if record["fps"] <= 0:
        raise ContractError(f"{field}.fps must be positive")
    return record


def validate_reference(value: Any, field: str) -> dict[str, Any]:
    record = require_keys(
        value,
        (
            "path",
            "mime_type",
            "url",
            "bytes",
            "sha256",
            "properties",
            "presentation_kind",
        ),
        field,
    )
    path = require_string(record["path"], f"{field}.path")
    if not path.startswith("reference/") or "/../" in f"/{path}/" or "\\" in path:
        raise ContractError(f"{field}.path must be safe and under reference/")
    mime_type = require_string(record["mime_type"], f"{field}.mime_type")
    require_url(record["url"], f"{field}.url")
    require_integer(record["bytes"], f"{field}.bytes", 1)
    require_digest(record["sha256"], f"{field}.sha256")
    if not isinstance(record["properties"], dict):
        raise ContractError(f"{field}.properties must be an object")
    kind = record["presentation_kind"]
    expected_kind = (
        "image"
        if mime_type.startswith("image/")
        else "video"
        if mime_type.startswith("video/")
        else "download"
    )
    if kind != expected_kind:
        raise ContractError(
            f"{field}.presentation_kind must equal {expected_kind} for {mime_type}"
        )
    return record


def _validate_evidence_v1(value: Any) -> dict[str, Any]:
    evidence = require_keys(
        value,
        (
            "schema_version",
            "workflow",
            "stage",
            "pull_request",
            "task",
            "code",
            "data",
            "presentation",
            "samples",
        ),
        "evidence",
    )
    if evidence["schema_version"] != LEGACY_EVIDENCE_SCHEMA:
        raise ContractError(
            f"schema_version must equal {LEGACY_EVIDENCE_SCHEMA} for legacy evidence"
        )
    if evidence["workflow"] != WORKFLOW:
        raise ContractError(f"workflow must equal {WORKFLOW}")
    stage = evidence["stage"]
    if stage not in {"gate-b", "gate-c"}:
        raise ContractError("stage must be gate-b or gate-c")

    pull_request = require_keys(
        evidence["pull_request"],
        (
            "repository",
            "number",
            "base",
            "head",
            "head_commit",
            "human_evaluator_login",
        ),
        "pull_request",
    )
    if pull_request["repository"] != REPOSITORY:
        raise ContractError(f"pull_request.repository must equal {REPOSITORY}")
    require_integer(pull_request["number"], "pull_request.number", 1)
    for key in ("base", "head", "human_evaluator_login"):
        require_string(pull_request[key], f"pull_request.{key}")
    require_commit(pull_request["head_commit"], "pull_request.head_commit")

    task = require_keys(evidence["task"], ("id", "name", "work_type"), "task")
    for key in ("id", "name"):
        require_string(task[key], f"task.{key}")
    if task["work_type"] not in {"pipeline", "generator"}:
        raise ContractError("task.work_type must be pipeline or generator")

    code = require_keys(
        evidence["code"],
        ("producing_commit", "task_root", "relevant_tree_sha256"),
        "code",
    )
    commit = require_commit(code["producing_commit"], "code.producing_commit")
    require_string(code["task_root"], "code.task_root")
    require_digest(code["relevant_tree_sha256"], "code.relevant_tree_sha256")

    data = require_keys(
        evidence["data"],
        (
            "scope",
            "sample_count",
            "core_object_count",
            "reference_object_count",
            "payload_object_count",
            "payload_bytes",
            "reviewed_sample_count",
            "reviewed_reference_object_count",
            "reviewed_payload_bytes",
        ),
        "data",
    )
    expected_scope = "validation" if stage == "gate-b" else "final"
    if data["scope"] != expected_scope:
        raise ContractError(f"data.scope must equal {expected_scope}")
    sample_count = require_integer(data["sample_count"], "data.sample_count", 1)
    core_count = require_integer(data["core_object_count"], "data.core_object_count", 4)
    reference_count = require_integer(
        data["reference_object_count"], "data.reference_object_count", 1
    )
    payload_count = require_integer(
        data["payload_object_count"], "data.payload_object_count", 5
    )
    require_integer(data["payload_bytes"], "data.payload_bytes", 1)
    if core_count != sample_count * 4:
        raise ContractError("data.core_object_count must equal sample_count * 4")
    if payload_count != core_count + reference_count:
        raise ContractError(
            "data.payload_object_count must equal core_object_count + reference_object_count"
        )

    presentation = require_keys(
        evidence["presentation"],
        ("title", "task_summary", "privacy_mode", "playback_mode", "review_question"),
        "presentation",
    )
    for key in ("title", "task_summary", "review_question"):
        require_string(presentation[key], f"presentation.{key}")
    if presentation["privacy_mode"] not in {"public", "restricted", "redacted-proxy"}:
        raise ContractError("presentation.privacy_mode is invalid")
    if presentation["playback_mode"] not in {"continuation", "synchronized"}:
        raise ContractError("presentation.playback_mode is invalid")

    samples = evidence["samples"]
    if not isinstance(samples, list) or not samples:
        raise ContractError("samples must be a non-empty array")
    sample_ids: list[str] = []
    reviewed_reference_count = 0
    reviewed_payload_bytes = 0
    for index, sample_value in enumerate(samples):
        field = f"samples[{index}]"
        sample = require_keys(
            sample_value,
            (
                "sample_id",
                "strata",
                "selection_reason",
                "viewing_cues",
                "prompt",
                "metadata",
                "metadata_text",
                "files",
                "media",
                "references",
                "automated_checks",
            ),
            field,
        )
        sample_id = require_string(sample["sample_id"], f"{field}.sample_id")
        sample_ids.append(sample_id)
        for list_key in ("strata", "viewing_cues"):
            items = sample[list_key]
            if not isinstance(items, list) or not items:
                raise ContractError(f"{field}.{list_key} must be non-empty")
            for item_index, item in enumerate(items):
                require_string(item, f"{field}.{list_key}[{item_index}]")
        require_string(sample["selection_reason"], f"{field}.selection_reason")
        prompt = require_string(sample["prompt"], f"{field}.prompt")

        files = require_keys(sample["files"], CORE_FILES, f"{field}.files")
        for filename in CORE_FILES:
            validate_file(files[filename], f"{field}.files.{filename}")
        prompt_bytes = prompt.encode("utf-8")
        if files["prompt.txt"]["bytes"] != len(prompt_bytes) or files["prompt.txt"][
            "sha256"
        ] != hashlib.sha256(prompt_bytes).hexdigest():
            raise ContractError(f"{field}.prompt differs from prompt.txt identity")

        metadata = sample["metadata"]
        metadata_text = require_string(sample["metadata_text"], f"{field}.metadata_text")
        metadata_bytes = metadata_text.encode("utf-8")
        if files["metadata.json"]["bytes"] != len(metadata_bytes) or files[
            "metadata.json"
        ]["sha256"] != hashlib.sha256(metadata_bytes).hexdigest():
            raise ContractError(f"{field}.metadata_text differs from metadata.json identity")
        try:
            parsed_metadata = json.loads(metadata_text)
        except json.JSONDecodeError as error:
            raise ContractError(f"{field}.metadata_text is invalid JSON") from error
        if parsed_metadata != metadata:
            raise ContractError(f"{field}.metadata_text differs from metadata")
        try:
            validate_metadata(
                metadata,
                sample_id=sample_id,
                expected_commit=commit,
                enforce_canonical_sample_id=False,
            )
        except ValueError as error:
            raise ContractError(f"{field}.metadata: {error}") from error
        if metadata["task"]["id"] != task["id"] or metadata["task"]["name"] != task["name"]:
            raise ContractError(f"{field}.metadata task differs from evidence task")

        media = require_keys(sample["media"], ("input", "target"), f"{field}.media")
        for role in ("input", "target"):
            media_record = validate_media(media[role], f"{field}.media.{role}")
            file_record = files[f"{role}_video.mp4"]
            if (
                media_record["bytes"] != file_record["bytes"]
                or media_record["sha256"] != file_record["sha256"]
            ):
                raise ContractError(f"{field}.{role} media/file identity differs")
            declared = metadata["media"][role]
            for key in ("width", "height", "fps", "num_frames"):
                if media_record[key] != declared[key]:
                    raise ContractError(f"{field}.media.{role}.{key} differs from metadata")

        references = sample["references"]
        if not isinstance(references, list) or not references:
            raise ContractError(f"{field}.references must be non-empty")
        valid_references = [
            validate_reference(reference, f"{field}.references[{ref_index}]")
            for ref_index, reference in enumerate(references)
        ]
        paths = [reference["path"] for reference in valid_references]
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise ContractError(f"{field}.references must have unique path-sorted order")
        declared_references = metadata["reference"]["assets"]
        comparable = [
            {
                key: reference[key]
                for key in ("path", "mime_type", "bytes", "sha256", "properties")
            }
            for reference in valid_references
        ]
        if comparable != declared_references:
            raise ContractError(f"{field}.references differ from metadata Reference inventory")

        checks = sample["automated_checks"]
        if not isinstance(checks, list) or not checks:
            raise ContractError(f"{field}.automated_checks must be non-empty")
        for check_index, check in enumerate(checks):
            check_field = f"{field}.automated_checks[{check_index}]"
            record = require_keys(check, ("id", "status", "summary"), check_field)
            require_string(record["id"], f"{check_field}.id")
            require_string(record["summary"], f"{check_field}.summary")
            if record["status"] != "PASS":
                raise ContractError(f"{check_field}.status must equal PASS")

        reviewed_reference_count += len(valid_references)
        reviewed_payload_bytes += sum(record["bytes"] for record in files.values())
        reviewed_payload_bytes += sum(record["bytes"] for record in valid_references)

    if len(sample_ids) != len(set(sample_ids)):
        raise ContractError("samples contain duplicate sample IDs")
    if data["reviewed_sample_count"] != len(samples):
        raise ContractError("data.reviewed_sample_count differs from samples")
    if data["reviewed_reference_object_count"] != reviewed_reference_count:
        raise ContractError("data.reviewed_reference_object_count differs from samples")
    if data["reviewed_payload_bytes"] != reviewed_payload_bytes:
        raise ContractError("data.reviewed_payload_bytes differs from samples")
    if stage == "gate-b" and (
        data["reviewed_sample_count"] != sample_count
        or data["reviewed_reference_object_count"] != reference_count
        or data["reviewed_payload_bytes"] != data["payload_bytes"]
    ):
        raise ContractError("Gate B must review the complete Validation payload")
    return evidence


def require_boolean(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{field} must be boolean")
    return value


def validate_check_v2(value: Any, field: str) -> dict[str, Any]:
    record = require_keys(value, ("id", "status", "summary", "evidence"), field)
    identifier = require_string(record["id"], f"{field}.id")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", identifier):
        raise ContractError(f"{field}.id is not canonical")
    if record["status"] not in {"PASS", "FAIL"}:
        raise ContractError(f"{field}.status must be PASS or FAIL")
    require_string(record["summary"], f"{field}.summary")
    if not isinstance(record["evidence"], (dict, list)) or not record["evidence"]:
        raise ContractError(f"{field}.evidence must be non-empty structured evidence")
    return record


def model_prediction_for_sample(
    sample: dict[str, Any], field: str = "sample"
) -> dict[str, Any] | None:
    """Return and validate an optional, evaluator-only model Prediction artifact.

    Prediction is carried as structured automated-check evidence so it remains
    outside the canonical five-part RV2V unit.  The exact record proves which
    Input, Reference inventory, and Prompt were available during inference and
    explicitly keeps Target outside that boundary.
    """
    matches = [
        check for check in sample.get("automated_checks", [])
        if check.get("id") == MODEL_PREDICTION_CHECK_ID
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise ContractError(f"{field} contains duplicate {MODEL_PREDICTION_CHECK_ID} checks")
    check = matches[0]
    if check.get("status") != "PASS":
        raise ContractError(f"{field} model Prediction check must PASS")
    evidence = require_keys(
        check.get("evidence"),
        (
            "schema_version",
            "artifact_path",
            "prediction",
            "model",
            "inference",
            "target_blindness",
            "evaluation",
        ),
        f"{field}.model_prediction",
    )
    if evidence["schema_version"] != MODEL_PREDICTION_SCHEMA:
        raise ContractError(
            f"{field}.model_prediction.schema_version must equal {MODEL_PREDICTION_SCHEMA}"
        )
    if evidence["artifact_path"] != "prediction/prediction_video.mp4":
        raise ContractError(
            f"{field}.model_prediction.artifact_path must equal "
            "prediction/prediction_video.mp4"
        )
    prediction = validate_media(
        evidence["prediction"], f"{field}.model_prediction.prediction"
    )
    model = require_keys(
        evidence["model"],
        (
            "name",
            "implementation",
            "source_repository",
            "source_revision",
            "checkpoint_repository",
            "checkpoint_revision",
            "checkpoint_manifest_sha256",
            "license",
        ),
        f"{field}.model_prediction.model",
    )
    for key in ("name", "implementation", "checkpoint_repository", "license"):
        require_string(model[key], f"{field}.model_prediction.model.{key}")
    require_url(model["source_repository"], f"{field}.model_prediction.model.source_repository")
    require_commit(model["source_revision"], f"{field}.model_prediction.model.source_revision")
    require_commit(model["checkpoint_revision"], f"{field}.model_prediction.model.checkpoint_revision")
    require_digest(
        model["checkpoint_manifest_sha256"],
        f"{field}.model_prediction.model.checkpoint_manifest_sha256",
    )
    inference = require_keys(
        evidence["inference"],
        (
            "run_id",
            "completed_at_utc",
            "device",
            "seed",
            "adapter",
            "model_width",
            "model_height",
            "model_num_frames",
            "model_fps",
            "sampling_steps",
            "output_transform",
        ),
        f"{field}.model_prediction.inference",
    )
    require_digest(inference["run_id"], f"{field}.model_prediction.inference.run_id")
    require_timestamp(
        inference["completed_at_utc"],
        f"{field}.model_prediction.inference.completed_at_utc",
    )
    for key in ("device", "adapter", "output_transform"):
        require_string(inference[key], f"{field}.model_prediction.inference.{key}")
    for key in ("seed", "model_width", "model_height", "model_num_frames"):
        require_integer(inference[key], f"{field}.model_prediction.inference.{key}", 0)
    require_integer(
        inference["sampling_steps"],
        f"{field}.model_prediction.inference.sampling_steps",
        1,
    )
    if inference["model_width"] < 1 or inference["model_height"] < 1 or inference["model_num_frames"] < 1:
        raise ContractError(f"{field}.model_prediction inference media dimensions are invalid")
    if isinstance(inference["model_fps"], bool) or not isinstance(
        inference["model_fps"], (int, float)
    ) or inference["model_fps"] <= 0:
        raise ContractError(f"{field}.model_prediction.inference.model_fps must be positive")

    blindness = require_keys(
        evidence["target_blindness"],
        (
            "policy",
            "input_video_sha256",
            "reference_inventory",
            "prompt_sha256",
            "inference_input_manifest_sha256",
            "target_mounted_during_inference",
        ),
        f"{field}.model_prediction.target_blindness",
    )
    if blindness["policy"] != "target-forbidden-and-not-mounted":
        raise ContractError(f"{field}.model_prediction target-blind policy is invalid")
    if blindness["input_video_sha256"] != sample["media"]["input"]["sha256"]:
        raise ContractError(f"{field}.model_prediction Input identity differs")
    expected_references = [
        {"path": item["path"], "sha256": item["sha256"]}
        for item in sample["references"]
    ]
    if blindness["reference_inventory"] != expected_references:
        raise ContractError(f"{field}.model_prediction Reference inventory differs")
    prompt_sha256 = hashlib.sha256(sample["prompt"].encode("utf-8")).hexdigest()
    if blindness["prompt_sha256"] != prompt_sha256:
        raise ContractError(f"{field}.model_prediction Prompt identity differs")
    require_digest(
        blindness["inference_input_manifest_sha256"],
        f"{field}.model_prediction.target_blindness.inference_input_manifest_sha256",
    )
    if blindness["target_mounted_during_inference"] is not False:
        raise ContractError(f"{field}.model_prediction Target must not be mounted during inference")

    evaluation = require_keys(
        evidence["evaluation"],
        (
            "performed_after_inference",
            "target_video_sha256",
            "gap_nonblack_fraction",
            "gap_psnr_db",
            "gap_ssim",
        ),
        f"{field}.model_prediction.evaluation",
    )
    if evaluation["performed_after_inference"] is not True:
        raise ContractError(f"{field}.model_prediction evaluation must be post-inference")
    if evaluation["target_video_sha256"] != sample["media"]["target"]["sha256"]:
        raise ContractError(f"{field}.model_prediction evaluator Target identity differs")
    for key in ("gap_nonblack_fraction", "gap_psnr_db", "gap_ssim"):
        value = evaluation[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ContractError(f"{field}.model_prediction.evaluation.{key} must be numeric")
    if not 0 <= evaluation["gap_nonblack_fraction"] <= 1:
        raise ContractError(f"{field}.model_prediction gap_nonblack_fraction is invalid")
    if not 0 <= evaluation["gap_ssim"] <= 1:
        raise ContractError(f"{field}.model_prediction gap_ssim is invalid")
    return evidence


def canonical_final_prefix(task_id: str, task_name: str) -> str:
    task_id = require_string(task_id, "task.id")
    task_name = require_string(task_name, "task.name")
    if not re.fullmatch(r"Task_[0-9]+", task_id):
        raise ContractError("task.id must use Task_<number>")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", task_name):
        raise ContractError("task.name is not canonical")
    return f"s3://__OMNI_RV2V_BUCKET__/final/taxonomy/{task_id}_{task_name}/"


def aggregate_coverage(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deterministic Coverage records from the formal review samples."""
    if not isinstance(samples, list) or not samples:
        raise ContractError("samples must be a non-empty array")
    members: dict[str, list[str]] = {}
    seen_sample_ids: set[str] = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ContractError(f"samples[{index}] must be an object")
        sample_id = require_string(sample.get("sample_id"), f"samples[{index}].sample_id")
        if sample_id in seen_sample_ids:
            raise ContractError("samples contain duplicate sample IDs")
        seen_sample_ids.add(sample_id)
        strata = sample.get("strata")
        if not isinstance(strata, list) or not strata:
            raise ContractError(f"samples[{index}].strata must be non-empty")
        if len(strata) != len(set(strata)):
            raise ContractError(f"samples[{index}].strata contains duplicates")
        for stratum_index, raw_stratum in enumerate(strata):
            stratum = require_string(
                raw_stratum,
                f"samples[{index}].strata[{stratum_index}]",
            )
            members.setdefault(stratum, []).append(sample_id)
    return [
        {"stratum": stratum, "count": len(sample_ids), "sample_ids": sample_ids}
        for stratum, sample_ids in sorted(members.items())
    ]


def validate_sources(value: Any, source_inventory_sha256: Any) -> dict[str, Any]:
    """Validate one immutable source inventory or a sealed multi-source manifest.

    The legacy single-source object remains byte-for-byte valid.  A multi-source
    run binds an aggregate manifest digest in the existing identity field, while
    retaining an independently versioned inventory, adapter contract, and census
    for every source.  This avoids silently treating two raw datasets as one.
    """
    expected_digest = require_digest(
        source_inventory_sha256,
        "generation_run.identity.source_inventory_sha256",
    )
    if not isinstance(value, dict):
        raise ContractError("generation_run.sources must be an object")

    legacy_fields = {
        "inventory_uri",
        "inventory_sha256",
        "object_count",
        "total_bytes",
        "versioned",
    }
    if set(value) == legacy_fields:
        require_string(value["inventory_uri"], "generation_run.sources.inventory_uri")
        inventory_sha256 = require_digest(
            value["inventory_sha256"], "generation_run.sources.inventory_sha256"
        )
        if inventory_sha256 != expected_digest:
            raise ContractError("generation_run source inventory digests differ")
        require_integer(value["object_count"], "generation_run.sources.object_count", 1)
        require_integer(value["total_bytes"], "generation_run.sources.total_bytes", 1)
        if require_boolean(value["versioned"], "generation_run.sources.versioned") is not True:
            raise ContractError("generation_run.sources.versioned must equal true")
        return {"kind": "single-source", "records": []}

    multi_fields = {"kind", "manifest_uri", "manifest_sha256", "records"}
    if set(value) != multi_fields:
        raise ContractError(
            "generation_run.sources must be a legacy source inventory or a multi-source manifest"
        )
    if value["kind"] != "multi-source":
        raise ContractError("generation_run.sources.kind must equal multi-source")
    require_string(value["manifest_uri"], "generation_run.sources.manifest_uri")
    manifest_sha256 = require_digest(
        value["manifest_sha256"], "generation_run.sources.manifest_sha256"
    )
    if manifest_sha256 != expected_digest:
        raise ContractError("generation_run multi-source manifest digest differs from identity")
    records = value["records"]
    if not isinstance(records, list) or len(records) < 2:
        raise ContractError("generation_run.sources.records must contain at least two sources")

    source_ids: list[str] = []
    datasets: list[str] = []
    for index, record_value in enumerate(records):
        field = f"generation_run.sources.records[{index}]"
        record = require_keys(
            record_value,
            (
                "source_id",
                "dataset",
                "inventory_uri",
                "inventory_sha256",
                "object_count",
                "total_bytes",
                "versioned",
                "adapter",
                "census",
            ),
            field,
        )
        source_id = require_string(record["source_id"], f"{field}.source_id")
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", source_id):
            raise ContractError(f"{field}.source_id is not canonical")
        dataset = require_string(record["dataset"], f"{field}.dataset")
        require_string(record["inventory_uri"], f"{field}.inventory_uri")
        require_digest(record["inventory_sha256"], f"{field}.inventory_sha256")
        require_integer(record["object_count"], f"{field}.object_count", 1)
        require_integer(record["total_bytes"], f"{field}.total_bytes", 1)
        if require_boolean(record["versioned"], f"{field}.versioned") is not True:
            raise ContractError(f"{field}.versioned must equal true")
        adapter = require_keys(
            record["adapter"],
            ("adapter_id", "semantic_contract_sha256"),
            f"{field}.adapter",
        )
        require_string(adapter["adapter_id"], f"{field}.adapter.adapter_id")
        require_digest(
            adapter["semantic_contract_sha256"],
            f"{field}.adapter.semantic_contract_sha256",
        )
        census = require_keys(
            record["census"],
            ("uri", "sha256", "unit_count"),
            f"{field}.census",
        )
        require_string(census["uri"], f"{field}.census.uri")
        require_digest(census["sha256"], f"{field}.census.sha256")
        require_integer(census["unit_count"], f"{field}.census.unit_count", 1)
        source_ids.append(source_id)
        datasets.append(dataset)

    if source_ids != sorted(source_ids) or len(source_ids) != len(set(source_ids)):
        raise ContractError("generation_run.sources.records must have unique source_id-sorted order")
    if len(datasets) != len(set(datasets)):
        raise ContractError("generation_run.sources.records must have unique dataset values")
    if manifest_sha256 != digest_json({"kind": "multi-source", "records": records}):
        raise ContractError("generation_run multi-source manifest digest is not canonical")
    return {"kind": "multi-source", "records": records}


def validate_generation_run_manifest(
    value: Any,
    *,
    expected_stage: str | None = None,
    expected_work_type: str | None = None,
    expected_task: dict[str, Any] | None = None,
    expected_commit: str | None = None,
    expected_tree_sha256: str | None = None,
    expected_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = require_keys(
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
        "generation_run",
    )
    if manifest["schema_version"] != GENERATION_RUN_SCHEMA:
        raise ContractError(f"generation_run.schema_version must equal {GENERATION_RUN_SCHEMA}")
    if manifest["workflow"] != WORKFLOW:
        raise ContractError("generation_run.workflow is invalid")
    run_scope = manifest["run_scope"]
    if run_scope not in {"validation", "full"}:
        raise ContractError("generation_run.run_scope is invalid")
    if expected_stage is not None:
        expected_scope = "validation" if expected_stage == "gate-b" else "full"
        if run_scope != expected_scope:
            raise ContractError("generation_run.run_scope differs from Stage")
    work_type = manifest["work_type"]
    if work_type not in {"pipeline", "generator"}:
        raise ContractError("generation_run.work_type is invalid")
    if expected_work_type is not None and work_type != expected_work_type:
        raise ContractError("generation_run.work_type differs from evidence")

    task = require_keys(manifest["task"], ("id", "name", "root"), "generation_run.task")
    for key in task:
        require_string(task[key], f"generation_run.task.{key}")
    if expected_task is not None and task != expected_task:
        raise ContractError("generation_run.task differs from evidence")

    identity = require_keys(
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
        "generation_run.identity",
    )
    commit = require_commit(identity["code_commit"], "generation_run.identity.code_commit")
    tree_sha256 = require_digest(
        identity["task_tree_sha256"], "generation_run.identity.task_tree_sha256"
    )
    dependency_lock = identity["dependency_lock_sha256"]
    container_digest = identity["container_image_digest"]
    if dependency_lock is not None:
        require_digest(dependency_lock, "generation_run.identity.dependency_lock_sha256")
    if container_digest is not None:
        text = require_string(
            container_digest, "generation_run.identity.container_image_digest"
        )
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", text):
            raise ContractError("generation_run.identity.container_image_digest is invalid")
    if dependency_lock is None and container_digest is None:
        raise ContractError("generation_run identity requires a dependency lock or container digest")
    require_digest(
        identity["source_inventory_sha256"],
        "generation_run.identity.source_inventory_sha256",
    )
    entrypoint = require_string(identity["entrypoint"], "generation_run.identity.entrypoint")
    if entrypoint.startswith(("/", "~")) or ".." in Path(entrypoint).parts:
        raise ContractError("generation_run entrypoint must be repository-relative")
    arguments = identity["arguments"]
    if not isinstance(arguments, list) or any(not isinstance(item, str) for item in arguments):
        raise ContractError("generation_run.identity.arguments must be a string array")
    require_digest(identity["config_sha256"], "generation_run.identity.config_sha256")
    if not (
        identity["seed"] is None
        or isinstance(identity["seed"], str)
        or (isinstance(identity["seed"], int) and not isinstance(identity["seed"], bool))
    ):
        raise ContractError("generation_run.identity.seed is invalid")
    require_string(identity["order"], "generation_run.identity.order")
    if expected_commit is not None and commit != expected_commit:
        raise ContractError("generation_run code commit differs from evidence")
    if expected_tree_sha256 is not None and tree_sha256 != expected_tree_sha256:
        raise ContractError("generation_run task tree differs from evidence")

    environment = require_keys(
        manifest["environment"], ("python", "ffmpeg", "tools"), "generation_run.environment"
    )
    require_string(environment["python"], "generation_run.environment.python")
    require_string(environment["ffmpeg"], "generation_run.environment.ffmpeg")
    if not isinstance(environment["tools"], dict) or not environment["tools"]:
        raise ContractError("generation_run.environment.tools must be non-empty")
    for name, version in environment["tools"].items():
        require_string(name, "generation_run.environment.tools key")
        require_string(version, f"generation_run.environment.tools.{name}")

    source_context = validate_sources(manifest["sources"], identity["source_inventory_sha256"])
    if expected_data is not None and source_context["kind"] == "multi-source":
        expected_full = expected_data.get("expected_full_units")
        if isinstance(expected_full, dict) and "count" in expected_full:
            expected_units = require_integer(
                expected_full["count"],
                "data.expected_full_units.count",
                1,
            )
            census_units = sum(record["census"]["unit_count"] for record in source_context["records"])
            if census_units != expected_units:
                raise ContractError(
                    "generation_run multi-source census units differ from expected Full units"
                )

    invocation = require_keys(
        manifest["invocation"],
        ("command", "config", "credentials_mode"),
        "generation_run.invocation",
    )
    require_string(invocation["command"], "generation_run.invocation.command")
    if not isinstance(invocation["config"], dict):
        raise ContractError("generation_run.invocation.config must be an object")
    if digest_json(invocation["config"]) != identity["config_sha256"]:
        raise ContractError("generation_run invocation config digest differs")
    if invocation["credentials_mode"] != "environment":
        raise ContractError("generation_run.credentials_mode must equal environment")

    outputs = require_keys(
        manifest["outputs"],
        (
            "s3_prefix",
            "sample_count",
            "core_object_count",
            "reference_object_count",
            "payload_object_count",
            "payload_bytes",
            "inventory_uri",
            "inventory_sha256",
        ),
        "generation_run.outputs",
    )
    output_prefix = require_string(outputs["s3_prefix"], "generation_run.outputs.s3_prefix")
    if not output_prefix.startswith("s3://") or not output_prefix.endswith("/"):
        raise ContractError("generation_run.outputs.s3_prefix must be a slash-terminated S3 URI")
    if run_scope == "full" and output_prefix != canonical_final_prefix(task["id"], task["name"]):
        raise ContractError("generation_run Full output prefix must equal canonical RV2V Final")
    output_samples = require_integer(outputs["sample_count"], "generation_run.outputs.sample_count", 1)
    output_core = require_integer(outputs["core_object_count"], "generation_run.outputs.core_object_count", 4)
    output_references = require_integer(
        outputs["reference_object_count"], "generation_run.outputs.reference_object_count", 1
    )
    output_payload = require_integer(
        outputs["payload_object_count"], "generation_run.outputs.payload_object_count", 5
    )
    if output_core != output_samples * 4:
        raise ContractError("generation_run.outputs.core_object_count must equal sample_count * 4")
    if output_payload != output_core + output_references:
        raise ContractError(
            "generation_run.outputs.payload_object_count must equal core plus Reference objects"
        )
    require_integer(outputs["payload_bytes"], "generation_run.outputs.payload_bytes", 1)
    require_string(outputs["inventory_uri"], "generation_run.outputs.inventory_uri")
    require_digest(outputs["inventory_sha256"], "generation_run.outputs.inventory_sha256")
    if expected_data is not None:
        for key in (
            "s3_prefix",
            "sample_count",
            "core_object_count",
            "reference_object_count",
            "payload_object_count",
            "payload_bytes",
        ):
            if outputs[key] != expected_data[key]:
                raise ContractError(f"generation_run.outputs.{key} differs from evidence")

    reproducibility = require_keys(
        manifest["reproducibility"],
        (
            "resume_verified",
            "no_overwrite_verified",
            "clean_checkout_verified",
            "equivalence",
            "audit_uri",
            "audit_sha256",
        ),
        "generation_run.reproducibility",
    )
    for key in ("resume_verified", "no_overwrite_verified", "clean_checkout_verified"):
        if require_boolean(reproducibility[key], f"generation_run.reproducibility.{key}") is not True:
            raise ContractError(f"generation_run.reproducibility.{key} must equal true")
    if reproducibility["equivalence"] not in {"byte-identical", "decoded-frame-identical"}:
        raise ContractError("generation_run.reproducibility.equivalence is invalid")
    require_string(reproducibility["audit_uri"], "generation_run.reproducibility.audit_uri")
    require_digest(reproducibility["audit_sha256"], "generation_run.reproducibility.audit_sha256")
    require_timestamp(manifest["created_at_utc"], "generation_run.created_at_utc")
    if require_digest(manifest["generation_run_id"], "generation_run.generation_run_id") != generation_run_id(manifest):
        raise ContractError("generation_run_id differs from canonical identity")
    if require_digest(manifest["manifest_digest"], "generation_run.manifest_digest") != record_digest(
        manifest, "manifest_digest"
    ):
        raise ContractError("generation_run.manifest_digest differs from content")
    return manifest


def seal_generation_run_manifest(value: Any) -> dict[str, Any]:
    """Fill the two canonical identities on a complete v2 run manifest."""
    if not isinstance(value, dict):
        raise ContractError("generation_run must be an object")
    manifest = json.loads(json.dumps(value))
    manifest["generation_run_id"] = generation_run_id(manifest)
    manifest["manifest_digest"] = record_digest(manifest, "manifest_digest")
    return validate_generation_run_manifest(manifest)


def seal_evidence(value: Any) -> dict[str, Any]:
    """Seal a complete v2 evidence record without weakening its validation."""
    if not isinstance(value, dict) or value.get("schema_version") != EVIDENCE_SCHEMA:
        raise ContractError(f"seal-evidence requires {EVIDENCE_SCHEMA}")
    evidence = json.loads(json.dumps(value))
    evidence["evidence_digest"] = record_digest(evidence, "evidence_digest")
    return _validate_evidence_v2(evidence)


def _validate_evidence_v2(value: Any) -> dict[str, Any]:
    evidence = require_keys(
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
        raise ContractError(f"schema_version must equal {EVIDENCE_SCHEMA}")
    if evidence["workflow"] != WORKFLOW:
        raise ContractError(f"workflow must equal {WORKFLOW}")
    stage = evidence["stage"]
    if stage not in {"gate-b", "gate-c"}:
        raise ContractError("stage must be gate-b or gate-c")
    work_type = evidence["work_type"]
    if work_type not in {"pipeline", "generator"}:
        raise ContractError("work_type must be pipeline or generator")
    evaluator_login = require_string(evidence["human_evaluator_login"], "human_evaluator_login")
    if not re.fullmatch(r"(?!.*--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", evaluator_login):
        raise ContractError("human_evaluator_login is not canonical")

    task = require_keys(evidence["task"], ("id", "name", "root"), "task")
    task_id = require_string(task["id"], "task.id")
    task_name = require_string(task["name"], "task.name")
    task_root = require_string(task["root"], "task.root")
    canonical_final_prefix(task_id, task_name)
    expected_prefix = "pipelines/" if work_type == "pipeline" else "generators/"
    expected_location = "/not_ready/" if stage == "gate-b" else "/ready/"
    if (
        not task_root.startswith(expected_prefix)
        or expected_location not in f"/{task_root}/"
        or ".." in Path(task_root).parts
        or not Path(task_root).name.startswith(f"{task_id}_{task_name}_data-")
    ):
        raise ContractError("task.root does not match Stage, work_type, or task identity")

    pull_request = require_keys(
        evidence["pull_request"],
        ("repository", "number", "base_branch", "base_sha", "head_branch", "head_commit"),
        "pull_request",
    )
    if pull_request["repository"] != REPOSITORY:
        raise ContractError(f"pull_request.repository must equal {REPOSITORY}")
    require_integer(pull_request["number"], "pull_request.number", 1)
    if pull_request["base_branch"] != "dev":
        raise ContractError("pull_request.base_branch must equal dev")
    require_commit(pull_request["base_sha"], "pull_request.base_sha")
    require_string(pull_request["head_branch"], "pull_request.head_branch")
    require_commit(pull_request["head_commit"], "pull_request.head_commit")

    code = require_keys(
        evidence["code"],
        (
            "producing_commit",
            "full_generation",
            "pipeline_name",
            "pipeline_version",
            "relevant_paths",
            "relevant_tree_sha256",
        ),
        "code",
    )
    producing_commit = require_commit(code["producing_commit"], "code.producing_commit")
    pipeline_name = require_string(code["pipeline_name"], "code.pipeline_name")
    pipeline_version = require_string(code["pipeline_version"], "code.pipeline_version")
    if code["relevant_paths"] != [task_root]:
        raise ContractError("code.relevant_paths must contain exactly task.root")
    relevant_tree = require_digest(code["relevant_tree_sha256"], "code.relevant_tree_sha256")
    full = require_keys(
        code["full_generation"],
        ("status", "reason", "commit", "task_root", "tree_sha256"),
        "code.full_generation",
    )
    if stage == "gate-b":
        if full["status"] != "not-applicable":
            raise ContractError("Gate B full_generation.status must be not-applicable")
        require_string(full["reason"], "code.full_generation.reason")
        if any(full[key] is not None for key in ("commit", "task_root", "tree_sha256")):
            raise ContractError("Gate B Full commit/root/tree must be null")
        run_commit = producing_commit
        run_tree = relevant_tree
        run_task = task
    else:
        if full["status"] != "bound" or full["reason"] is not None:
            raise ContractError("Gate C full_generation must be bound with null reason")
        run_commit = require_commit(full["commit"], "code.full_generation.commit")
        full_root = require_string(full["task_root"], "code.full_generation.task_root")
        run_tree = require_digest(full["tree_sha256"], "code.full_generation.tree_sha256")
        if (
            "/not_ready/" not in f"/{full_root}/"
            or Path(full_root).name != Path(task_root).name
            or Path(full_root).parts[0] != Path(task_root).parts[0]
        ):
            raise ContractError("Gate C Full task root must be the same task under not_ready")
        run_task = {"id": task_id, "name": task_name, "root": full_root}

    raw_run = evidence["generation_run"]
    if not isinstance(raw_run, dict):
        raise ContractError("generation_run must be an object")
    run_id = require_digest(raw_run.get("generation_run_id"), "generation_run.generation_run_id")
    data = require_keys(
        evidence["data"],
        (
            "scope",
            "s3_prefix",
            "review_s3_prefix",
            "sample_count",
            "core_object_count",
            "reference_object_count",
            "payload_object_count",
            "payload_bytes",
            "auxiliary_object_count",
            "review_sample_count",
            "review_reference_object_count",
            "review_payload_bytes",
            "expected_full_units",
            "dataset_identity",
        ),
        "data",
    )
    expected_scope = "validation" if stage == "gate-b" else "final"
    if data["scope"] != expected_scope:
        raise ContractError(f"data.scope must equal {expected_scope}")
    s3_prefix = require_string(data["s3_prefix"], "data.s3_prefix")
    review_prefix = require_string(data["review_s3_prefix"], "data.review_s3_prefix")
    expected_review_prefix = (
        f"s3://__OMNI_RV2V_BUCKET__/validation/{task_id}_{task_name}/runs/{run_id}/{stage}/"
    )
    if review_prefix != expected_review_prefix:
        raise ContractError("data.review_s3_prefix must bind task, generation run, and Stage")
    if stage == "gate-b" and s3_prefix != review_prefix:
        raise ContractError("Gate B data.s3_prefix must equal review_s3_prefix")
    if stage == "gate-c" and s3_prefix != canonical_final_prefix(task_id, task_name):
        raise ContractError("Gate C data.s3_prefix must equal canonical RV2V Final")
    sample_count = require_integer(data["sample_count"], "data.sample_count", 1)
    core_count = require_integer(data["core_object_count"], "data.core_object_count", 4)
    reference_count = require_integer(data["reference_object_count"], "data.reference_object_count", 1)
    payload_count = require_integer(data["payload_object_count"], "data.payload_object_count", 5)
    require_integer(data["payload_bytes"], "data.payload_bytes", 1)
    require_integer(data["auxiliary_object_count"], "data.auxiliary_object_count", 0)
    if core_count != sample_count * 4:
        raise ContractError("data.core_object_count must equal sample_count * 4")
    if payload_count != core_count + reference_count:
        raise ContractError("data.payload_object_count must equal core plus Reference objects")
    review_count = require_integer(data["review_sample_count"], "data.review_sample_count", 1)
    review_reference_count = require_integer(
        data["review_reference_object_count"], "data.review_reference_object_count", 1
    )
    review_payload_bytes = require_integer(data["review_payload_bytes"], "data.review_payload_bytes", 1)
    expected_full = require_keys(
        data["expected_full_units"], ("count", "derivation"), "data.expected_full_units"
    )
    require_integer(expected_full["count"], "data.expected_full_units.count", 1)
    require_string(expected_full["derivation"], "data.expected_full_units.derivation")

    validate_generation_run_manifest(
        raw_run,
        expected_stage=stage,
        expected_work_type=work_type,
        expected_task=run_task,
        expected_commit=run_commit,
        expected_tree_sha256=run_tree,
        expected_data=data,
    )
    source_context = validate_sources(
        raw_run["sources"], raw_run["identity"]["source_inventory_sha256"]
    )
    if stage == "gate-b":
        if data["dataset_identity"] is not None:
            raise ContractError("Gate B data.dataset_identity must be null")
    elif source_context["kind"] == "single-source":
        require_string(data["dataset_identity"], "data.dataset_identity")
    else:
        dataset_identity = require_keys(
            data["dataset_identity"],
            (
                "kind",
                "source_manifest_uri",
                "source_manifest_sha256",
                "source_ids",
            ),
            "data.dataset_identity",
        )
        if dataset_identity["kind"] != "multi-source":
            raise ContractError("data.dataset_identity.kind must equal multi-source")
        if dataset_identity["source_manifest_uri"] != raw_run["sources"]["manifest_uri"]:
            raise ContractError("data.dataset_identity source manifest URI differs from generation run")
        if (
            require_digest(
                dataset_identity["source_manifest_sha256"],
                "data.dataset_identity.source_manifest_sha256",
            )
            != raw_run["sources"]["manifest_sha256"]
        ):
            raise ContractError("data.dataset_identity source manifest digest differs from generation run")
        source_ids = dataset_identity["source_ids"]
        if not isinstance(source_ids, list) or any(not isinstance(item, str) for item in source_ids):
            raise ContractError("data.dataset_identity.source_ids must be a string array")
        declared_source_ids = [record["source_id"] for record in source_context["records"]]
        if source_ids != declared_source_ids:
            raise ContractError("data.dataset_identity.source_ids differ from generation run")

    samples = evidence["samples"]
    if not isinstance(samples, list) or not samples:
        raise ContractError("samples must be a non-empty array")
    if review_count != len(samples):
        raise ContractError("data.review_sample_count differs from formal review samples")
    if stage == "gate-b" and review_count != sample_count:
        raise ContractError("Gate B must review the complete formal Validation")
    if stage == "gate-c" and review_count > sample_count:
        raise ContractError("Gate C review samples exceed Final data units")

    sample_ids: list[str] = []
    fingerprints: list[str] = []
    reviewed_references = 0
    reviewed_bytes = 0
    all_machine_checks: list[dict[str, Any]] = []
    model_prediction_count = 0
    sample_source_datasets: list[str] = []
    for index, sample_value in enumerate(samples):
        field = f"samples[{index}]"
        sample = require_keys(
            sample_value,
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
                "references",
                "automated_checks",
            ),
            field,
        )
        sample_id = require_string(sample["sample_id"], f"{field}.sample_id")
        sample_ids.append(sample_id)
        strata = sample["strata"]
        if not isinstance(strata, list) or not strata:
            raise ContractError(f"{field}.strata must be non-empty")
        if len(strata) != len(set(strata)):
            raise ContractError(f"{field}.strata contains duplicates")
        for stratum_index, stratum in enumerate(strata):
            require_string(stratum, f"{field}.strata[{stratum_index}]")
        require_string(sample["selection_reason"], f"{field}.selection_reason")
        cues = sample["viewing_cues"]
        if not isinstance(cues, list) or not 1 <= len(cues) <= 3:
            raise ContractError(f"{field}.viewing_cues must contain one to three items")
        for cue_index, cue in enumerate(cues):
            require_string(cue, f"{field}.viewing_cues[{cue_index}]")
        source = require_keys(sample["source"], ("dataset", "sample_id", "uri"), f"{field}.source")
        for key in source:
            require_string(source[key], f"{field}.source.{key}")
        sample_source_datasets.append(source["dataset"])
        prompt = require_string(sample["prompt"], f"{field}.prompt")
        files = require_keys(sample["files"], CORE_FILES, f"{field}.files")
        for filename in CORE_FILES:
            validate_file(files[filename], f"{field}.files.{filename}")
        prompt_bytes = prompt.encode("utf-8")
        if files["prompt.txt"] != {
            "bytes": len(prompt_bytes),
            "sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        }:
            raise ContractError(f"{field}.prompt differs from prompt.txt identity")
        metadata = sample["metadata"]
        if not isinstance(metadata, dict):
            raise ContractError(f"{field}.metadata must be an object")
        metadata_text = require_string(sample["metadata_text"], f"{field}.metadata_text")
        metadata_bytes = metadata_text.encode("utf-8")
        if files["metadata.json"] != {
            "bytes": len(metadata_bytes),
            "sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        }:
            raise ContractError(f"{field}.metadata_text differs from metadata.json identity")
        try:
            parsed_metadata = json.loads(metadata_text)
        except json.JSONDecodeError as error:
            raise ContractError(f"{field}.metadata_text is invalid JSON") from error
        if parsed_metadata != metadata:
            raise ContractError(f"{field}.metadata_text differs from metadata")
        try:
            validate_metadata(metadata, sample_id=sample_id, expected_commit=run_commit)
        except ValueError as error:
            raise ContractError(f"{field}.metadata: {error}") from error
        if metadata["task"]["id"] != task_id or metadata["task"]["name"] != task_name:
            raise ContractError(f"{field}.metadata task differs from evidence task")
        if metadata["pipeline"]["name"] != pipeline_name or metadata["pipeline"]["version"] != pipeline_version:
            raise ContractError(f"{field}.metadata pipeline differs from evidence")
        if any(metadata["source"][key] != source[key] for key in source):
            raise ContractError(f"{field}.source differs from metadata")
        media = require_keys(sample["media"], ("input", "target"), f"{field}.media")
        for role in ("input", "target"):
            media_record = validate_media(media[role], f"{field}.media.{role}")
            if media_record["bytes"] != files[f"{role}_video.mp4"]["bytes"] or media_record["sha256"] != files[f"{role}_video.mp4"]["sha256"]:
                raise ContractError(f"{field}.{role} media/file identity differs")
            for key in ("width", "height", "fps", "num_frames"):
                if media_record[key] != metadata["media"][role][key]:
                    raise ContractError(f"{field}.media.{role}.{key} differs from metadata")
        references = sample["references"]
        if not isinstance(references, list) or not references:
            raise ContractError(f"{field}.references must be non-empty")
        valid_references = [
            validate_reference(reference, f"{field}.references[{reference_index}]")
            for reference_index, reference in enumerate(references)
        ]
        reference_paths = [reference["path"] for reference in valid_references]
        if reference_paths != sorted(reference_paths) or len(reference_paths) != len(set(reference_paths)):
            raise ContractError(f"{field}.references must have unique path-sorted order")
        comparable = [
            {key: reference[key] for key in ("path", "mime_type", "bytes", "sha256", "properties")}
            for reference in valid_references
        ]
        if comparable != metadata["reference"]["assets"]:
            raise ContractError(f"{field}.references differ from metadata Reference inventory")
        checks = sample["automated_checks"]
        if not isinstance(checks, list) or not checks:
            raise ContractError(f"{field}.automated_checks must be non-empty")
        seen_check_ids: set[str] = set()
        for check_index, check in enumerate(checks):
            valid_check = validate_check_v2(check, f"{field}.automated_checks[{check_index}]")
            if valid_check["id"] in seen_check_ids:
                raise ContractError(f"{field}.automated_checks contains duplicate IDs")
            seen_check_ids.add(valid_check["id"])
            all_machine_checks.append(valid_check)
        if model_prediction_for_sample(sample, field) is not None:
            model_prediction_count += 1
        reviewed_references += len(valid_references)
        reviewed_bytes += sum(record["bytes"] for record in files.values())
        reviewed_bytes += sum(record["bytes"] for record in valid_references)
        fingerprints.append(metadata["identity"]["sample_fingerprint"])

    if len(sample_ids) != len(set(sample_ids)):
        raise ContractError("samples contain duplicate sample IDs")
    if len(fingerprints) != len(set(fingerprints)):
        raise ContractError("samples contain duplicate Reference-bound fingerprints")
    if source_context["kind"] == "multi-source":
        records_by_dataset = {
            record["dataset"]: record for record in source_context["records"]
        }
        source_ids_by_dataset = {
            record["dataset"]: record["source_id"] for record in source_context["records"]
        }
        unknown_datasets = sorted(set(sample_source_datasets) - set(records_by_dataset))
        if unknown_datasets:
            raise ContractError(
                "formal samples use datasets absent from generation_run multi-source records"
            )
        observed_source_ids = {
            source_ids_by_dataset[dataset] for dataset in sample_source_datasets
        }
        required_source_ids = set(source_ids_by_dataset.values())
        if observed_source_ids != required_source_ids:
            raise ContractError("formal Validation must include every multi-source dataset")
        for sample in samples:
            expected_stratum = "source:" + source_ids_by_dataset[sample["source"]["dataset"]]
            if expected_stratum not in sample["strata"]:
                raise ContractError(
                    f"{sample['sample_id']}: multi-source samples must declare {expected_stratum}"
                )
    if model_prediction_count not in {0, len(samples)}:
        raise ContractError(
            "model Prediction evidence must be present for every reviewed sample or none"
        )
    if review_reference_count != reviewed_references:
        raise ContractError("data.review_reference_object_count differs from samples")
    if review_payload_bytes != reviewed_bytes:
        raise ContractError("data.review_payload_bytes differs from samples")
    if stage == "gate-b" and (
        review_reference_count != reference_count or review_payload_bytes != data["payload_bytes"]
    ):
        raise ContractError("Gate B must review the complete formal Validation payload")

    coverage = evidence["coverage"]
    if not isinstance(coverage, list) or not coverage:
        raise ContractError("coverage must be non-empty")
    coverage_names: set[str] = set()
    coverage_union: set[str] = set()
    coverage_members: dict[str, set[str]] = {}
    for index, item in enumerate(coverage):
        field = f"coverage[{index}]"
        record = require_keys(item, ("stratum", "count", "sample_ids"), field)
        stratum = require_string(record["stratum"], f"{field}.stratum")
        if stratum in coverage_names:
            raise ContractError("coverage contains duplicate strata")
        coverage_names.add(stratum)
        members = record["sample_ids"]
        if not isinstance(members, list) or not members:
            raise ContractError(f"{field}.sample_ids must be non-empty")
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
    for sample in samples:
        for stratum in sample["strata"]:
            if sample["sample_id"] not in coverage_members.get(stratum, set()):
                raise ContractError(f"{sample['sample_id']}: stratum is not represented in coverage")

    top_checks = evidence["automated_checks"]
    if not isinstance(top_checks, list) or not top_checks:
        raise ContractError("automated_checks must be non-empty")
    top_check_ids: set[str] = set()
    for index, check in enumerate(top_checks):
        valid_check = validate_check_v2(check, f"automated_checks[{index}]")
        if valid_check["id"] in top_check_ids:
            raise ContractError("automated_checks contains duplicate IDs")
        top_check_ids.add(valid_check["id"])
        all_machine_checks.append(valid_check)
    failed_checks = sorted(check["id"] for check in all_machine_checks if check["status"] != "PASS")
    if failed_checks:
        raise ContractError(f"automated checks failed: {failed_checks}")

    presentation = require_keys(
        evidence["presentation"],
        ("title", "task_summary", "privacy_mode", "playback_mode", "review_question"),
        "presentation",
    )
    for key in ("title", "task_summary", "review_question"):
        require_string(presentation[key], f"presentation.{key}")
    if presentation["privacy_mode"] not in {"public", "restricted", "redacted-proxy"}:
        raise ContractError("presentation.privacy_mode is invalid")
    if presentation["playback_mode"] not in {"continuation", "synchronized"}:
        raise ContractError("presentation.playback_mode is invalid")

    audit = require_keys(
        evidence["audit"],
        (
            "scope",
            "source_or_full_unit_count",
            "machine_audited_unit_count",
            "machine_passed_unit_count",
            "machine_failed_unit_count",
            "formal_validation_unit_count",
            "human_reviewed_unit_count",
            "report_uri",
            "sha256",
        ),
        "audit",
    )
    expected_audit_scope = "source" if stage == "gate-b" else "full"
    if audit["scope"] != expected_audit_scope:
        raise ContractError(f"audit.scope must equal {expected_audit_scope}")
    audit_total = require_integer(audit["source_or_full_unit_count"], "audit.source_or_full_unit_count", 1)
    machine_total = require_integer(audit["machine_audited_unit_count"], "audit.machine_audited_unit_count", 1)
    machine_passed = require_integer(audit["machine_passed_unit_count"], "audit.machine_passed_unit_count", 0)
    machine_failed = require_integer(audit["machine_failed_unit_count"], "audit.machine_failed_unit_count", 0)
    formal_total = require_integer(audit["formal_validation_unit_count"], "audit.formal_validation_unit_count", 1)
    human_total = require_integer(audit["human_reviewed_unit_count"], "audit.human_reviewed_unit_count", 1)
    if machine_total > audit_total:
        raise ContractError("machine-audited pool exceeds source/full audit scope")
    if machine_passed + machine_failed != machine_total:
        raise ContractError("machine audit PASS/FAIL counts differ from machine-audited pool")
    if machine_failed != 0:
        raise ContractError("formal evidence requires zero machine-audit failures")
    if formal_total > machine_total:
        raise ContractError("formal Validation exceeds machine-audited pool")
    if formal_total != review_count or human_total != review_count:
        raise ContractError("formal Validation and human-reviewed counts must equal review samples")
    if stage == "gate-c" and (audit_total != sample_count or machine_total != sample_count):
        raise ContractError("Gate C machine audit must cover every Final data unit")
    report_uri = require_string(audit["report_uri"], "audit.report_uri")
    if not report_uri.startswith(("s3://", "http://", "https://")):
        raise ContractError("audit.report_uri must use S3 or HTTP(S)")
    require_digest(audit["sha256"], "audit.sha256")
    require_timestamp(evidence["generated_at_utc"], "generated_at_utc")
    if require_digest(evidence["evidence_digest"], "evidence_digest") != evidence_identity(evidence):
        raise ContractError("evidence_digest does not match canonical evidence")
    return evidence


def validate_evidence(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError("evidence must be an object")
    schema_version = value.get("schema_version")
    if schema_version == LEGACY_EVIDENCE_SCHEMA:
        return _validate_evidence_v1(value)
    if schema_version == EVIDENCE_SCHEMA:
        return _validate_evidence_v2(value)
    raise ContractError(
        f"schema_version must be {LEGACY_EVIDENCE_SCHEMA} or {EVIDENCE_SCHEMA}"
    )


def pull_request_identity(evidence: dict[str, Any]) -> dict[str, Any]:
    pull_request = evidence["pull_request"]
    if evidence["schema_version"] == LEGACY_EVIDENCE_SCHEMA:
        return {
            "repository": pull_request["repository"],
            "number": pull_request["number"],
            "base_branch": pull_request["base"],
            "head_branch": pull_request["head"],
            "head_commit": pull_request["head_commit"],
            "human_evaluator_login": pull_request["human_evaluator_login"],
        }
    return {
        "repository": pull_request["repository"],
        "number": pull_request["number"],
        "base_branch": pull_request["base_branch"],
        "head_branch": pull_request["head_branch"],
        "head_commit": pull_request["head_commit"],
        "human_evaluator_login": evidence["human_evaluator_login"],
    }


def task_root_identity(evidence: dict[str, Any]) -> str:
    if evidence["schema_version"] == LEGACY_EVIDENCE_SCHEMA:
        return evidence["code"]["task_root"]
    return evidence["task"]["root"]


def validate_github_state(
    evidence: dict[str, Any], live_state: Any, purpose: str
) -> dict[str, Any]:
    """Bind a read-only GitHub PR projection to the evidence's exact head."""
    validate_evidence(evidence)
    state = require_keys(
        live_state,
        (
            "state",
            "isDraft",
            "headRefOid",
            "baseRefName",
            "headRefName",
            "reviewRequests",
        ),
        "github_state",
    )
    if purpose not in {"owner", "evaluator"}:
        raise ContractError("purpose must be owner or evaluator")
    if state["state"] != "OPEN":
        raise ContractError("GitHub pull request must be OPEN")
    if not isinstance(state["isDraft"], bool):
        raise ContractError("github_state.isDraft must be boolean")
    require_commit(state["headRefOid"], "github_state.headRefOid")
    for key in ("baseRefName", "headRefName"):
        require_string(state[key], f"github_state.{key}")
    requests = state["reviewRequests"]
    if not isinstance(requests, list) or any(
        not isinstance(login, str) or not login.strip() for login in requests
    ):
        raise ContractError("github_state.reviewRequests must be a login array")
    if len(requests) != len(set(requests)):
        raise ContractError("github_state.reviewRequests must be unique")

    expected = pull_request_identity(evidence)
    if state["headRefOid"] != expected["head_commit"]:
        raise ContractError("GitHub head commit differs from sealed evidence")
    if state["baseRefName"] != expected["base_branch"]:
        raise ContractError("GitHub base branch differs from sealed evidence")
    if state["headRefName"] != expected["head_branch"]:
        raise ContractError("GitHub head branch differs from sealed evidence")
    if purpose == "owner" and not state["isDraft"]:
        raise ContractError("Owner checkpoint requires a Draft pull request")
    if purpose == "evaluator":
        if state["isDraft"]:
            raise ContractError("Evaluator checkpoint requires a Ready pull request")
        evaluator = expected["human_evaluator_login"]
        if evaluator not in requests:
            raise ContractError("sealed Human Evaluator is not currently requested")
    return {
        "schema": "rv2v-github-state/1",
        "purpose": purpose,
        "repository": expected["repository"],
        "pull_request": expected["number"],
        "head_commit": expected["head_commit"],
        "evidence_digest": evidence_identity(evidence),
        "valid": True,
    }


def _review_request_login(value: Any) -> str:
    if not isinstance(value, dict):
        raise ContractError("GitHub review request must be an object")
    login = value.get("login")
    if login is None and isinstance(value.get("requestedReviewer"), dict):
        login = value["requestedReviewer"].get("login")
    return require_string(login, "GitHub review request login")


def fetch_github_state(evidence: dict[str, Any]) -> dict[str, Any]:
    """Fetch only the PR fields needed for exact-head validation."""
    validate_evidence(evidence)
    pull_request = pull_request_identity(evidence)
    command = [
        "gh",
        "pr",
        "view",
        str(pull_request["number"]),
        "--repo",
        pull_request["repository"],
        "--json",
        "state,isDraft,headRefOid,baseRefName,headRefName,reviewRequests",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", "") or str(error)
        raise ContractError(f"unable to read GitHub pull request: {detail.strip()}") from error
    try:
        raw = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ContractError("GitHub returned invalid JSON") from error
    record = require_keys(
        raw,
        (
            "state",
            "isDraft",
            "headRefOid",
            "baseRefName",
            "headRefName",
            "reviewRequests",
        ),
        "GitHub response",
    )
    review_requests = record["reviewRequests"]
    if not isinstance(review_requests, list):
        raise ContractError("GitHub reviewRequests must be an array")
    return {
        **record,
        "reviewRequests": sorted(_review_request_login(item) for item in review_requests),
    }


def review_media_ids(sample: dict[str, Any]) -> list[str]:
    """Return every required review video in the renderer's canonical order."""
    sample_id = sample["sample_id"]
    references = [
        f"{sample_id}:reference:{index}"
        for index, reference in enumerate(sample["references"])
        if reference["presentation_kind"] == "video"
    ]
    comparison = [f"{sample_id}:input"]
    if model_prediction_for_sample(sample) is not None:
        comparison.append(f"{sample_id}:prediction")
    comparison.append(f"{sample_id}:target")
    return [*references, *comparison]


def validate_playback_exception(
    value: Any,
    sample: dict[str, Any],
    *,
    field: str,
) -> dict[str, Any]:
    exception = require_keys(value, ("kind", "media"), field)
    if exception["kind"] != PLAYBACK_EXCEPTION_KIND:
        raise ContractError(f"{field}.kind must equal {PLAYBACK_EXCEPTION_KIND}")
    media = exception["media"]
    if not isinstance(media, list):
        raise ContractError(f"{field}.media must be an array")
    expected_media_ids = review_media_ids(sample)
    if len(media) != len(expected_media_ids):
        raise ContractError(f"{field}.media must contain every required review video")
    for index, expected_media_id in enumerate(expected_media_ids):
        item_field = f"{field}.media[{index}]"
        telemetry = require_keys(
            media[index],
            ("media_id", "played_seconds", "duration_seconds", "played_percent"),
            item_field,
        )
        if telemetry["media_id"] != expected_media_id:
            raise ContractError(
                f"{item_field}.media_id must follow the required review-media order"
            )
        played_seconds = require_number(
            telemetry["played_seconds"], f"{item_field}.played_seconds"
        )
        duration_seconds = require_number(
            telemetry["duration_seconds"],
            f"{item_field}.duration_seconds",
            minimum=0.001,
        )
        played_percent = require_number(
            telemetry["played_percent"], f"{item_field}.played_percent"
        )
        if played_seconds > duration_seconds:
            raise ContractError(
                f"{item_field}.played_seconds exceeds duration_seconds"
            )
        if played_percent > 100:
            raise ContractError(f"{item_field}.played_percent exceeds 100")
        expected_percent = played_seconds / duration_seconds * 100
        if abs(played_percent - expected_percent) > 0.01:
            raise ContractError(
                f"{item_field}.played_percent does not match playback"
            )
    return exception


def _validate_review_candidate(
    value: Any, evidence: dict[str, Any]
) -> dict[str, Any]:
    validate_evidence(evidence)
    export = require_keys(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "evidence_digest",
            "repository",
            "pull_request",
            "head_commit",
            "response",
            "checklist",
            "notes",
            "created_at_utc",
        ),
        "review_export",
    )
    if export["schema_version"] != REVIEW_EXPORT_SCHEMA:
        raise ContractError(f"schema_version must equal {REVIEW_EXPORT_SCHEMA}")
    if export["workflow"] != WORKFLOW:
        raise ContractError(f"workflow must equal {WORKFLOW}")
    if export["role"] not in {"owner", "human-evaluator"}:
        raise ContractError("review_export.role is invalid")
    if export["response"] not in {"PASS", "FAIL"}:
        raise ContractError("review_export.response must be PASS or FAIL")
    notes = export["notes"]
    if not isinstance(notes, str):
        raise ContractError("review_export.notes must be a string")

    expected_pr = pull_request_identity(evidence)
    expected_bindings = {
        "evidence_digest": evidence_identity(evidence),
        "repository": expected_pr["repository"],
        "pull_request": expected_pr["number"],
        "head_commit": expected_pr["head_commit"],
    }
    for key, expected_value in expected_bindings.items():
        if export[key] != expected_value:
            raise ContractError(f"review_export.{key} differs from sealed evidence")

    require_timestamp(export["created_at_utc"], "review_export.created_at_utc")

    checklist = export["checklist"]
    if not isinstance(checklist, list):
        raise ContractError("review_export.checklist must be an array")
    samples = evidence["samples"]
    expected_sample_ids = [sample["sample_id"] for sample in samples]
    actual_sample_ids: list[str] = []
    for index, item in enumerate(checklist):
        item_field = f"checklist[{index}]"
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
        record = item
        actual_sample_ids.append(
            require_string(record["sample_id"], f"{item_field}.sample_id")
        )
        checks = require_keys(record["checks"], REVIEW_CHECKS, f"{item_field}.checks")
        for check in REVIEW_CHECKS:
            if checks[check] is not True:
                raise ContractError(f"{item_field}.checks.{check} must equal true")
        if "playback_exception" in record:
            validate_playback_exception(
                record["playback_exception"],
                samples[index],
                field=f"{item_field}.playback_exception",
            )
    if actual_sample_ids != expected_sample_ids:
        raise ContractError("review_export.checklist must match complete evidence sample order")
    return export


def seal_review_export(
    candidate: dict[str, Any], evidence: dict[str, Any]
) -> dict[str, Any]:
    """Validate and content-address a review result without publishing it."""
    _validate_review_candidate(candidate, evidence)
    return {**candidate, "review_export_digest": digest_json(candidate)}


def validate_review_export(
    value: Any, evidence: dict[str, Any]
) -> dict[str, Any]:
    sealed = require_keys(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "evidence_digest",
            "repository",
            "pull_request",
            "head_commit",
            "response",
            "checklist",
            "notes",
            "created_at_utc",
            "review_export_digest",
        ),
        "review_export",
    )
    digest = require_digest(
        sealed["review_export_digest"], "review_export.review_export_digest"
    )
    candidate = {key: sealed[key] for key in sealed if key != "review_export_digest"}
    _validate_review_candidate(candidate, evidence)
    if digest != digest_json(candidate):
        raise ContractError("review_export.review_export_digest does not match content")
    return sealed


def file_identity(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    digest = hashlib.sha256()
    size = 0
    try:
        with file_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
    except OSError as error:
        raise ContractError(f"cannot read {file_path}: {error}") from error
    if size <= 0:
        raise ContractError(f"file is empty: {file_path}")
    return {"bytes": size, "sha256": digest.hexdigest()}


def publication_resource_records(
    evidence: dict[str, Any],
    hosted_url: str,
    html_sha256: str,
    html_bytes: int,
) -> list[dict[str, Any]]:
    validate_evidence(evidence)
    require_web_url(hosted_url, "hosted_url")
    require_digest(html_sha256, "html_sha256")
    require_integer(html_bytes, "html_bytes", 1)
    return [
        {
            "kind": "html",
            "sample_id": None,
            "path": None,
            "url": hosted_url,
            "bytes": html_bytes,
            "sha256": html_sha256,
        },
        *resource_records(evidence),
    ]


def validate_http_verification(
    value: Any,
    evidence: dict[str, Any],
    expected_records: list[dict[str, Any]],
    hosted_url: str,
) -> dict[str, Any]:
    validate_evidence(evidence)
    report = require_keys(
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
        "http_verification",
    )
    if report["schema_version"] != HTTP_VERIFICATION_SCHEMA:
        raise ContractError("http_verification.schema_version is invalid")
    if report["workflow"] != WORKFLOW:
        raise ContractError("http_verification.workflow is invalid")
    if report["evidence_digest"] != evidence_identity(evidence):
        raise ContractError("http_verification.evidence_digest differs")
    if report["hosted_url"] != hosted_url:
        raise ContractError("http_verification.hosted_url differs")
    resources = report["resources"]
    if not isinstance(resources, list):
        raise ContractError("http_verification.resources must be an array")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(resources):
        field = f"http_verification.resources[{index}]"
        record = require_keys(
            item,
            ("kind", "sample_id", "path", "url", "bytes", "sha256", "status"),
            field,
        )
        if record["kind"] not in {"html", "input", "prediction", "target", "reference"}:
            raise ContractError(f"{field}.kind is invalid")
        if record["sample_id"] is not None:
            require_string(record["sample_id"], f"{field}.sample_id")
        if record["path"] is not None:
            require_string(record["path"], f"{field}.path")
        require_web_url(record["url"], f"{field}.url")
        require_integer(record["bytes"], f"{field}.bytes", 1)
        require_digest(record["sha256"], f"{field}.sha256")
        if record["status"] != "PASS":
            raise ContractError(f"{field}.status must equal PASS")
        normalized.append({key: record[key] for key in record if key != "status"})
    if normalized != expected_records:
        raise ContractError(
            "http_verification resources differ from complete expected resource order"
        )
    require_timestamp(report["completed_at_utc"], "http_verification.completed_at_utc")
    digest = require_digest(
        report["verification_digest"], "http_verification.verification_digest"
    )
    candidate = {key: report[key] for key in report if key != "verification_digest"}
    if digest != digest_json(candidate):
        raise ContractError("http_verification.verification_digest does not match content")
    return report


def stream_http_identity(url: str, timeout: float = 30.0) -> dict[str, Any]:
    require_web_url(url, "url")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "rv2v-workflow-3.5-http-verifier/1"},
    )
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.getcode() != 200:
                raise ContractError(f"HTTP {response.getcode()} for {url}")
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


def verify_http_records(
    expected_records: list[dict[str, Any]], timeout: float = 30.0
) -> list[dict[str, Any]]:
    observed_records: list[dict[str, Any]] = []
    for expected in expected_records:
        observed = stream_http_identity(expected["url"], timeout)
        if observed["bytes"] != expected["bytes"]:
            raise ContractError(f"HTTP bytes differ for {expected['url']}")
        if observed["sha256"] != expected["sha256"]:
            raise ContractError(f"HTTP SHA-256 differs for {expected['url']}")
        observed_records.append({**expected, "status": "PASS"})
    return observed_records


def create_http_verification(
    evidence: dict[str, Any],
    html_path: str | Path,
    hosted_url: str,
    timeout: float = 30.0,
) -> dict[str, Any]:
    html_identity = file_identity(html_path)
    records = publication_resource_records(
        evidence,
        hosted_url,
        html_identity["sha256"],
        html_identity["bytes"],
    )
    report = {
        "schema_version": HTTP_VERIFICATION_SCHEMA,
        "workflow": WORKFLOW,
        "evidence_digest": evidence_identity(evidence),
        "hosted_url": hosted_url,
        "resources": verify_http_records(records, timeout),
        "completed_at_utc": utc_now(),
    }
    report["verification_digest"] = digest_json(report)
    return validate_http_verification(report, evidence, records, hosted_url)


def validate_publication(
    value: Any, evidence: dict[str, Any]
) -> dict[str, Any]:
    validate_evidence(evidence)
    publication = require_keys(
        value,
        (
            "schema_version",
            "workflow",
            "stage",
            "repository",
            "pull_request",
            "head_commit",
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
        raise ContractError("publication.schema_version is invalid")
    if publication["workflow"] != WORKFLOW:
        raise ContractError("publication.workflow is invalid")
    pull_request = pull_request_identity(evidence)
    expected = {
        "stage": evidence["stage"],
        "repository": pull_request["repository"],
        "pull_request": pull_request["number"],
        "head_commit": pull_request["head_commit"],
        "evidence_digest": evidence_identity(evidence),
    }
    for key, expected_value in expected.items():
        if publication[key] != expected_value:
            raise ContractError(f"publication.{key} differs from evidence")
    require_web_url(publication["hosted_url"], "publication.hosted_url")
    require_digest(publication["html_sha256"], "publication.html_sha256")
    require_integer(publication["html_bytes"], "publication.html_bytes", 1)
    require_integer(publication["resource_count"], "publication.resource_count", 1)
    require_digest(publication["resources_sha256"], "publication.resources_sha256")
    require_digest(
        publication["http_verification_digest"],
        "publication.http_verification_digest",
    )
    if publication["http_verified"] is not True:
        raise ContractError("publication.http_verified must equal true")
    require_timestamp(publication["verified_at_utc"], "publication.verified_at_utc")
    digest = require_digest(
        publication["publication_digest"], "publication.publication_digest"
    )
    candidate = {key: publication[key] for key in publication if key != "publication_digest"}
    if digest != digest_json(candidate):
        raise ContractError("publication.publication_digest does not match content")
    return publication


def validate_publication_bundle(
    publication: dict[str, Any],
    http_report: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    validate_publication(publication, evidence)
    records = publication_resource_records(
        evidence,
        publication["hosted_url"],
        publication["html_sha256"],
        publication["html_bytes"],
    )
    validate_http_verification(
        http_report,
        evidence,
        records,
        publication["hosted_url"],
    )
    expected = {
        "resource_count": len(records),
        "resources_sha256": digest_json(records),
        "http_verification_digest": http_report["verification_digest"],
        "verified_at_utc": http_report["completed_at_utc"],
    }
    for key, expected_value in expected.items():
        if publication[key] != expected_value:
            raise ContractError(f"publication.{key} differs from HTTP verification")
    return publication


def seal_publication(
    evidence: dict[str, Any],
    html_path: str | Path,
    hosted_url: str,
    http_report: dict[str, Any],
) -> dict[str, Any]:
    html_identity = file_identity(html_path)
    records = publication_resource_records(
        evidence,
        hosted_url,
        html_identity["sha256"],
        html_identity["bytes"],
    )
    validate_http_verification(http_report, evidence, records, hosted_url)
    pull_request = evidence["pull_request"]
    publication = {
        "schema_version": PUBLICATION_SCHEMA,
        "workflow": WORKFLOW,
        "stage": evidence["stage"],
        "repository": pull_request["repository"],
        "pull_request": pull_request["number"],
        "head_commit": pull_request["head_commit"],
        "evidence_digest": evidence_identity(evidence),
        "hosted_url": hosted_url,
        "html_sha256": html_identity["sha256"],
        "html_bytes": html_identity["bytes"],
        "resource_count": len(records),
        "resources_sha256": digest_json(records),
        "http_verification_digest": http_report["verification_digest"],
        "http_verified": True,
        "verified_at_utc": http_report["completed_at_utc"],
    }
    publication["publication_digest"] = digest_json(publication)
    return validate_publication_bundle(publication, http_report, evidence)


def validate_attestation(
    value: Any,
    evidence: dict[str, Any],
    publication: dict[str, Any],
    expected_role: str | None = None,
) -> dict[str, Any]:
    validate_publication(publication, evidence)
    attestation = require_keys(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "actor",
            "stage",
            "result",
            "repository",
            "pull_request",
            "current_head",
            "evidence_digest",
            "publication_digest",
            "hosted_url",
            "reviewed_sample_ids",
            "checklist",
            "review_export_digest",
            "notes",
            "review_exported_at_utc",
            "recorded_at_utc",
            "attestation_digest",
        ),
        "attestation",
    )
    if attestation["schema_version"] != ATTESTATION_SCHEMA:
        raise ContractError("attestation.schema_version is invalid")
    if attestation["workflow"] != WORKFLOW:
        raise ContractError("attestation.workflow is invalid")
    role = attestation["role"]
    if role not in {"owner", "human-evaluator"}:
        raise ContractError("attestation.role is invalid")
    if expected_role is not None and role != expected_role:
        raise ContractError(f"attestation.role must equal {expected_role}")
    actor = require_string(attestation["actor"], "attestation.actor")
    pull_request = pull_request_identity(evidence)
    if role == "human-evaluator" and actor != pull_request["human_evaluator_login"]:
        raise ContractError("attestation evaluator differs from sealed designation")
    if attestation["result"] not in {"PASS", "FAIL"}:
        raise ContractError("attestation.result must be PASS or FAIL")
    expected = {
        "stage": evidence["stage"],
        "repository": pull_request["repository"],
        "pull_request": pull_request["number"],
        "current_head": pull_request["head_commit"],
        "evidence_digest": evidence_identity(evidence),
        "publication_digest": publication["publication_digest"],
        "hosted_url": publication["hosted_url"],
    }
    for key, expected_value in expected.items():
        if attestation[key] != expected_value:
            raise ContractError(f"attestation.{key} differs from evidence publication")
    require_commit(attestation["current_head"], "attestation.current_head")
    sample_ids = [sample["sample_id"] for sample in evidence["samples"]]
    if attestation["reviewed_sample_ids"] != sample_ids:
        raise ContractError("attestation reviewed_sample_ids are incomplete")
    export = {
        "schema_version": REVIEW_EXPORT_SCHEMA,
        "workflow": WORKFLOW,
        "role": role,
        "evidence_digest": attestation["evidence_digest"],
        "repository": attestation["repository"],
        "pull_request": attestation["pull_request"],
        "head_commit": attestation["current_head"],
        "response": attestation["result"],
        "checklist": attestation["checklist"],
        "notes": attestation["notes"],
        "created_at_utc": attestation["review_exported_at_utc"],
        "review_export_digest": attestation["review_export_digest"],
    }
    validate_review_export(export, evidence)
    require_timestamp(attestation["recorded_at_utc"], "attestation.recorded_at_utc")
    digest = require_digest(
        attestation["attestation_digest"], "attestation.attestation_digest"
    )
    candidate = {key: attestation[key] for key in attestation if key != "attestation_digest"}
    if digest != digest_json(candidate):
        raise ContractError("attestation.attestation_digest does not match content")
    return attestation


def create_attestation(
    evidence: dict[str, Any],
    publication: dict[str, Any],
    http_report: dict[str, Any],
    review_export: dict[str, Any],
    actor: str,
) -> dict[str, Any]:
    validate_publication_bundle(publication, http_report, evidence)
    validate_review_export(review_export, evidence)
    role = review_export["role"]
    require_string(actor, "actor")
    sample_ids = [item["sample_id"] for item in review_export["checklist"]]
    pull_request = pull_request_identity(evidence)
    attestation = {
        "schema_version": ATTESTATION_SCHEMA,
        "workflow": WORKFLOW,
        "role": role,
        "actor": actor,
        "stage": evidence["stage"],
        "result": review_export["response"],
        "repository": pull_request["repository"],
        "pull_request": pull_request["number"],
        "current_head": pull_request["head_commit"],
        "evidence_digest": evidence_identity(evidence),
        "publication_digest": publication["publication_digest"],
        "hosted_url": publication["hosted_url"],
        "reviewed_sample_ids": sample_ids,
        "checklist": review_export["checklist"],
        "review_export_digest": review_export["review_export_digest"],
        "notes": review_export["notes"],
        "review_exported_at_utc": review_export["created_at_utc"],
        "recorded_at_utc": utc_now(),
    }
    attestation["attestation_digest"] = digest_json(attestation)
    return validate_attestation(attestation, evidence, publication, role)


def git_tree_digest(repository: str | Path, commit: str, task_root: str) -> str:
    require_commit(commit, "commit")
    require_string(task_root, "task_root")
    try:
        output = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "ls-tree",
                "-r",
                "--full-tree",
                "-z",
                commit,
                "--",
                task_root,
            ],
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContractError(f"cannot read git tree at {commit}") from error
    if not output:
        raise ContractError(f"task tree is empty at {commit}: {task_root}")
    return hashlib.sha256(output).hexdigest()


def git_is_ancestor(repository: str | Path, ancestor: str, descendant: str) -> bool:
    require_commit(ancestor, "ancestor")
    require_commit(descendant, "descendant")
    return (
        subprocess.run(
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
        ).returncode
        == 0
    )


def create_carry_forward(
    attestation: dict[str, Any],
    evidence: dict[str, Any],
    publication: dict[str, Any],
    repository: str | Path,
    current_head: str,
) -> dict[str, Any]:
    validate_attestation(attestation, evidence, publication)
    current_head = require_commit(current_head, "current_head")
    reviewed_head = attestation["current_head"]
    if reviewed_head == current_head:
        raise ContractError("carry-forward requires a descendant head")
    producing_commit = evidence["code"]["producing_commit"]
    if not git_is_ancestor(repository, producing_commit, reviewed_head):
        raise ContractError("reviewed head predates the producing commit")
    if not git_is_ancestor(repository, reviewed_head, current_head):
        raise ContractError("current head is not a descendant of reviewed head")
    expected_tree = evidence["code"]["relevant_tree_sha256"]
    for commit in (producing_commit, reviewed_head, current_head):
        if git_tree_digest(repository, commit, task_root_identity(evidence)) != expected_tree:
            raise ContractError("evidence-relevant task tree changed")
    proof = {
        "schema_version": CARRY_FORWARD_SCHEMA,
        "workflow": WORKFLOW,
        "role": attestation["role"],
        "actor": attestation["actor"],
        "result": attestation["result"],
        "repository": attestation["repository"],
        "pull_request": attestation["pull_request"],
        "reviewed_head": reviewed_head,
        "current_head": current_head,
        "attestation_digest": attestation["attestation_digest"],
        "evidence_digest": attestation["evidence_digest"],
        "publication_digest": attestation["publication_digest"],
        "relevant_tree_sha256": expected_tree,
        "content_equivalent": True,
        "reason": "same-pr-content-equivalent-descendant",
    }
    proof["carry_forward_digest"] = digest_json(proof)
    return validate_carry_forward(
        proof,
        attestation,
        evidence,
        publication,
        repository,
        current_head,
    )


def validate_carry_forward(
    value: Any,
    attestation: dict[str, Any],
    evidence: dict[str, Any],
    publication: dict[str, Any],
    repository: str | Path,
    current_head: str,
) -> dict[str, Any]:
    validate_attestation(attestation, evidence, publication)
    proof = require_keys(
        value,
        (
            "schema_version",
            "workflow",
            "role",
            "actor",
            "result",
            "repository",
            "pull_request",
            "reviewed_head",
            "current_head",
            "attestation_digest",
            "evidence_digest",
            "publication_digest",
            "relevant_tree_sha256",
            "content_equivalent",
            "reason",
            "carry_forward_digest",
        ),
        "carry_forward",
    )
    if proof["schema_version"] != CARRY_FORWARD_SCHEMA:
        raise ContractError("carry_forward.schema_version is invalid")
    if proof["workflow"] != WORKFLOW:
        raise ContractError("carry_forward.workflow is invalid")
    expected = {
        "role": attestation["role"],
        "actor": attestation["actor"],
        "result": attestation["result"],
        "repository": attestation["repository"],
        "pull_request": attestation["pull_request"],
        "reviewed_head": attestation["current_head"],
        "current_head": require_commit(current_head, "current_head"),
        "attestation_digest": attestation["attestation_digest"],
        "evidence_digest": evidence_identity(evidence),
        "publication_digest": publication["publication_digest"],
        "relevant_tree_sha256": evidence["code"]["relevant_tree_sha256"],
        "content_equivalent": True,
        "reason": "same-pr-content-equivalent-descendant",
    }
    for key, expected_value in expected.items():
        if proof[key] != expected_value:
            raise ContractError(f"carry_forward.{key} differs from bound records")
    if not git_is_ancestor(
        repository,
        evidence["code"]["producing_commit"],
        proof["reviewed_head"],
    ):
        raise ContractError("carry_forward reviewed head predates producing commit")
    if not git_is_ancestor(repository, proof["reviewed_head"], proof["current_head"]):
        raise ContractError("carry_forward current head is not a descendant")
    for commit in (
        evidence["code"]["producing_commit"],
        proof["reviewed_head"],
        proof["current_head"],
    ):
        if git_tree_digest(repository, commit, task_root_identity(evidence)) != proof[
            "relevant_tree_sha256"
        ]:
            raise ContractError("carry_forward task tree changed")
    digest = require_digest(
        proof["carry_forward_digest"], "carry_forward.carry_forward_digest"
    )
    candidate = {key: proof[key] for key in proof if key != "carry_forward_digest"}
    if digest != digest_json(candidate):
        raise ContractError("carry_forward.carry_forward_digest does not match content")
    return proof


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
        f"- Head: `{attestation['current_head']}`\n"
        f"- Evidence: `{attestation['evidence_digest']}`\n"
        f"- Publication: `{attestation['publication_digest']}`\n"
        f"- Hosted HTML: {attestation['hosted_url']}\n\n"
        "<!-- rv2v-human-attestation:start -->\n"
        "```json\n"
        f"{payload}\n"
        "```\n"
        "<!-- rv2v-human-attestation:end -->\n"
    )


def extract_attestations(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, str):
        return []
    records: list[dict[str, Any]] = []
    for payload in ATTESTATION_PATTERN.findall(body):
        try:
            value = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ContractError("GitHub attestation block contains invalid JSON") from error
        if not isinstance(value, dict):
            raise ContractError("GitHub attestation block must contain an object")
        records.append(value)
    return records


def _gh_api_json(endpoint: str, paginate: bool = False) -> Any:
    command = ["gh", "api", endpoint]
    if paginate:
        command.extend(("--paginate", "--slurp"))
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
        )
    except OSError as error:
        raise ContractError(f"unable to read GitHub records: {error}") from error
    except subprocess.CalledProcessError as error:
        stderr = error.stderr
        detail = (
            stderr.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes)
            else str(stderr or error)
        )
        raise ContractError(f"unable to read GitHub records: {detail.strip()}") from error
    if not isinstance(completed.stdout, bytes):
        raise ContractError("GitHub records response must be UTF-8 bytes")
    try:
        response = completed.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ContractError("GitHub records response is not valid UTF-8") from error
    try:
        value = json.loads(response)
    except json.JSONDecodeError as error:
        raise ContractError("GitHub records response is invalid JSON") from error
    if paginate:
        if not isinstance(value, list) or any(not isinstance(page, list) for page in value):
            raise ContractError("GitHub paginated response is invalid")
        return [item for page in value for item in page]
    return value


def fetch_github_records(evidence: dict[str, Any]) -> dict[str, Any]:
    validate_evidence(evidence)
    pull_request = evidence["pull_request"]
    prefix = f"repos/{pull_request['repository']}"
    number = pull_request["number"]
    live = _gh_api_json(f"{prefix}/pulls/{number}")
    comments = _gh_api_json(f"{prefix}/issues/{number}/comments", paginate=True)
    reviews = _gh_api_json(f"{prefix}/pulls/{number}/reviews", paginate=True)
    try:
        return {
            "state": live["state"].upper(),
            "isDraft": live["draft"],
            "headRefOid": live["head"]["sha"],
            "baseRefName": live["base"]["ref"],
            "headRefName": live["head"]["ref"],
            "author": live["user"]["login"],
            "reviewRequests": sorted(
                reviewer["login"] for reviewer in live["requested_reviewers"]
            ),
            "comments": [
                {
                    "id": item["id"],
                    "author": item["user"]["login"],
                    "created_at": item["created_at"],
                    "body": item.get("body") or "",
                }
                for item in comments
            ],
            "reviews": [
                {
                    "id": item["id"],
                    "author": item["user"]["login"],
                    "submitted_at": item["submitted_at"],
                    "body": item.get("body") or "",
                    "state": item["state"],
                    "commit_id": item["commit_id"],
                }
                for item in reviews
            ],
        }
    except (KeyError, TypeError) as error:
        raise ContractError("GitHub records response is missing required fields") from error


def validate_official_github_records(
    evidence: dict[str, Any],
    publication: dict[str, Any],
    github_records: Any,
    purpose: str,
    repository: str | Path | None = None,
) -> dict[str, Any]:
    validate_publication(publication, evidence)
    records = require_keys(
        github_records,
        (
            "state",
            "isDraft",
            "headRefOid",
            "baseRefName",
            "headRefName",
            "author",
            "reviewRequests",
            "comments",
            "reviews",
        ),
        "github_records",
    )
    if purpose not in {"owner", "evaluator", "final"}:
        raise ContractError("GitHub record purpose is invalid")
    projected_state = {
        key: records[key]
        for key in (
            "state",
            "isDraft",
            "headRefOid",
            "baseRefName",
            "headRefName",
            "reviewRequests",
        )
    }
    if purpose == "owner":
        validate_github_state(evidence, projected_state, "owner")
    else:
        if records["state"] != "OPEN" or records["isDraft"] is not False:
            raise ContractError("Evaluator record check requires an open Ready PR")
        expected_pr = pull_request_identity(evidence)
        if (
            records["baseRefName"] != expected_pr["base_branch"]
            or records["headRefName"] != expected_pr["head_branch"]
        ):
            raise ContractError("final GitHub PR identity differs from evidence")
        require_commit(records["headRefOid"], "github_records.headRefOid")
    current_head = records["headRefOid"]
    author = require_string(records["author"], "github_records.author")
    if not isinstance(records["comments"], list) or not isinstance(records["reviews"], list):
        raise ContractError("GitHub comments and reviews must be arrays")

    diagnostics: list[dict[str, Any]] = []
    owner_matches: list[
        tuple[datetime, int, dict[str, Any], dict[str, Any] | None]
    ] = []
    for index, comment in enumerate(records["comments"]):
        item = require_keys(
            comment,
            ("id", "author", "created_at", "body"),
            f"comments[{index}]",
        )
        record_id = require_integer(item["id"], f"comments[{index}].id", 1)
        try:
            attestations = extract_attestations(item["body"])
        except ContractError as error:
            diagnostics.append(
                {
                    "surface": "issue-comment",
                    "id": record_id,
                    "reason": str(error),
                }
            )
            continue
        for attestation in attestations:
            if attestation.get("role") != "owner":
                continue
            try:
                validate_attestation(attestation, evidence, publication, "owner")
                if item["author"] != author or attestation["actor"] != author:
                    raise ContractError(
                        "Owner attestation is not authored by the PR author"
                    )
                carry_forward = None
                if attestation["current_head"] != current_head:
                    if repository is None:
                        raise ContractError(
                            "Owner attestation is stale and no repository was supplied "
                            "for carry-forward"
                        )
                    carry_forward = create_carry_forward(
                        attestation,
                        evidence,
                        publication,
                        repository,
                        current_head,
                    )
                submitted_text = require_timestamp(
                    item["created_at"],
                    f"comments[{index}].created_at",
                )
                submitted = datetime.fromisoformat(
                    submitted_text.replace("Z", "+00:00")
                )
                owner_matches.append(
                    (submitted, record_id, attestation, carry_forward)
                )
            except ContractError as error:
                diagnostics.append(
                    {
                        "surface": "issue-comment",
                        "id": record_id,
                        "reason": str(error),
                    }
                )
    owner_matches.sort(key=lambda item: (item[0], item[1]))
    owner_record = owner_matches[-1] if owner_matches else None
    if owner_record is None:
        owner_diagnostics = [
            item for item in diagnostics if item["surface"] == "issue-comment"
        ]
        if owner_diagnostics:
            raise ContractError(owner_diagnostics[-1]["reason"])
        raise ContractError("exactly one current official Owner attestation is required")

    evaluator_matches: list[
        tuple[datetime, int, dict[str, Any], dict[str, Any] | None]
    ] = []
    if purpose in {"evaluator", "final"}:
        evaluator = pull_request_identity(evidence)["human_evaluator_login"]
        for index, review in enumerate(records["reviews"]):
            item = require_keys(
                review,
                (
                    "id",
                    "author",
                    "submitted_at",
                    "body",
                    "state",
                    "commit_id",
                ),
                f"reviews[{index}]",
            )
            record_id = require_integer(item["id"], f"reviews[{index}].id", 1)
            try:
                attestations = extract_attestations(item["body"])
            except ContractError as error:
                diagnostics.append(
                    {
                        "surface": "pull-request-review",
                        "id": record_id,
                        "reason": str(error),
                    }
                )
                continue
            for attestation in attestations:
                if attestation.get("role") != "human-evaluator":
                    continue
                try:
                    validate_attestation(
                        attestation,
                        evidence,
                        publication,
                        "human-evaluator",
                    )
                    expected_state = (
                        "APPROVED"
                        if attestation["result"] == "PASS"
                        else "CHANGES_REQUESTED"
                    )
                    carry_forward = None
                    if attestation["current_head"] != current_head:
                        if repository is None:
                            raise ContractError(
                                "Evaluator attestation is stale and no repository was "
                                "supplied for carry-forward"
                            )
                        carry_forward = create_carry_forward(
                            attestation,
                            evidence,
                            publication,
                            repository,
                            current_head,
                        )
                    if (
                        item["author"] != evaluator
                        or attestation["actor"] != evaluator
                        or item["commit_id"]
                        not in {attestation["current_head"], current_head}
                        or item["state"] != expected_state
                    ):
                        raise ContractError(
                            "Evaluator attestation formal review binding differs"
                        )
                    submitted_text = require_timestamp(
                        item["submitted_at"],
                        f"reviews[{index}].submitted_at",
                    )
                    submitted = datetime.fromisoformat(
                        submitted_text.replace("Z", "+00:00")
                    )
                    evaluator_matches.append(
                        (submitted, record_id, attestation, carry_forward)
                    )
                except ContractError as error:
                    diagnostics.append(
                        {
                            "surface": "pull-request-review",
                            "id": record_id,
                            "reason": str(error),
                        }
                    )
        evaluator_matches.sort(key=lambda item: (item[0], item[1]))
        evaluator_record = evaluator_matches[-1] if evaluator_matches else None
        if evaluator_record is not None and evaluator_record[0] < owner_record[0]:
            diagnostics.append(
                {
                    "surface": "pull-request-review",
                    "id": evaluator_record[1],
                    "reason": "Evaluator review predates current Owner attestation",
                }
            )
            evaluator_record = None
        if evaluator_record is None:
            evaluator_diagnostics = [
                item
                for item in diagnostics
                if item["surface"] == "pull-request-review"
            ]
            if evaluator_diagnostics:
                raise ContractError(evaluator_diagnostics[-1]["reason"])
            raise ContractError(
                "exactly one current official Human Evaluator attestation is required"
            )
    else:
        evaluator_record = None
    return {
        "schema": "rv2v-official-github-records/1",
        "purpose": purpose,
        "repository": pull_request_identity(evidence)["repository"],
        "pull_request": pull_request_identity(evidence)["number"],
        "reviewed_head_commit": pull_request_identity(evidence)["head_commit"],
        "head_commit": current_head,
        "owner_comment_id": owner_record[1],
        "owner_attestation_digest": owner_record[2]["attestation_digest"],
        "owner_carry_forward_digest": (
            owner_record[3]["carry_forward_digest"]
            if owner_record[3] is not None
            else None
        ),
        "evaluator_review_id": evaluator_record[1] if evaluator_record else None,
        "evaluator_attestation_digest": (
            evaluator_record[2]["attestation_digest"]
            if evaluator_record
            else None
        ),
        "evaluator_carry_forward_digest": (
            evaluator_record[3]["carry_forward_digest"]
            if evaluator_record and evaluator_record[3] is not None
            else None
        ),
        "invalid_records": diagnostics,
        "valid": True,
    }


def resource_records(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    validate_evidence(evidence)
    records: list[dict[str, Any]] = []
    for sample in evidence["samples"]:
        prediction_evidence = model_prediction_for_sample(sample)
        roles = ("input", "prediction", "target") if prediction_evidence else ("input", "target")
        for role in roles:
            media = (
                prediction_evidence["prediction"]
                if role == "prediction"
                else sample["media"][role]
            )
            records.append(
                {
                    "kind": role,
                    "sample_id": sample["sample_id"],
                    "path": (
                        prediction_evidence["artifact_path"]
                        if role == "prediction"
                        else f"{role}_video.mp4"
                    ),
                    "url": media["url"],
                    "bytes": media["bytes"],
                    "sha256": media["sha256"],
                }
            )
        for reference in sample["references"]:
            records.append(
                {
                    "kind": "reference",
                    "sample_id": sample["sample_id"],
                    "path": reference["path"],
                    "url": reference["url"],
                    "bytes": reference["bytes"],
                    "sha256": reference["sha256"],
                }
            )
    return records


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _reference_html(reference: dict[str, Any], sample_id: str, index: int) -> str:
    caption = (
        f'<span class="media-label">REFERENCE {index + 1:02d}</span>'
        f'<span>{_e(reference["path"])} · {_e(reference["mime_type"])} · '
        f'{reference["bytes"]:,} bytes</span>'
    )
    url = _e(reference["url"])
    if reference["presentation_kind"] == "image":
        body = (
            f'<img loading="lazy" src="{url}" alt="{_e(reference["path"])}" '
            'data-reference-kind="image">'
        )
    elif reference["presentation_kind"] == "video":
        media_id = f"{sample_id}:reference:{index}"
        body = (
            f'<video controls preload="metadata" src="{url}" '
            f'data-media-id="{_e(media_id)}" data-sample-id="{_e(sample_id)}" '
            'data-reference-kind="video"></video>'
        )
    else:
        body = (
            f'<a class="download-reference" href="{url}" rel="noopener noreferrer" '
            'data-reference-kind="download"><b>Open Reference file</b>'
            '<span>Download and inspect the declared non-visual asset.</span></a>'
        )
    return f'<figure class="reference"><figcaption>{caption}</figcaption>{body}</figure>'


def _compact_embodiment_reference_html(sample: dict[str, Any]) -> str | None:
    """Render one reviewer-facing cue for a fully validated embodiment package.

    The sealed evidence and hosted-resource inventory continue to bind every
    package object.  This presentation only replaces the long list of
    non-visual URDF dependencies, manifests, and license attachments when the
    sample carries an unambiguous canonical render and a PASS package check.
    """
    optional = sample.get("metadata", {}).get("optional", {})
    scope = optional.get("replacement_scope")
    embodiment_id = optional.get("embodiment_id")
    if scope not in {"hand-only", "hand-arm"}:
        return None
    if not isinstance(embodiment_id, str) or not embodiment_id.startswith(f"{scope}/"):
        return None

    references = sample.get("references", [])
    by_path = {item.get("path"): item for item in references}
    if len(by_path) != len(references):
        return None
    if not {"reference/robot.urdf", "reference/embodiment.json"}.issubset(by_path):
        return None
    canonical = [
        item
        for item in references
        if Path(str(item.get("path", ""))).parent.as_posix() == "reference"
        and Path(str(item.get("path", ""))).stem == "canonical_render"
        and item.get("presentation_kind") == "image"
    ]
    visual_references = [
        item
        for item in references
        if item.get("presentation_kind") in {"image", "video"}
    ]
    if len(canonical) != 1 or visual_references != canonical:
        return None
    package_check = next(
        (
            item
            for item in sample.get("automated_checks", [])
            if item.get("id") == "canonical-reference-bound-unit"
        ),
        None,
    )
    if package_check is None or package_check.get("status") != "PASS":
        return None

    scope_label = "Hand-only" if scope == "hand-only" else "Hand-Arm"
    canonical_url = _e(canonical[0]["url"])
    return f"""
<figure class="reference embodiment-reference">
  <figcaption><span class="media-label">TARGET EMBODIMENT</span><span>{_e(embodiment_id)}</span></figcaption>
  <img loading="lazy" src="{canonical_url}" alt="Canonical render for {_e(embodiment_id)}" data-reference-kind="image">
  <div class="embodiment-status">
    <span><b>Replacement scope</b>{_e(scope_label)}</span>
    <span class="package-pass"><b>Package status</b>✓ URDF package validated</span>
  </div>
</figure>"""


def _human_review_rows(
    sample_id: str,
    *,
    includes_prediction: bool = False,
    compact_embodiment_reference: bool = False,
) -> str:
    if compact_embodiment_reference:
        media_label = (
            "Completed Input, Model Prediction, Ground-truth Target, and the canonical embodiment cue; the complete URDF package passed automated validation"
            if includes_prediction
            else "Completed Input, Target, and the canonical embodiment cue; the complete URDF package passed automated validation"
        )
    else:
        media_label = (
            "Completed Input, Model Prediction, Ground-truth Target, and every Reference review"
            if includes_prediction
            else "Completed Input, Target, and every Reference review"
        )
    labels = {
        "complete_media_review": media_label,
        "prompt_task_semantics": "Prompt and task semantics agree with the media",
        "metadata_automated_agreement": "Metadata and automated results agree",
    }
    rows: list[str] = []
    for check_id in REVIEW_CHECKS:
        cells = []
        for role in ("owner", "human-evaluator"):
            cells.append(
                '<td class="human-cell"><input type="checkbox" '
                f'data-human-check data-review-role="{role}" '
                f'data-check-id="{check_id}" data-check-sample="{_e(sample_id)}" '
                f'aria-label="{_e(role)}: {_e(labels[check_id])}"></td>'
            )
        rows.append(
            f"<tr><th>{_e(labels[check_id])}</th>{''.join(cells)}</tr>"
        )
    return "".join(rows)


def _machine_result_rows(checks: list[dict[str, Any]]) -> str:
    return "".join(
        "<tr>"
        f"<td><code>{_e(check['id'])}</code></td>"
        f"<td><span class=\"status {check['status'].lower()}\">{_e(check['status'])}</span></td>"
        f"<td>{_e(check['summary'])}</td>"
        "</tr>"
        for check in checks
    )


def _coverage_rows(coverage: list[dict[str, Any]]) -> str:
    return "".join(
        "<tr>"
        f"<td>{_e(record['stratum'])}</td>"
        f"<td>{record['count']:,}</td>"
        f"<td><code>{_e(', '.join(record['sample_ids']))}</code></td>"
        "</tr>"
        for record in coverage
    )


def _not_applicable(value: Any) -> str:
    return "not applicable at Gate B" if value is None else str(value)


def _dataset_identity_display(value: Any) -> tuple[str, str | None]:
    if value is None:
        return "not applicable at Gate B", None
    if isinstance(value, dict) and value.get("kind") == "multi-source":
        source_ids = value.get("source_ids", [])
        return (
            "multi-source · " + ", ".join(str(item) for item in source_ids),
            f"{value.get('source_manifest_uri')} · {value.get('source_manifest_sha256')}",
        )
    return str(value), None


def render_html(evidence: dict[str, Any]) -> str:
    validate_evidence(evidence)
    evidence_digest = evidence_identity(evidence)
    is_v2 = evidence["schema_version"] == EVIDENCE_SCHEMA
    pr_identity = pull_request_identity(evidence)
    articles: list[str] = []
    media_by_sample: dict[str, list[str]] = {}
    start_media_by_sample: dict[str, list[str]] = {}
    pair_by_sample: dict[str, list[str]] = {}
    has_reference_videos_by_sample: dict[str, bool] = {}
    for index, sample in enumerate(evidence["samples"], start=1):
        sample_id = sample["sample_id"]
        prediction_evidence = model_prediction_for_sample(sample)
        reference_media = [
            f"{sample_id}:reference:{ref_index}"
            for ref_index, reference in enumerate(sample["references"])
            if reference["presentation_kind"] == "video"
        ]
        has_reference_videos_by_sample[sample_id] = bool(reference_media)
        input_id = f"{sample_id}:input"
        target_id = f"{sample_id}:target"
        prediction_id = f"{sample_id}:prediction" if prediction_evidence else None
        comparison_media = [input_id]
        if prediction_id:
            comparison_media.append(prediction_id)
        comparison_media.append(target_id)
        media_by_sample[sample_id] = review_media_ids(sample)
        pair_by_sample[sample_id] = comparison_media
        # Every video Reference is required review media. Start it together with
        # Input, Target, and any model prediction; synchronization remains
        # limited to the explicit comparison group below.
        start_media_by_sample[sample_id] = media_by_sample[sample_id]
        compact_reference = _compact_embodiment_reference_html(sample)
        if compact_reference is None:
            references = "".join(
                _reference_html(item, sample_id, ref_index)
                for ref_index, item in enumerate(sample["references"])
            )
            reference_title = "References"
            reference_badge = str(len(sample["references"]))
            reference_eyebrow = "CONDITIONING ASSETS"
        else:
            references = compact_reference
            reference_title = "Reference embodiment"
            reference_badge = "1 cue"
            reference_eyebrow = "CONDITIONING ASSET"
        cues = "".join(f"<li>{_e(item)}</li>" for item in sample["viewing_cues"])
        checks = "".join(
            f"<li><b>{_e(item['id'])}: PASS</b> — {_e(item['summary'])}</li>"
            for item in sample["automated_checks"]
        )
        input_media = sample["media"]["input"]
        target_media = sample["media"]["target"]
        if prediction_evidence:
            prediction_media = prediction_evidence["prediction"]
            model = prediction_evidence["model"]
            inference = prediction_evidence["inference"]
            evaluation = prediction_evidence["evaluation"]
            prediction_figure = f"""
    <figure class="prediction"><figcaption><span class="media-label">MODEL PREDICTION</span><span>{prediction_media['num_frames']} frames · {prediction_media['width']}×{prediction_media['height']} · {prediction_media['fps']} fps</span></figcaption><video controls playsinline preload="metadata" src="{_e(prediction_media['url'])}" data-media-id="{_e(prediction_id)}" data-sample-id="{_e(sample_id)}" data-role="prediction"></video></figure>"""
            prediction_provenance = f"""
    <aside class="prediction-proof"><b>Real target-blind inference</b>
      <span>{_e(model['name'])} · code <code>{_e(model['source_revision'])}</code> · checkpoint <code>{_e(model['checkpoint_revision'])}</code></span>
      <span>Run <code>{_e(inference['run_id'])}</code> · seed {inference['seed']} · {inference['model_num_frames']} frames at {inference['model_fps']} fps · {inference['sampling_steps']} steps</span>
      <span>Target was not mounted during inference. Target-only metrics were computed afterward: gap non-black {evaluation['gap_nonblack_fraction']:.3f}, PSNR {evaluation['gap_psnr_db']:.2f} dB, SSIM {evaluation['gap_ssim']:.4f}.</span>
    </aside>"""
            comparison_title = "Input / Model Prediction / Ground-truth Target"
            comparison_eyebrow = "EVALUATION COMPARISON"
            playback_pending = (
                ("Reference videos, " if reference_media else "")
                + "Input, Model Prediction, and Ground-truth Target are not completed."
            )
        else:
            prediction_figure = ""
            prediction_provenance = ""
            comparison_title = "Input / Target"
            comparison_eyebrow = "VIDEO PAIR"
            playback_pending = (
                ("Reference videos, " if reference_media else "")
                + "Input and Target are not completed."
            )
        strata = "".join(
            f'<span class="chip">{_e(item)}</span>' for item in sample["strata"]
        )
        source = sample.get("source") or sample["metadata"]["source"]
        articles.append(
            f"""
<article class="sample" data-sample="{_e(sample_id)}">
  <header class="sample-head">
    <div>
      <span class="eyebrow">SAMPLE {index:02d}</span>
      <h2>{_e(sample_id)}</h2>
      <div class="chips">{strata}</div>
    </div>
    <span class="completion" data-completion>Required media not completed</span>
  </header>
  <p class="selection"><b>Source:</b> {_e(source['dataset'])} · <code>{_e(source['sample_id'])}</code><br>
    <b>Selection:</b> {_e(sample['selection_reason'])}</p>
  <section class="media-section">
    <div class="section-heading"><div><span class="eyebrow">{_e(reference_eyebrow)}</span><h3>{_e(reference_title)}</h3></div><span class="count-badge">{_e(reference_badge)}</span></div>
    <div class="references">{references}</div>
  </section>
  <div class="playbar">
    <button class="primary" type="button" data-start-sample="{_e(sample_id)}">Start complete review</button>
    <button type="button" data-playback-exception>
      Video stalled — record partial playback
    </button>
    <span data-play-status>{_e(playback_pending)}</span>
  </div>
  <section class="media-section">
    <div class="section-heading"><div><span class="eyebrow">{_e(comparison_eyebrow)}</span><h3>{_e(comparison_title)}</h3></div></div>
    <div class="pair comparison">
    <figure><figcaption><span class="media-label">INPUT</span><span>{input_media['num_frames']} frames · {input_media['width']}×{input_media['height']} · {input_media['fps']} fps</span></figcaption><video controls playsinline preload="metadata" src="{_e(input_media['url'])}" data-media-id="{_e(input_id)}" data-sample-id="{_e(sample_id)}" data-role="input"></video></figure>
    {prediction_figure}
    <figure><figcaption><span class="media-label">GROUND-TRUTH TARGET</span><span>evaluator-only · {target_media['num_frames']} frames · {target_media['width']}×{target_media['height']} · {target_media['fps']} fps</span></figcaption><video controls playsinline preload="metadata" src="{_e(target_media['url'])}" data-media-id="{_e(target_id)}" data-sample-id="{_e(sample_id)}" data-role="target"></video></figure>
    </div>
    {prediction_provenance}
  </section>
  <section class="prompt"><span>EXACT PROMPT</span><p>{_e(sample['prompt'])}</p></section>
  <section class="cues"><b>Watch for</b><ol>{cues}</ol></section>
  <details><summary>Complete exact metadata.json</summary><pre>{_e(sample['metadata_text'])}</pre></details>
  <details><summary>Per-sample automated checks</summary><ul class="check-list">{checks}</ul></details>
  <section class="human-checklist">
    <div class="section-heading"><div><span class="eyebrow">HUMAN GATE</span><h3>Required human checks</h3></div></div>
    <p>Exactly three checks are required. The active reviewer can edit only their own column.
      Complete playback is the default; use the visible video-stalled control only when a
      required video cannot continue. The exported exception records every required video's
      observed position.</p>
    <div class="sample-check-actions">
      <button type="button" data-complete-sample="{_e(sample_id)}">
        ✓ Check all for this sample
      </button>
      <span data-sample-check-state>0 / {len(REVIEW_CHECKS)} checks complete</span>
    </div>
    <div class="table-wrap"><table><thead><tr><th>Question</th><th>Owner</th><th>Human Evaluator</th></tr></thead>
    <tbody>{_human_review_rows(sample_id, includes_prediction=bool(prediction_evidence), compact_embodiment_reference=compact_reference is not None)}</tbody></table></div>
  </section>
</article>"""
        )
    stage_label = "Gate B" if evidence["stage"] == "gate-b" else "Gate C"
    review_config = json.dumps(
        {
            "workflow": WORKFLOW,
            "evidenceDigest": evidence_digest,
            "repository": pr_identity["repository"],
            "pullRequest": pr_identity["number"],
            "headCommit": pr_identity["head_commit"],
            "sampleIds": [sample["sample_id"] for sample in evidence["samples"]],
            "mediaBySample": media_by_sample,
            "startMediaBySample": start_media_by_sample,
            "pairBySample": pair_by_sample,
            "hasReferenceVideosBySample": has_reference_videos_by_sample,
            "mode": evidence["presentation"]["playback_mode"],
            "hasModelPredictions": any(
                model_prediction_for_sample(sample) is not None
                for sample in evidence["samples"]
            ),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    review_script = r"""
(() => {
  "use strict";
  const config = __CONFIG__;
  const roles = ["owner", "human-evaluator"];
  const checkIds = [
    "complete_media_review",
    "prompt_task_semantics",
    "metadata_automated_agreement"
  ];
  let activeRole = "owner";
  let officialOwner = null;

  const emptyRole = () => ({played: {}, exceptions: {}, checks: {}, decision: null, notes: "", createdAt: null});
  const key = role => `rv2v-review:${config.evidenceDigest}:${role}`;
  function load(role) {
    try {
      const value = JSON.parse(localStorage.getItem(key(role)) || "null");
      return value && typeof value === "object" ? {...emptyRole(), ...value} : emptyRole();
    } catch (_) { return emptyRole(); }
  }
  const states = {owner: load("owner"), "human-evaluator": load("human-evaluator")};
  const cards = [...document.querySelectorAll("[data-sample]")];
  const uiKey = `rv2v-review-ui:${config.evidenceDigest}`;
  let uiState = {};
  try { uiState = JSON.parse(localStorage.getItem(uiKey) || "{}"); }
  catch (_) { uiState = {}; }
  const admitted = role => role === "owner" || Boolean(officialOwner);
  const save = role => localStorage.setItem(key(role), JSON.stringify(states[role]));
  const checkKey = (sampleId, checkId) => `${sampleId}:${checkId}`;
  const officialOwnerItem = sampleId => officialOwner?.checklist?.find(
    item => item.sample_id === sampleId
  );
  const checkValue = (role, sampleId, checkId) => role === "owner" && officialOwner
    ? officialOwnerItem(sampleId)?.checks?.[checkId] === true
    : states[role].checks[checkKey(sampleId, checkId)] === true;
  const playbackException = (role, sampleId) => {
    const value = role === "owner" && officialOwner
      ? officialOwnerItem(sampleId)?.playback_exception || null
      : states[role].exceptions?.[sampleId] || null;
    return validPlaybackException(value, sampleId) ? value : null;
  };
  const fullyPlayed = (role, sampleId) => role === "owner" && officialOwner
    ? checkValue(role, sampleId, "complete_media_review")
      && !playbackException(role, sampleId)
    : config.mediaBySample[sampleId].every(
      mediaId => states[role].played[mediaId] === true
    );
  const mediaComplete = (role, sampleId) =>
    fullyPlayed(role, sampleId) || Boolean(playbackException(role, sampleId));
  const checklist = role => config.sampleIds.map(sampleId => {
    const item = {
      sample_id: sampleId,
      checks: Object.fromEntries(checkIds.map(checkId => [
        checkId,
        checkValue(role, sampleId, checkId)
      ]))
    };
    const exception = playbackException(role, sampleId);
    if (exception) item.playback_exception = exception;
    return item;
  });
  const checklistComplete = role => checklist(role).every(item =>
    checkIds.every(checkId => item.checks[checkId] === true)
  );
  const roleLabel = role => role === "owner" ? "Owner" : "Human Evaluator";
  const validPlaybackTelemetry = value => {
    if (!value || typeof value !== "object" || Object.keys(value).length !== 4) {
      return false;
    }
    const {media_id, played_seconds, duration_seconds, played_percent} = value;
    return typeof media_id === "string" && media_id.length > 0
      && [played_seconds, duration_seconds, played_percent].every(
        number => typeof number === "number" && Number.isFinite(number)
      )
      && played_seconds >= 0
      && duration_seconds > 0
      && played_seconds <= duration_seconds
      && played_percent >= 0
      && played_percent <= 100
      && Math.abs(played_percent - played_seconds / duration_seconds * 100) <= .01;
  };
  const validPlaybackException = (value, sampleId) => Boolean(
    value && typeof value === "object"
      && Object.keys(value).length === 2
      && value.kind === "video-stalled"
      && Array.isArray(value.media)
      && value.media.length === config.mediaBySample[sampleId].length
      && value.media.every((telemetry, index) =>
        validPlaybackTelemetry(telemetry)
        && telemetry.media_id === config.mediaBySample[sampleId][index]
      )
  );
  const capturePlaybackException = card => {
    const sampleId = card.dataset.sample;
    const media = config.mediaBySample[sampleId].map(mediaId => {
      const video = card.querySelector(
        `[data-media-id="${CSS.escape(mediaId)}"]`
      );
      const duration = Number(video?.duration);
      const current = Number(video?.currentTime);
      if (!video || !Number.isFinite(duration) || duration <= 0
          || !Number.isFinite(current) || current < 0) {
        throw new Error(
          `Playback telemetry is unavailable for ${mediaId}; wait for video metadata.`
        );
      }
      const played = Math.min(current, duration);
      return {
        media_id: mediaId,
        played_seconds: played,
        duration_seconds: duration,
        played_percent: played / duration * 100
      };
    });
    return {kind: "video-stalled", media};
  };
  const formatPlaybackTelemetry = value =>
    `${value.media_id}: ${value.played_seconds.toFixed(2)}s / `+
    `${value.duration_seconds.toFixed(2)}s (${value.played_percent.toFixed(2)}%)`;

  const decisionPanel = document.getElementById("review-decision");
  const decisionToggle = document.getElementById("decision-toggle");
  function setDecisionCollapsed(collapsed) {
    uiState.decisionCollapsed = Boolean(collapsed);
    decisionPanel.classList.toggle("is-collapsed", uiState.decisionCollapsed);
    decisionToggle.setAttribute("aria-expanded", String(!uiState.decisionCollapsed));
    decisionToggle.setAttribute(
      "title",
      uiState.decisionCollapsed ? "Open decision panel" : "Collapse decision panel"
    );
    decisionToggle.setAttribute(
      "aria-label",
      uiState.decisionCollapsed ? "Open decision panel" : "Collapse decision panel"
    );
    decisionToggle.textContent = uiState.decisionCollapsed ? "✎" : "Collapse";
    try { localStorage.setItem(uiKey, JSON.stringify(uiState)); } catch (_) {}
  }

  const distanceFromViewport = element => {
    const rect = element.getBoundingClientRect();
    if (rect.bottom < 0) return -rect.bottom;
    if (rect.top > window.innerHeight) return rect.top - window.innerHeight;
    return Math.abs((rect.top + rect.bottom) / 2 - window.innerHeight / 2) / 1000;
  };
  function nearestIncomplete() {
    const status = document.getElementById("review-nav-status");
    if (!admitted(activeRole)) {
      status.textContent = `${roleLabel(activeRole)} review is currently locked.`;
      return null;
    }
    const candidates = [];
    cards.forEach((card, order) => {
      const sampleId = card.dataset.sample;
      if (!mediaComplete(activeRole, sampleId)) {
        candidates.push({
          element: card.querySelector(".playbar"),
          label: `${sampleId} complete playback`,
          order
        });
        return;
      }
      const box = checkIds.map(checkId => card.querySelector(
        `[data-human-check][data-review-role="${activeRole}"]`+
        `[data-check-id="${checkId}"]`
      )).find(candidate => candidate && !candidate.checked);
      if (box) candidates.push({
        element: box.closest("tr"),
        label: `${sampleId} · ${box.getAttribute("aria-label")}`,
        order
      });
    });
    if (!candidates.length) {
      status.textContent = `All required ${roleLabel(activeRole)} review items are complete.`;
      return null;
    }
    candidates.sort((left, right) =>
      distanceFromViewport(left.element) - distanceFromViewport(right.element)
      || left.order - right.order
    );
    const selected = candidates[0];
    selected.element.scrollIntoView({
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "center"
    });
    selected.element.setAttribute("tabindex", "-1");
    selected.element.focus({preventScroll: true});
    selected.element.classList.remove("review-focus");
    void selected.element.offsetWidth;
    selected.element.classList.add("review-focus");
    setTimeout(() => {
      selected.element.classList.remove("review-focus");
      selected.element.removeAttribute("tabindex");
    }, 1400);
    status.textContent = `Moved to nearest incomplete item: ${selected.label}.`;
    return selected.element;
  }

  function render() {
    let playedCount = 0;
    let playbackExceptionCount = 0;
    document.querySelectorAll("[data-sample]").forEach(card => {
      const sampleId = card.dataset.sample;
      const complete = mediaComplete(activeRole, sampleId);
      const exception = playbackException(activeRole, sampleId);
      const full = fullyPlayed(activeRole, sampleId);
      if (full) playedCount += 1;
      if (exception) playbackExceptionCount += 1;
      const badge = card.querySelector("[data-completion]");
      badge.textContent = full
        ? `${roleLabel(activeRole)} complete playback recorded`
        : exception
          ? `${roleLabel(activeRole)} video-stalled exception recorded`
          : `${roleLabel(activeRole)} has not completed required media`;
      badge.classList.toggle("done", full);
      badge.classList.toggle("exception", Boolean(exception));
      const referencePrefix = config.hasReferenceVideosBySample[sampleId]
        ? "Reference videos, "
        : "";
      card.querySelector("[data-play-status]").textContent = complete
        ? (exception
          ? "Partial playback telemetry is recorded for every required video."
          : config.hasModelPredictions
            ? `${referencePrefix}Input, Model Prediction, and Ground-truth Target completed.`
            : `${referencePrefix}Input and Target completed.`)
        : (config.hasModelPredictions
          ? `${referencePrefix}Input, Model Prediction, and Ground-truth Target are not completed.`
          : `${referencePrefix}Input and Target are not completed.`);
    });
    document.querySelectorAll("[data-human-check]").forEach(box => {
      const role = box.dataset.reviewRole;
      const sampleId = box.dataset.checkSample;
      const checkId = box.dataset.checkId;
      box.checked = checkValue(role, sampleId, checkId);
      const mediaBlocked = checkId === "complete_media_review" && !mediaComplete(role, sampleId);
      box.disabled = (role === "owner" && Boolean(officialOwner))
        || role !== activeRole || !admitted(role) || mediaBlocked;
    });
    document.querySelectorAll("[data-complete-sample]").forEach(button => {
      const sampleId = button.dataset.completeSample;
      const completed = checkIds.filter(checkId =>
        checkValue(activeRole, sampleId, checkId)
      ).length;
      const allComplete = completed === checkIds.length;
      const officialOwnerActive = activeRole === "owner" && Boolean(officialOwner);
      button.disabled = !admitted(activeRole)
        || officialOwnerActive
        || !mediaComplete(activeRole, sampleId)
        || allComplete;
      button.classList.toggle("done", allComplete);
      button.textContent = allComplete
        ? "✓ Sample checks complete"
        : "✓ Check all for this sample";
      button.parentElement.querySelector("[data-sample-check-state]").textContent =
        `${completed} / ${checkIds.length} checks complete`;
    });
    document.querySelectorAll("[data-playback-exception]").forEach(button => {
      const card = button.closest("[data-sample]");
      const sampleId = card.dataset.sample;
      const exception = playbackException(activeRole, sampleId);
      const officialOwnerActive = activeRole === "owner" && Boolean(officialOwner);
      button.disabled = !admitted(activeRole)
        || officialOwnerActive
        || fullyPlayed(activeRole, sampleId);
      button.textContent = exception
        ? "✓ Partial playback exception recorded"
        : "Video stalled — record partial playback";
    });
    document.querySelectorAll("[data-role-select]").forEach(button => {
      button.setAttribute("aria-pressed", String(button.dataset.roleSelect === activeRole));
      button.classList.toggle("active", button.dataset.roleSelect === activeRole);
    });
    const officialOwnerActive = activeRole === "owner" && Boolean(officialOwner);
    const state = officialOwnerActive
      ? {
          decision: officialOwner.result,
          notes: officialOwner.notes || "",
          createdAt: officialOwner.recorded_at_utc || officialOwner.review_exported_at_utc || null
        }
      : states[activeRole];
    const completedChecks = checklist(activeRole)
      .flatMap(item => Object.values(item.checks)).filter(Boolean).length;
    const canDecide = admitted(activeRole) && !officialOwnerActive
      && checklistComplete(activeRole);
    document.getElementById("pass").disabled = !canDecide;
    document.getElementById("fail").disabled = !canDecide;
    document.getElementById("export").disabled =
      officialOwnerActive || !state.decision
      || !checklistComplete(activeRole);
    document.getElementById("complete-count").textContent = playedCount;
    document.getElementById("playback-exception-count").textContent = playbackExceptionCount;
    document.getElementById("check-count").textContent = completedChecks;
    document.getElementById("pass").classList.toggle("selected", state.decision === "PASS");
    document.getElementById("fail").classList.toggle("selected", state.decision === "FAIL");
    document.getElementById("decision-state").textContent = state.decision
      ? `${state.decision} selected.`
      : "No decision selected.";
    document.getElementById("role-state").textContent = admitted(activeRole)
      ? `${roleLabel(activeRole)} · local draft`
      : "Human Evaluator is locked until an official Owner PASS is imported.";
  }

  function setRole(role) {
    if (!roles.includes(role)) throw new Error("invalid review role");
    if (!admitted(role)) {
      document.getElementById("role-state").textContent =
        "Human Evaluator is locked until an official Owner PASS is imported.";
      return {admitted: false, role: activeRole};
    }
    activeRole = role;
    render();
    return {admitted: true, role};
  }

  function importAttestation(record) {
    if (!record || record.schema_version !== "rv2v-human-attestation/1") throw new Error("invalid Owner attestation schema");
    const expected = {
      role: "owner",
      result: "PASS",
      repository: config.repository,
      pull_request: config.pullRequest,
      current_head: config.headCommit,
      evidence_digest: config.evidenceDigest
    };
    for (const [field, value] of Object.entries(expected)) {
      if (record[field] !== value) throw new Error(`Owner attestation ${field} differs`);
    }
    if (JSON.stringify(record.reviewed_sample_ids) !== JSON.stringify(config.sampleIds)) throw new Error("Owner sample order differs");
    if (!Array.isArray(record.checklist) || record.checklist.length !== config.sampleIds.length
        || !record.checklist.every((item, index) => {
          const allowedKeys = ["sample_id", "checks", "playback_exception"];
          return item.sample_id === config.sampleIds[index]
            && Object.keys(item).every(key => allowedKeys.includes(key))
            && checkIds.every(checkId => item.checks?.[checkId] === true)
            && (!("playback_exception" in item)
              || validPlaybackException(item.playback_exception, item.sample_id));
        })) throw new Error("Owner checklist is incomplete");
    officialOwner = record;
    render();
    return {imported: true, evidence_digest: config.evidenceDigest};
  }

  function state() {
    const officialOwnerActive = activeRole === "owner" && Boolean(officialOwner);
    const value = officialOwnerActive
      ? {
          decision: officialOwner.result,
          notes: officialOwner.notes || "",
          createdAt: officialOwner.recorded_at_utc || officialOwner.review_exported_at_utc || null
        }
      : states[activeRole];
    return {
      schema_version: "rv2v-browser-review-state/1",
      workflow: config.workflow,
      role: activeRole,
      evidence_digest: config.evidenceDigest,
      repository: config.repository,
      pull_request: config.pullRequest,
      head_commit: config.headCommit,
      playback_mode: config.mode,
      played_sample_count: config.sampleIds.filter(id => fullyPlayed(activeRole, id)).length,
      playback_exception_sample_count: config.sampleIds.filter(
        id => Boolean(playbackException(activeRole, id))
      ).length,
      playback_exception_sample_ids: config.sampleIds.filter(
        id => Boolean(playbackException(activeRole, id))
      ),
      checklist: checklist(activeRole),
      decision: value.decision,
      notes: officialOwnerActive ? (value.notes || "") : "",
      official_owner_pass: Boolean(officialOwner),
      export_ready: Boolean(value.decision)
        && checklistComplete(activeRole)
    };
  }

  function buildExport() {
    const current = state();
    if (!current.export_ready) throw new Error("review export is not ready");
    return {
      schema_version: "rv2v-review-export/1",
      workflow: config.workflow,
      role: activeRole,
      evidence_digest: config.evidenceDigest,
      repository: config.repository,
      pull_request: config.pullRequest,
      head_commit: config.headCommit,
      response: current.decision,
      checklist: current.checklist,
      notes: current.notes,
      created_at_utc: states[activeRole].createdAt
    };
  }

  let pairSyncing = false;
  const synchronizedVideos = video => {
    const pair = config.pairBySample[video.dataset.sampleId] || [];
    if (!pair.includes(video.dataset.mediaId)) return [];
    return pair.filter(id => id !== video.dataset.mediaId)
      .map(id => document.querySelector(`[data-media-id="${CSS.escape(id)}"]`))
      .filter(Boolean);
  };
  const synchronizePair = (video, action) => {
    if (config.mode !== "synchronized" || pairSyncing) return;
    const others = synchronizedVideos(video);
    if (!others.length) return;
    pairSyncing = true;
    try {
      others.forEach(other => {
        if (Number.isFinite(video.currentTime)
            && Math.abs((other.currentTime || 0) - video.currentTime) > .08) {
          other.currentTime = video.currentTime;
        }
        if (action === "play") other.play().catch(() => {});
        if (action === "pause" && !video.ended) other.pause();
      });
    } finally {
      pairSyncing = false;
    }
  };
  document.querySelectorAll("video[data-media-id]").forEach(video => {
    video.addEventListener("play", () => {
      video.dataset.playbackRole = activeRole;
      synchronizePair(video, "play");
    });
    video.addEventListener("pause", () => synchronizePair(video, "pause"));
    video.addEventListener("seeking", () => synchronizePair(video, "seek"));
    video.addEventListener("timeupdate", () => synchronizePair(video, "time"));
    video.addEventListener("ended", () => {
      const role = video.dataset.playbackRole || activeRole;
      if (role === "owner" && officialOwner) {
        render();
        return;
      }
      states[role].played[video.dataset.mediaId] = true;
      if (fullyPlayed(role, video.dataset.sampleId)) {
        delete states[role].exceptions[video.dataset.sampleId];
      }
      save(role);
      if (config.mode === "continuation") {
        const sequence = config.startMediaBySample[video.dataset.sampleId];
        const currentIndex = sequence.indexOf(video.dataset.mediaId);
        const nextId = currentIndex >= 0 ? sequence[currentIndex + 1] : null;
        if (nextId) document.querySelector(`[data-media-id="${CSS.escape(nextId)}"]`)?.play().catch(() => {});
      }
      render();
    });
  });
  document.querySelectorAll("[data-start-sample]").forEach(button => {
    button.addEventListener("click", () => {
      const media = config.startMediaBySample[button.dataset.startSample]
        .map(id => document.querySelector(`[data-media-id="${CSS.escape(id)}"]`));
      const selected = config.mode === "continuation" ? media.slice(0, 1) : media;
      selected.forEach(video => video?.play().catch(() => {}));
    });
  });
  document.querySelectorAll("[data-human-check]").forEach(box => {
    box.addEventListener("change", () => {
      const role = box.dataset.reviewRole;
      if (role === "owner" && officialOwner) {
        render();
        return;
      }
      states[role].checks[checkKey(box.dataset.checkSample, box.dataset.checkId)] = box.checked;
      save(role);
      render();
    });
  });
  document.querySelectorAll("[data-complete-sample]").forEach(button => {
    button.addEventListener("click", () => {
      const sampleId = button.dataset.completeSample;
      if (!admitted(activeRole) || (activeRole === "owner" && officialOwner)) return;
      if (!mediaComplete(activeRole, sampleId)) {
        throw new Error("Complete all required media before checking this sample.");
      }
      for (const checkId of checkIds) {
        states[activeRole].checks[checkKey(sampleId, checkId)] = true;
      }
      save(activeRole);
      render();
    });
  });
  document.querySelectorAll("[data-playback-exception]").forEach(button => {
    button.addEventListener("click", () => {
      const card = button.closest("[data-sample]");
      const sampleId = card.dataset.sample;
      if (!admitted(activeRole) || (activeRole === "owner" && officialOwner)
          || fullyPlayed(activeRole, sampleId)) return;
      let exception;
      try {
        exception = capturePlaybackException(card);
      } catch (error) {
        alert(error.message);
        return;
      }
      const message = [
        "Record a video-stalled exception for this sample?",
        ...exception.media.map(formatPlaybackTelemetry),
        "This telemetry will be included in the exported JSON and attestation."
      ].join("\n");
      if (!window.confirm(message)) return;
      states[activeRole].exceptions[sampleId] = exception;
      save(activeRole);
      render();
    });
  });
  document.querySelectorAll("[data-role-select]").forEach(button =>
    button.addEventListener("click", () => setRole(button.dataset.roleSelect))
  );
  decisionToggle.addEventListener("click", () => {
    setDecisionCollapsed(!decisionPanel.classList.contains("is-collapsed"));
  });
  document.getElementById("next-incomplete").addEventListener("click", nearestIncomplete);
  document.getElementById("import-attestation").addEventListener("change", async event => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      importAttestation(JSON.parse(await file.text()));
      document.getElementById("role-state").textContent =
        "Official Owner PASS imported; Human Evaluator is now available.";
    } catch (error) {
      document.getElementById("role-state").textContent = error.message;
      event.target.value = "";
    }
  });
  for (const decision of ["PASS", "FAIL"]) {
    document.getElementById(decision.toLowerCase()).addEventListener("click", () => {
      if (activeRole === "owner" && officialOwner) {
        throw new Error("official Owner decision is read-only");
      }
      if (!checklistComplete(activeRole)) throw new Error("checklist is incomplete");
      states[activeRole].decision = decision;
      states[activeRole].createdAt = new Date().toISOString();
      save(activeRole);
      render();
    });
  }
  document.getElementById("export").addEventListener("click", () => {
    const payload = JSON.stringify(buildExport(), null, 2) + "\n";
    const url = URL.createObjectURL(new Blob([payload], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = `rv2v-${activeRole}-${config.evidenceDigest}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  });
  window.rv2vReview = {setRole, nearestIncomplete, importAttestation, buildExport};
  window.rv2vReviewState = state;
  setDecisionCollapsed(Boolean(uiState.decisionCollapsed));
  render();
})();
""".replace("__CONFIG__", review_config)
    data = evidence["data"]
    task = evidence["task"]
    code = evidence["code"]
    automated_count = sum(
        len(sample["automated_checks"]) for sample in evidence["samples"]
    )
    if is_v2:
        scope_label = "Validation" if data["scope"] == "validation" else "Final"
        metrics_html = f"""
    <div class="metric"><b>{data['sample_count']:,}</b>{scope_label} data units</div>
    <div class="metric"><b>{data['core_object_count']:,}</b>core objects</div>
    <div class="metric"><b>{data['reference_object_count']:,}</b>Reference objects</div>
    <div class="metric"><b>{data['payload_object_count']:,}</b>total payload objects</div>
    <div class="metric"><b>{data['payload_bytes']:,}</b>payload bytes</div>
    <div class="metric"><b>{data['review_sample_count']:,}</b>review samples</div>
    <div class="metric"><b>{len(evidence['coverage']):,}</b>declared strata</div>"""
        full = code["full_generation"]
        run = evidence["generation_run"]
        dataset_identity_label, dataset_identity_detail = _dataset_identity_display(
            data["dataset_identity"]
        )
        dataset_identity_extra = (
            f"\n    <b>Source manifest</b><code>{_e(dataset_identity_detail)}</code>"
            if dataset_identity_detail is not None
            else ""
        )
        identity_html = f"""
    <b>Repository / PR</b><span>{_e(pr_identity['repository'])} · #{pr_identity['number']}</span>
    <b>Human Evaluator</b><code>{_e(pr_identity['human_evaluator_login'])}</code>
    <b>Exact PR head</b><code>{_e(pr_identity['head_commit'])}</code>
    <b>Producing commit</b><code>{_e(code['producing_commit'])}</code>
    <b>Full generation commit</b><code>{_e(_not_applicable(full['commit']))}</code>
    <b>Full task root</b><code>{_e(_not_applicable(full['task_root']))}</code>
    <b>Full tree</b><code>{_e(_not_applicable(full['tree_sha256']))}</code>
    <b>Pipeline</b><span>{_e(code['pipeline_name'])} · {_e(code['pipeline_version'])}</span>
    <b>Generation run ID</b><code>{_e(run['generation_run_id'])}</code>
    <b>Run manifest digest</b><code>{_e(run['manifest_digest'])}</code>
    <b>Canonical data identity</b><code>{_e(data['s3_prefix'])}</code>
    <b>Review evidence identity</b><code>{_e(data['review_s3_prefix'])}</code>
    <b>Dataset identity</b><code>{_e(dataset_identity_label)}</code>{dataset_identity_extra}
    <b>Evidence digest</b><code>{evidence_digest}</code>
    <b>Generated</b><code>{_e(evidence['generated_at_utc'])}</code>"""
        audit = evidence["audit"]
        machine_html = f"""
  <section class="contract-panel" id="machine-result">
    <span class="eyebrow">AUTOMATED AUDIT</span><h2>Machine result</h2>
    <div class="metrics compact-metrics">
      <div class="metric"><b>{audit['source_or_full_unit_count']:,}</b>{_e(audit['scope'])} scope</div>
      <div class="metric"><b>{audit['machine_audited_unit_count']:,}</b>machine audited</div>
      <div class="metric"><b>{audit['machine_passed_unit_count']:,}</b>machine PASS</div>
      <div class="metric"><b>{audit['machine_failed_unit_count']:,}</b>machine FAIL</div>
      <div class="metric"><b>{audit['formal_validation_unit_count']:,}</b>formal Validation</div>
      <div class="metric"><b>{audit['human_reviewed_unit_count']:,}</b>human reviewed</div>
    </div>
    <p>Audit report: <code>{_e(audit['report_uri'])}</code> · SHA-256 <code>{_e(audit['sha256'])}</code></p>
    <div class="table-wrap"><table><thead><tr><th>Check</th><th>Status</th><th>Summary</th></tr></thead>
      <tbody>{_machine_result_rows(evidence['automated_checks'])}</tbody></table></div>
  </section>"""
        coverage_html = f"""
  <section class="contract-panel" id="coverage">
    <span class="eyebrow">FORMAL VALIDATION SELECTION</span><h2>Coverage</h2>
    <p>{data['review_sample_count']:,} reviewed samples across {len(evidence['coverage']):,} declared strata. Every reviewed sample is bound below.</p>
    <p>Expected Full units: <b>{data['expected_full_units']['count']:,}</b> · {_e(data['expected_full_units']['derivation'])}</p>
    <div class="table-wrap"><table><thead><tr><th>Stratum</th><th>Count</th><th>Sample IDs</th></tr></thead>
      <tbody>{_coverage_rows(evidence['coverage'])}</tbody></table></div>
  </section>"""
    else:
        metrics_html = f"""
    <div class="metric"><b>{data['sample_count']:,}</b>{_e(data['scope'])} data units</div>
    <div class="metric"><b>{data['core_object_count']:,}</b>four-file core objects</div>
    <div class="metric"><b>{data['reference_object_count']:,}</b>Reference objects</div>
    <div class="metric"><b>{data['payload_object_count']:,}</b>total payload objects</div>
    <div class="metric"><b>{data['payload_bytes']:,}</b>payload bytes</div>"""
        identity_html = f"""
    <b>Repository / PR</b><span>{_e(pr_identity['repository'])} · #{pr_identity['number']}</span>
    <b>Human Evaluator</b><code>{_e(pr_identity['human_evaluator_login'])}</code>
    <b>Exact PR head</b><code>{_e(pr_identity['head_commit'])}</code>
    <b>Producing commit</b><code>{_e(code['producing_commit'])}</code>
    <b>Task root</b><code>{_e(code['task_root'])}</code>
    <b>Relevant tree</b><code>{_e(code['relevant_tree_sha256'])}</code>
    <b>Automated checks</b><span>{automated_count} / {automated_count} PASS</span>
    <b>Evidence digest</b><code>{evidence_digest}</code>"""
        machine_html = ""
        coverage_html = ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src https:; media-src https:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
  <title>{_e(task['id'])} · {stage_label} · RV2V Workflow {WORKFLOW_RELEASE_LABEL}</title>
  <style>
    :root{{--bg:#071019;--panel:#0e2030;--panel2:#132b3e;--line:#2d526d;--text:#edf8ff;--muted:#a8bdcc;--cyan:#62dcff;--green:#56e0a4;--amber:#ffd06b;--red:#ff7c83}}
    *{{box-sizing:border-box}}
    body{{margin:0;background:radial-gradient(circle at 12% 0,#174767 0,transparent 28%),var(--bg);color:var(--text);font:15px/1.55 Inter,ui-sans-serif,system-ui,sans-serif}}
    main,.top{{width:min(1440px,94vw);margin:auto}}
    .top{{padding:42px 0 18px}}
    h1{{font-size:clamp(38px,5vw,68px);line-height:1.02;margin:.15em 0;overflow-wrap:anywhere}}
    h2{{font-size:clamp(22px,2.4vw,34px);line-height:1.15;margin:.2em 0;overflow-wrap:anywhere}}
    h3{{font-size:18px;margin:.15em 0}}
    .eyebrow{{font:800 11px ui-monospace,monospace;letter-spacing:.13em;color:var(--cyan)}}
    .lede{{font-size:18px;max-width:1050px;color:#d7e6ef}}
    .notice{{padding:14px 16px;border:1px solid #84671e;background:#2b210c;border-radius:13px;color:#ffe5a6}}
    .metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}}
    .compact-metrics{{grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}}
    .metric,.identity{{border:1px solid var(--line);border-radius:14px;background:#091a28;padding:14px}}
    .metric b{{display:block;color:var(--cyan);font-size:25px;overflow-wrap:anywhere}}
    .identity{{display:grid;grid-template-columns:190px 1fr;gap:6px 12px}}
    code{{overflow-wrap:anywhere;color:#ccecff}}
    .role-panel{{margin:10px 0 22px;padding:16px;border:1px solid var(--line);border-radius:14px;background:#091a28}}
    .contract-panel{{margin:22px 0;padding:18px;border:1px solid var(--line);border-radius:14px;background:#091a28}}
    .status{{display:inline-block;padding:2px 8px;border-radius:999px;font:800 11px ui-monospace,monospace}}
    .status.pass{{color:var(--green);border:1px solid #287b5b;background:#092a20}}
    .status.fail{{color:var(--red);border:1px solid #87464a;background:#301318}}
    .role-controls{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}}
    button{{border:1px solid #477693;border-radius:9px;background:#123a54;color:var(--text);padding:9px 12px;font-family:inherit;font-size:14px;font-weight:700;cursor:pointer}}
    button:hover:not(:disabled){{background:#18506f}}
    button.primary{{background:#12617b;border-color:#45bfe7}}
    button.active{{outline:3px solid var(--cyan)}}
    button.selected{{outline:3px solid var(--green)}}
    button:disabled{{opacity:.35;cursor:not-allowed}}
    input[type=file]{{max-width:290px;color:var(--muted)}}
    .sample{{margin:28px 0;padding:20px;border:1px solid var(--line);border-radius:19px;background:linear-gradient(145deg,var(--panel2),#081622);box-shadow:0 18px 45px #0004}}
    .sample-head,.section-heading{{display:flex;justify-content:space-between;gap:18px;align-items:flex-start}}
    .chips{{margin-top:8px}}
    .chip{{display:inline-block;margin:0 6px 5px 0;padding:3px 8px;border:1px solid #3e6f8f;border-radius:999px;color:#c8e5f5;font:700 11px ui-monospace,monospace}}
    .completion{{color:var(--amber);font:700 12px ui-monospace,monospace;text-align:right}}
    .completion.done{{color:var(--green)}}
    .completion.exception{{color:var(--amber)}}
    .selection{{color:#d4e4ee}}
    .playbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px;margin:14px 0;background:#06131e;border-radius:11px}}
    .playbar [data-playback-exception]{{border-color:#a77922;background:#332308;color:#ffe0a2}}
    .playbar span{{color:var(--muted)}}
    .media-section{{margin:18px 0}}
    .count-badge{{min-width:32px;padding:4px 9px;text-align:center;border:1px solid #3e6f8f;border-radius:999px;color:var(--cyan);font-weight:800}}
    .references{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:10px}}
    .comparison{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin-top:10px}}
    .prediction{{border-color:#2ca978;box-shadow:0 0 0 1px #2ca97855}}
    .prediction-proof{{display:grid;gap:4px;margin-top:10px;padding:12px 14px;border:1px solid #287b5b;border-radius:11px;background:#092a20;color:#ccefe0}}
    .prediction-proof b{{color:var(--green)}}
    figure{{margin:0;overflow:hidden;border:1px solid var(--line);border-radius:12px;background:#02070b}}
    figcaption{{display:flex;justify-content:space-between;gap:10px;padding:9px 11px;color:var(--muted);overflow-wrap:anywhere}}
    .media-label{{color:var(--cyan);font:800 11px ui-monospace,monospace;letter-spacing:.08em;white-space:nowrap}}
    img,video{{display:block;width:100%;max-height:560px;object-fit:contain;background:#000}}
    .reference img{{height:auto;max-height:none}}
    .reference video{{height:260px}}
    .embodiment-status{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;padding:12px;background:#081824;color:var(--muted)}}
    .embodiment-status span{{display:grid;gap:2px}}
    .embodiment-status b{{color:#d7e6ef;font-size:12px}}
    .embodiment-status .package-pass{{color:var(--green)}}
    .download-reference{{display:flex;min-height:260px;flex-direction:column;justify-content:center;align-items:center;gap:8px;padding:24px;color:var(--cyan);text-align:center;text-decoration:none;background:linear-gradient(145deg,#0c2638,#06121d)}}
    .download-reference span{{max-width:260px;color:var(--muted)}}
    .prompt{{margin:16px 0;padding:15px;border-left:4px solid var(--cyan);background:#071824;font-size:18px}}
    .prompt span{{display:block;color:var(--cyan);font:800 11px ui-monospace,monospace;margin-bottom:5px}}
    .prompt p{{margin:0;white-space:pre-wrap}}
    .cues{{padding:12px 15px;background:#0a1a27;border-radius:10px}}
    details{{margin-top:12px;border:1px solid var(--line);border-radius:10px;padding:10px}}
    summary{{cursor:pointer;font-weight:700}}
    pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#03101a;padding:12px;border-radius:8px}}
    .check-list{{padding-left:22px}}
    .check-list b{{color:var(--green)}}
    .human-checklist{{margin-top:16px;padding:14px;border:1px solid var(--line);border-radius:12px;background:#071824}}
    .table-wrap{{overflow-x:auto}}
    table{{width:100%;border-collapse:collapse}}
    th,td{{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
    th{{color:var(--muted);font-size:12px}}
    .human-cell{{width:150px;text-align:center}}
    .human-cell input{{width:22px;height:22px;accent-color:var(--green)}}
    .sample-check-actions{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0}} .sample-check-actions span{{color:var(--muted);font:700 12px ui-monospace,monospace}} .sample-check-actions button.done{{border-color:#278c68;background:#123f32;color:var(--green)}}
    .decision{{position:sticky;bottom:12px;margin:35px 0;padding:17px;border:1px solid #4d7996;border-radius:16px;background:#071723ee;backdrop-filter:blur(12px);z-index:20;box-shadow:0 16px 42px #0008}} .decision-head{{display:flex;align-items:center;justify-content:space-between;gap:12px}} .decision-head h2{{margin:.15em 0}} .decision-controls{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}} .decision button.selected{{outline:3px solid var(--green)}}
    .decision.is-collapsed{{position:fixed;right:max(12px,env(safe-area-inset-right));bottom:calc(76px + env(safe-area-inset-bottom));width:54px;height:54px;margin:0;padding:0;border-radius:50%;z-index:1000}} .decision.is-collapsed .decision-body,.decision.is-collapsed h2{{display:none}} .decision.is-collapsed .decision-head{{width:100%;height:100%;display:block}} .decision.is-collapsed #decision-toggle{{width:100%;height:100%;padding:0;border:0;border-radius:50%;font-size:22px}}
    .next-incomplete{{position:fixed;right:max(12px,env(safe-area-inset-right));bottom:calc(12px + env(safe-area-inset-bottom));width:54px;height:54px;padding:0;border-radius:50%;z-index:1000;font-size:21px;box-shadow:0 10px 28px #0009}} .sr-only{{position:absolute!important;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}} .review-focus{{outline:4px solid var(--amber)!important;outline-offset:5px;animation:review-pulse 1.2s ease-out}} @keyframes review-pulse{{0%{{box-shadow:0 0 0 0 #ffd06baa}}100%{{box-shadow:0 0 0 18px transparent}}}}
    .footer-note{{margin:22px 0 70px;color:var(--muted);text-align:center}}
    @media(max-width:900px){{.metrics,.pair,.comparison{{grid-template-columns:1fr}}.identity{{grid-template-columns:1fr}}.sample-head{{display:block}}.completion{{display:block;margin-top:10px;text-align:left}}}}
  </style>
</head>
<body data-mode="{_e(evidence['presentation']['playback_mode'])}"
  data-evidence="{evidence_digest}" data-workflow="{WORKFLOW}"
  data-workflow-release="{WORKFLOW_RELEASE}">
<header class="top">
  <span class="eyebrow">OMNI-REASON · RV2V · WORKFLOW {WORKFLOW_RELEASE_LABEL} · {stage_label.upper()}</span>
  <h1>{_e(task['id'])}<br>{_e(task['name'])}</h1>
  <p class="lede">{_e(evidence['presentation']['task_summary'])}</p>
  <p class="notice"><b>{_e(evidence['presentation']['privacy_mode'])} review evidence.</b>
    {_e(evidence['presentation']['playback_mode'])} playback. Owner completes this page first;
    the Human Evaluator reviews the same immutable evidence after official Owner PASS.</p>
  <div class="metrics">
    {metrics_html}
  </div>
  <div class="identity">
    {identity_html}
  </div>
</header>
<main>
  <section class="role-panel">
    <span class="eyebrow">REVIEW SESSION</span>
    <h2>Reviewer role</h2>
    <p>Each role is stored separately in this browser. Human Evaluator controls remain locked
      until an official Owner PASS attestation is imported.</p>
    <div class="role-controls">
      <button type="button" data-role-select="owner">Owner</button>
      <button type="button" data-role-select="human-evaluator">Human Evaluator</button>
      <label>Import official Owner attestation <input type="file" id="import-attestation" accept="application/json"></label>
      <span id="role-state"></span>
    </div>
  </section>
  {machine_html}
  {coverage_html}
  {''.join(articles)}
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
        <span id="check-count">0</span> / {len(evidence['samples']) * len(REVIEW_CHECKS)}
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
  <p class="footer-note">RV2V Workflow {WORKFLOW_RELEASE_LABEL} · Reference-aware common human review</p>
</main>
<script>{review_script}</script>
</body>
</html>"""


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "resources"):
        command = subparsers.add_parser(name)
        command.add_argument("--evidence", required=True)
    aggregate = subparsers.add_parser("aggregate-coverage")
    aggregate.add_argument("--samples", required=True)
    aggregate.add_argument("--output", required=True)
    seal_run = subparsers.add_parser("seal-run-manifest")
    seal_run.add_argument("--manifest", required=True)
    seal_run.add_argument("--output", required=True)
    validate_run = subparsers.add_parser("validate-run-manifest")
    validate_run.add_argument("--manifest", required=True)
    seal_evidence_parser = subparsers.add_parser("seal-evidence")
    seal_evidence_parser.add_argument("--evidence", required=True)
    seal_evidence_parser.add_argument("--output", required=True)
    render = subparsers.add_parser("render-html")
    render.add_argument("--evidence", required=True)
    render.add_argument("--output", required=True)
    github_state = subparsers.add_parser("github-state")
    github_state.add_argument("--evidence", required=True)
    github_state.add_argument("--purpose", choices=("owner", "evaluator"), required=True)
    seal = subparsers.add_parser("seal-review-export")
    seal.add_argument("--evidence", required=True)
    seal.add_argument("--review-export", required=True)
    seal.add_argument("--output", required=True)
    validate_export = subparsers.add_parser("validate-review-export")
    validate_export.add_argument("--evidence", required=True)
    validate_export.add_argument("--review-export", required=True)
    verify_http = subparsers.add_parser("verify-http")
    verify_http.add_argument("--evidence", required=True)
    verify_http.add_argument("--html", required=True)
    verify_http.add_argument("--hosted-url", required=True)
    verify_http.add_argument("--output", required=True)
    verify_http.add_argument("--timeout", type=float, default=30.0)
    seal_publication_parser = subparsers.add_parser("seal-publication")
    seal_publication_parser.add_argument("--evidence", required=True)
    seal_publication_parser.add_argument("--html", required=True)
    seal_publication_parser.add_argument("--hosted-url", required=True)
    seal_publication_parser.add_argument("--http-report", required=True)
    seal_publication_parser.add_argument("--output", required=True)
    validate_publication_parser = subparsers.add_parser("validate-publication")
    validate_publication_parser.add_argument("--evidence", required=True)
    validate_publication_parser.add_argument("--html", required=True)
    validate_publication_parser.add_argument("--publication", required=True)
    validate_publication_parser.add_argument("--http-report", required=True)
    attest = subparsers.add_parser("create-attestation")
    attest.add_argument("--evidence", required=True)
    attest.add_argument("--publication", required=True)
    attest.add_argument("--http-report", required=True)
    attest.add_argument("--review-export", required=True)
    attest.add_argument("--actor", required=True)
    attest.add_argument("--output", required=True)
    validate_attest = subparsers.add_parser("validate-attestation")
    validate_attest.add_argument("--evidence", required=True)
    validate_attest.add_argument("--publication", required=True)
    validate_attest.add_argument("--http-report", required=True)
    validate_attest.add_argument("--attestation", required=True)
    carry = subparsers.add_parser("carry-forward")
    carry.add_argument("--evidence", required=True)
    carry.add_argument("--publication", required=True)
    carry.add_argument("--http-report", required=True)
    carry.add_argument("--attestation", required=True)
    carry.add_argument("--repository", required=True)
    carry.add_argument("--current-head", required=True)
    carry.add_argument("--output", required=True)
    validate_carry = subparsers.add_parser("validate-carry-forward")
    validate_carry.add_argument("--evidence", required=True)
    validate_carry.add_argument("--publication", required=True)
    validate_carry.add_argument("--http-report", required=True)
    validate_carry.add_argument("--attestation", required=True)
    validate_carry.add_argument("--carry-forward", required=True)
    validate_carry.add_argument("--repository", required=True)
    validate_carry.add_argument("--current-head", required=True)
    markdown = subparsers.add_parser("attestation-markdown")
    markdown.add_argument("--evidence", required=True)
    markdown.add_argument("--publication", required=True)
    markdown.add_argument("--http-report", required=True)
    markdown.add_argument("--attestation", required=True)
    markdown.add_argument("--output", required=True)
    github_records = subparsers.add_parser("github-records")
    github_records.add_argument("--evidence", required=True)
    github_records.add_argument("--publication", required=True)
    github_records.add_argument("--http-report", required=True)
    github_records.add_argument(
        "--purpose",
        choices=("owner", "evaluator", "final"),
        required=True,
    )
    github_records.add_argument(
        "--repository",
        default=".",
        help="Git repository used to prove descendant ancestry and task-tree equivalence",
    )
    args = parser.parse_args()
    if args.command == "aggregate-coverage":
        raw_samples = load_json(args.samples)
        samples = raw_samples.get("samples") if isinstance(raw_samples, dict) else raw_samples
        result = aggregate_coverage(samples)
        write_json(args.output, result)
        print(json.dumps({"schema": "rv2v-coverage-aggregation/1", "records": len(result), "output": args.output}, indent=2))
        return 0
    if args.command == "seal-run-manifest":
        manifest = seal_generation_run_manifest(load_json(args.manifest))
        write_json(args.output, manifest)
        print(json.dumps({"schema": GENERATION_RUN_SCHEMA, "generation_run_id": manifest["generation_run_id"], "manifest_digest": manifest["manifest_digest"]}, indent=2))
        return 0
    if args.command == "validate-run-manifest":
        manifest = validate_generation_run_manifest(load_json(args.manifest))
        print(json.dumps({"schema": GENERATION_RUN_SCHEMA, "generation_run_id": manifest["generation_run_id"], "manifest_digest": manifest["manifest_digest"], "valid": True}, indent=2))
        return 0
    if args.command == "seal-evidence":
        sealed = seal_evidence(load_json(args.evidence))
        write_json(args.output, sealed)
        print(json.dumps({"schema": EVIDENCE_SCHEMA, "evidence_digest": sealed["evidence_digest"], "valid": True}, indent=2))
        return 0
    evidence = load_json(args.evidence)
    if args.command == "validate":
        validate_evidence(evidence)
        result = {"schema": "rv2v-stage-validation/1", "evidence_schema": evidence["schema_version"], "evidence_digest": evidence_identity(evidence), "valid": True}
    elif args.command == "resources":
        records = resource_records(evidence)
        result = {"schema": "rv2v-resource-manifest/1", "records": records, "resources_sha256": digest_json(records)}
    elif args.command == "render-html":
        rendered = render_html(evidence)
        records = resource_records(evidence)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        result = {
            "schema": "rv2v-html-render/1",
            "output": str(output),
            "evidence_digest": evidence_identity(evidence),
            "html_bytes": len(rendered.encode("utf-8")),
            "html_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "resource_count": len(records),
            "resources_sha256": digest_json(records),
        }
    elif args.command == "github-state":
        result = validate_github_state(
            evidence,
            fetch_github_state(evidence),
            args.purpose,
        )
    elif args.command == "seal-review-export":
        result = seal_review_export(load_json(args.review_export), evidence)
        write_json(args.output, result)
    elif args.command == "validate-review-export":
        result = validate_review_export(load_json(args.review_export), evidence)
        result = {
            "schema": "rv2v-review-export-validation/1",
            "evidence_digest": result["evidence_digest"],
            "review_export_digest": result["review_export_digest"],
            "valid": True,
        }
    elif args.command == "verify-http":
        report = create_http_verification(
            evidence,
            args.html,
            args.hosted_url,
            args.timeout,
        )
        write_json(args.output, report)
        result = {
            "schema": "rv2v-http-verification-result/1",
            "verification_digest": report["verification_digest"],
            "resource_count": len(report["resources"]),
            "valid": True,
        }
    elif args.command == "seal-publication":
        publication = seal_publication(
            evidence,
            args.html,
            args.hosted_url,
            load_json(args.http_report),
        )
        write_json(args.output, publication)
        result = {
            "schema": "rv2v-publication-result/1",
            "publication_digest": publication["publication_digest"],
            "resource_count": publication["resource_count"],
            "valid": True,
        }
    elif args.command == "validate-publication":
        publication = load_json(args.publication)
        validate_publication_bundle(
            publication,
            load_json(args.http_report),
            evidence,
        )
        if file_identity(args.html) != {
            "bytes": publication["html_bytes"],
            "sha256": publication["html_sha256"],
        }:
            raise ContractError("local HTML differs from publication")
        result = {
            "schema": "rv2v-publication-validation/1",
            "publication_digest": publication["publication_digest"],
            "valid": True,
        }
    elif args.command == "create-attestation":
        attestation = create_attestation(
            evidence,
            load_json(args.publication),
            load_json(args.http_report),
            load_json(args.review_export),
            args.actor,
        )
        write_json(args.output, attestation)
        result = {
            "schema": "rv2v-attestation-result/1",
            "attestation_digest": attestation["attestation_digest"],
            "role": attestation["role"],
            "result": attestation["result"],
        }
    elif args.command == "validate-attestation":
        publication = load_json(args.publication)
        validate_publication_bundle(
            publication,
            load_json(args.http_report),
            evidence,
        )
        attestation = validate_attestation(
            load_json(args.attestation),
            evidence,
            publication,
        )
        result = {
            "schema": "rv2v-attestation-validation/1",
            "attestation_digest": attestation["attestation_digest"],
            "valid": True,
        }
    elif args.command == "carry-forward":
        publication = load_json(args.publication)
        validate_publication_bundle(
            publication,
            load_json(args.http_report),
            evidence,
        )
        proof = create_carry_forward(
            load_json(args.attestation),
            evidence,
            publication,
            args.repository,
            args.current_head,
        )
        write_json(args.output, proof)
        result = {
            "schema": "rv2v-carry-forward-result/1",
            "carry_forward_digest": proof["carry_forward_digest"],
            "valid": True,
        }
    elif args.command == "validate-carry-forward":
        publication = load_json(args.publication)
        validate_publication_bundle(
            publication,
            load_json(args.http_report),
            evidence,
        )
        proof = validate_carry_forward(
            load_json(args.carry_forward),
            load_json(args.attestation),
            evidence,
            publication,
            args.repository,
            args.current_head,
        )
        result = {
            "schema": "rv2v-carry-forward-validation/1",
            "carry_forward_digest": proof["carry_forward_digest"],
            "valid": True,
        }
    elif args.command == "attestation-markdown":
        publication = load_json(args.publication)
        validate_publication_bundle(
            publication,
            load_json(args.http_report),
            evidence,
        )
        attestation = validate_attestation(
            load_json(args.attestation),
            evidence,
            publication,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(attestation_markdown(attestation), encoding="utf-8")
        result = {
            "schema": "rv2v-attestation-markdown/1",
            "output": str(output),
            "attestation_digest": attestation["attestation_digest"],
        }
    else:
        publication = load_json(args.publication)
        validate_publication_bundle(
            publication,
            load_json(args.http_report),
            evidence,
        )
        result = validate_official_github_records(
            evidence,
            publication,
            fetch_github_records(evidence),
            args.purpose,
            args.repository,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
