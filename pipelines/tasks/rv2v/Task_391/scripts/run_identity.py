"""Canonical Task_391 Gate B execution identity and create-only records."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
TASK_ROOT = ROOT.relative_to(REPOSITORY).as_posix()
sys.path.insert(0, str(ROOT))

from src.pipeline import config
from scripts.select_gate_b import validate_selection


REGISTRATION_SCHEMA = "task-391-gate-b-run-registration/1"
AUDIT_SCHEMA = "task-391-rv2v-validation-audit/1"
RECEIPT_SCHEMA = "task-391-rv2v-s3-readback/1"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def record_digest(value: dict[str, Any], digest_field: str) -> str:
    return digest_json({key: item for key, item in value.items() if key != digest_field})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_digest(value: Any, field: str, *, length: int = 64) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase {length}-character digest")
    return value


def git_tree_digest(repository: Path, commit: str, task_root: str = TASK_ROOT) -> str:
    require_digest(commit, "commit", length=40)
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
    if not output:
        raise ValueError(f"Task tree is empty at {commit}: {task_root}")
    return hashlib.sha256(output).hexdigest()


def write_create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different record: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError(f"refusing to overwrite different record: {path}")
            return "verified-existing"
        return "written"
    finally:
        temporary.unlink(missing_ok=True)


def sample_id_for_ordinal(ordinal: int) -> str:
    return f"{config.TASK_ID}_{config.TASK_NAME}_{ordinal:09d}"


def validate_census(value: dict[str, Any]) -> None:
    if value.get("schema") != "task-391-reference-aware-candidate-census/1":
        raise ValueError("unexpected Task_391 census schema")
    if value.get("task") != config.TASK_ID:
        raise ValueError("census Task identity differs")
    if value.get("formal_candidate_count") != 8000:
        raise ValueError("census formal candidate count differs")
    available = value.get("available_candidate_count")
    eligible = value.get("eligible_candidate_count")
    excluded = value.get("excluded_candidate_count")
    if available != 800 or not all(isinstance(item, int) for item in (eligible, excluded)):
        raise ValueError("Gate B census must audit all 800 subject-01 views")
    if eligible < 8 or excluded < 0 or eligible + excluded != available:
        raise ValueError("census eligibility counts are inconsistent")
    records = value.get("eligible")
    if not isinstance(records, list) or len(records) != eligible:
        raise ValueError("census eligible inventory differs from its count")
    ordinals = [int(item["candidate_ordinal"]) for item in records]
    if ordinals != sorted(ordinals) or len(ordinals) != len(set(ordinals)):
        raise ValueError("census eligible records must use unique ordinal order")


def invocation_config(
    census: dict[str, Any],
    census_file_sha256: str,
    selection: dict[str, Any],
    selection_file_sha256: str,
) -> dict[str, Any]:
    return {
        "source": {
            "archive_uri": config.GATE_B_RAW_URI,
            "archive_version_id": config.GATE_B_RAW_VERSION_ID,
            "archive_bytes": config.GATE_B_RAW_BYTES,
            "archive_sha256": config.GATE_B_RAW_SHA256,
            "inventory_uri": config.GATE_B_SOURCE_INVENTORY_URI,
            "inventory_sha256": config.GATE_B_SOURCE_INVENTORY_SHA256,
        },
        "census": {
            "file_sha256": census_file_sha256,
            "formal_candidate_count": census["formal_candidate_count"],
            "available_candidate_count": census["available_candidate_count"],
            "eligible_candidate_count": census["eligible_candidate_count"],
            "excluded_candidate_count": census["excluded_candidate_count"],
        },
        "selection": {
            "file_sha256": selection_file_sha256,
            "logical_sha256": selection["selection_sha256"],
            "ordinals": selection["ordinals"],
            "sample_ids": [sample_id_for_ordinal(item) for item in selection["ordinals"]],
            "sequence_count": selection["sequence_count"],
        },
        "media": {
            "width": config.WIDTH,
            "height": config.HEIGHT,
            "fps": config.FPS,
            "input_frames": config.INPUT_FRAMES,
            "reference_frames": config.REFERENCE_FRAMES,
            "target_frames": config.TARGET_FRAMES,
            "reference_path": config.REFERENCE_PATH,
        },
        "eligibility_policy": {
            "minimum_target_pixels": config.MIN_TARGET_PIXELS,
            "minimum_distractor_pixels": config.MIN_DISTRACTOR_PIXELS,
            "minimum_distractors": config.MIN_DISTRACTORS,
            "minimum_hand_selection_area_gap_pixels": config.MIN_HAND_SELECTION_AREA_GAP_PIXELS,
            "minimum_hand_target_gap_pixels": config.MIN_HAND_TARGET_GAP_PIXELS,
            "maximum_target_proximity_advantage_pixels": config.MAX_TARGET_PROXIMITY_ADVANTAGE_PIXELS,
            "minimum_rgb_mean": config.MIN_RGB_MEAN,
            "maximum_rgb_mean": config.MAX_RGB_MEAN,
            "minimum_rgb_contrast": config.MIN_RGB_CONTRAST,
            "minimum_reference_complementarity": config.MIN_REFERENCE_COMPLEMENTARITY,
        },
        "destination_policy": "canonical-gate-b-prefix-from-generation-run-id",
        "resume_policy": "verify-complete-skip-partial-reject",
        "region": "us-east-2",
    }


def generation_arguments() -> list[str]:
    return [
        "--dataset-root",
        "/opt/task391/dex-ycb",
        "--output-root",
        "/opt/task391/formal-validation",
        "--census",
        "/opt/task391/census.json",
        "--selection-manifest",
        "/opt/task391/gate-b-selection.json",
        "--run-registration",
        "/opt/task391/gate-b-run-registration.json",
        "--stage",
        "validation",
        "--report",
        "/opt/task391/formal-generation.json",
    ]


def build_registration(
    *,
    census_payload: bytes,
    selection_payload: bytes,
    producing_commit: str,
    task_tree_sha256: str,
    dependency_lock_sha256: str,
) -> dict[str, Any]:
    require_digest(producing_commit, "producing_commit", length=40)
    require_digest(task_tree_sha256, "task_tree_sha256")
    require_digest(dependency_lock_sha256, "dependency_lock_sha256")
    census = json.loads(census_payload.decode("utf-8"))
    selection = json.loads(selection_payload.decode("utf-8"))
    validate_census(census)
    validate_selection(selection)
    census_file_sha256 = hashlib.sha256(census_payload).hexdigest()
    selection_file_sha256 = hashlib.sha256(selection_payload).hexdigest()
    if selection["census_sha256"] != census_file_sha256:
        raise ValueError("selection does not bind the exact census file")
    config_value = invocation_config(
        census, census_file_sha256, selection, selection_file_sha256
    )
    identity = {
        "code_commit": producing_commit,
        "task_tree_sha256": task_tree_sha256,
        "dependency_lock_sha256": dependency_lock_sha256,
        "container_image_digest": None,
        "source_inventory_sha256": config.GATE_B_SOURCE_INVENTORY_SHA256,
        "entrypoint": f"{TASK_ROOT}/scripts/generate.py",
        "arguments": generation_arguments(),
        "config_sha256": digest_json(config_value),
        "seed": None,
        "order": "frozen-gate-b-selection-order",
    }
    run_id = digest_json(identity)
    registration: dict[str, Any] = {
        "schema_version": REGISTRATION_SCHEMA,
        "task": {
            "id": config.TASK_ID,
            "name": config.TASK_NAME,
            "modality": "rv2v",
            "work_type": "pipeline",
            "root": TASK_ROOT,
        },
        "producing_commit": producing_commit,
        "task_tree_sha256": task_tree_sha256,
        "dependency_lock_sha256": dependency_lock_sha256,
        "source": config_value["source"],
        "census": config_value["census"],
        "selection": config_value["selection"],
        "generation_identity": identity,
        "invocation_config": config_value,
        "generation_run_id": run_id,
        "validation_prefix": f"{config.VALIDATION_PREFIX}/runs/{run_id}/gate-b/",
        "registration_sha256": "0" * 64,
    }
    registration["registration_sha256"] = record_digest(
        registration, "registration_sha256"
    )
    validate_registration(
        registration,
        census_payload=census_payload,
        selection_payload=selection_payload,
    )
    return registration


def validate_registration(
    value: dict[str, Any],
    *,
    census_payload: bytes | None = None,
    selection_payload: bytes | None = None,
    expected_commit: str | None = None,
    repository: Path | None = None,
) -> None:
    required = {
        "schema_version",
        "task",
        "producing_commit",
        "task_tree_sha256",
        "dependency_lock_sha256",
        "source",
        "census",
        "selection",
        "generation_identity",
        "invocation_config",
        "generation_run_id",
        "validation_prefix",
        "registration_sha256",
    }
    if set(value) != required or value.get("schema_version") != REGISTRATION_SCHEMA:
        raise ValueError("run registration fields or schema differ")
    if value["task"] != {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "rv2v",
        "work_type": "pipeline",
        "root": TASK_ROOT,
    }:
        raise ValueError("run registration Task identity differs")
    commit = require_digest(value["producing_commit"], "producing_commit", length=40)
    tree = require_digest(value["task_tree_sha256"], "task_tree_sha256")
    dependency = require_digest(
        value["dependency_lock_sha256"], "dependency_lock_sha256"
    )
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("run registration producing commit differs")
    if repository is not None and git_tree_digest(repository, commit) != tree:
        raise ValueError("run registration Task tree differs from Git")
    if value["source"] != {
        "archive_uri": config.GATE_B_RAW_URI,
        "archive_version_id": config.GATE_B_RAW_VERSION_ID,
        "archive_bytes": config.GATE_B_RAW_BYTES,
        "archive_sha256": config.GATE_B_RAW_SHA256,
        "inventory_uri": config.GATE_B_SOURCE_INVENTORY_URI,
        "inventory_sha256": config.GATE_B_SOURCE_INVENTORY_SHA256,
    }:
        raise ValueError("run registration source identity differs")
    identity = value["generation_identity"]
    expected_identity = {
        "code_commit": commit,
        "task_tree_sha256": tree,
        "dependency_lock_sha256": dependency,
        "container_image_digest": None,
        "source_inventory_sha256": config.GATE_B_SOURCE_INVENTORY_SHA256,
        "entrypoint": f"{TASK_ROOT}/scripts/generate.py",
        "arguments": generation_arguments(),
        "config_sha256": digest_json(value["invocation_config"]),
        "seed": None,
        "order": "frozen-gate-b-selection-order",
    }
    if identity != expected_identity:
        raise ValueError("run registration generation identity differs")
    run_id = require_digest(value["generation_run_id"], "generation_run_id")
    if run_id != digest_json(identity):
        raise ValueError("generation run ID differs from canonical identity")
    expected_prefix = f"{config.VALIDATION_PREFIX}/runs/{run_id}/gate-b/"
    if value["validation_prefix"] != expected_prefix:
        raise ValueError("run registration Validation prefix differs")
    if value["registration_sha256"] != record_digest(
        value, "registration_sha256"
    ):
        raise ValueError("run registration digest differs")
    if census_payload is not None:
        census = json.loads(census_payload.decode("utf-8"))
        validate_census(census)
        if value["census"] != {
            "file_sha256": hashlib.sha256(census_payload).hexdigest(),
            "formal_candidate_count": census["formal_candidate_count"],
            "available_candidate_count": census["available_candidate_count"],
            "eligible_candidate_count": census["eligible_candidate_count"],
            "excluded_candidate_count": census["excluded_candidate_count"],
        }:
            raise ValueError("run registration census binding differs")
    if selection_payload is not None:
        selection = json.loads(selection_payload.decode("utf-8"))
        validate_selection(selection)
        expected_selection = {
            "file_sha256": hashlib.sha256(selection_payload).hexdigest(),
            "logical_sha256": selection["selection_sha256"],
            "ordinals": selection["ordinals"],
            "sample_ids": [sample_id_for_ordinal(item) for item in selection["ordinals"]],
            "sequence_count": selection["sequence_count"],
        }
        if value["selection"] != expected_selection:
            raise ValueError("run registration selection binding differs")


def load_registration(
    registration_path: Path,
    *,
    census_path: Path | None = None,
    selection_path: Path | None = None,
    expected_commit: str | None = None,
    repository: Path | None = None,
) -> dict[str, Any]:
    value = json.loads(registration_path.read_text(encoding="utf-8"))
    validate_registration(
        value,
        census_payload=census_path.read_bytes() if census_path else None,
        selection_payload=selection_path.read_bytes() if selection_path else None,
        expected_commit=expected_commit,
        repository=repository,
    )
    return value
