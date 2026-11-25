#!/usr/bin/env python3
"""Seal complete local readback and deterministic reconstruction for Gate B."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from scripts.generate import validate_formal_selection_result  # noqa: E402
from scripts.run_identity import (  # noqa: E402
    AUDIT_SCHEMA,
    TASK_ROOT,
    canonical_bytes,
    git_tree_digest,
    load_registration,
    record_digest,
    sha256_file,
    validate_census,
    write_create_only,
)
from scripts.select_gate_b import validate_selection  # noqa: E402
from src.pipeline import config  # noqa: E402
from src.pipeline.contracts import validate_sample  # noqa: E402


PAYLOAD_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    config.REFERENCE_PATH,
)


def file_identity(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def validation_run_id(value: dict[str, Any]) -> str:
    identity = {
        "schema_version": value["schema_version"],
        "task": value["task"],
        "producing_commit": value["producing_commit"],
        "task_tree_sha256": value["task_tree_sha256"],
        "run_registration": value["run_registration"],
        "source_census": value["source_census"],
        "selection": value["selection"],
        "environment": value["environment"],
        "data": value["data"],
        "sample_payloads": [
            {"sample_id": sample["sample_id"], "files": sample["files"]}
            for sample in value["samples"]
        ],
    }
    return hashlib.sha256(canonical_bytes(identity)).hexdigest()


def check(identifier: str, summary: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": identifier,
        "status": "PASS",
        "summary": summary,
        "evidence": evidence,
    }


def ffmpeg_version() -> str:
    return subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()[0]


def validate_generation_report(
    value: dict[str, Any],
    *,
    registration: dict[str, Any],
    selection: dict[str, Any],
) -> None:
    if value.get("schema") != "task-391-rv2v-generation-result/1":
        raise ValueError("formal generation report schema differs")
    expected = {
        "task": config.TASK_ID,
        "pipeline_commit": registration["producing_commit"],
        "available_candidate_count": registration["census"]["available_candidate_count"],
        "selected_candidate_count": 8,
        "excluded_count": 0,
        "stage": "validation",
        "generation_run_id": registration["generation_run_id"],
        "intended_s3_prefix": registration["validation_prefix"],
        "gate_b_selection_sha256": selection["selection_sha256"],
        "gate_b_selection_file_sha256": registration["selection"]["file_sha256"],
        "gate_b_run_registration_sha256": registration["registration_sha256"],
    }
    for field, expected_value in expected.items():
        if value.get(field) != expected_value:
            raise ValueError(f"formal generation report {field} differs")
    if value.get("generated_count", 0) + value.get("skipped_valid_count", 0) != 8:
        raise ValueError("formal generation report does not account for eight samples")
    validate_formal_selection_result(value, selection)


def coverage_records(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    members: dict[str, list[str]] = {}
    for sample in samples:
        for stratum in sample["strata"]:
            members.setdefault(stratum, []).append(sample["sample_id"])
    return [
        {"stratum": name, "count": len(sample_ids), "sample_ids": sample_ids}
        for name, sample_ids in sorted(members.items())
    ]


def validate_audit(
    value: dict[str, Any], registration: dict[str, Any] | None = None
) -> None:
    required = {
        "schema_version",
        "status",
        "task",
        "producing_commit",
        "task_tree_sha256",
        "run_registration",
        "source_census",
        "selection",
        "environment",
        "data",
        "coverage",
        "samples",
        "automated_checks",
        "validation_run_id",
        "audit_sha256",
    }
    if set(value) != required or value.get("schema_version") != AUDIT_SCHEMA:
        raise ValueError("Validation audit fields or schema differ")
    if value.get("status") != "formal-validation" or value.get("task") != {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "rv2v",
        "work_type": "pipeline",
        "root": TASK_ROOT,
    }:
        raise ValueError("Validation audit state or Task identity differs")
    if registration is not None:
        expected_registration = {
            "generation_run_id": registration["generation_run_id"],
            "registration_sha256": registration["registration_sha256"],
            "validation_prefix": registration["validation_prefix"],
        }
        if value["run_registration"] != expected_registration:
            raise ValueError("Validation audit run registration differs")
        if value["producing_commit"] != registration["producing_commit"]:
            raise ValueError("Validation audit producing commit differs")
        if value["task_tree_sha256"] != registration["task_tree_sha256"]:
            raise ValueError("Validation audit Task tree differs")
    data = value.get("data")
    if not isinstance(data, dict) or data != {
        "sample_count": 8,
        "core_object_count": 32,
        "reference_object_count": 8,
        "payload_object_count": 40,
        "payload_bytes": data.get("payload_bytes"),
    }:
        raise ValueError("Validation audit object counts differ")
    if not isinstance(data["payload_bytes"], int) or data["payload_bytes"] <= 0:
        raise ValueError("Validation audit payload bytes are invalid")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != 8:
        raise ValueError("Validation audit must contain eight samples")
    sample_ids = [sample.get("sample_id") for sample in samples]
    if sample_ids != value["selection"].get("sample_ids") or len(set(sample_ids)) != 8:
        raise ValueError("Validation audit sample order differs from selection")
    if sum(
        item["bytes"] for sample in samples for item in sample["files"].values()
    ) != data["payload_bytes"]:
        raise ValueError("Validation audit payload bytes differ from sample files")
    expected_coverage = coverage_records(samples)
    if value.get("coverage") != expected_coverage:
        raise ValueError("Validation audit Coverage differs from samples")
    if value.get("validation_run_id") != validation_run_id(value):
        raise ValueError("Validation run identity differs")
    if value.get("audit_sha256") != record_digest(value, "audit_sha256"):
        raise ValueError("Validation audit digest differs")


def load_audit(path: Path, registration: dict[str, Any] | None = None) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    validate_audit(value, registration)
    return value


def _root_inventory(root: Path, expected_ids: list[str], label: str) -> None:
    if not root.is_dir():
        raise FileNotFoundError(root)
    entries = sorted(root.iterdir(), key=lambda path: path.name)
    if any(not path.is_dir() for path in entries):
        raise ValueError(f"{label} root contains a non-directory entry")
    if {path.name for path in entries} != set(expected_ids) or len(entries) != 8:
        raise ValueError(f"{label} sample inventory differs from selection")


def build_audit(
    *,
    census_path: Path,
    selection_path: Path,
    registration_path: Path,
    generation_report_path: Path,
    reconstruction_report_path: Path,
    validation_root: Path,
    reconstruction_root: Path,
    producing_commit: str,
) -> dict[str, Any]:
    census_payload = census_path.read_bytes()
    selection_payload = selection_path.read_bytes()
    census = json.loads(census_payload.decode("utf-8"))
    selection = json.loads(selection_payload.decode("utf-8"))
    validate_census(census)
    validate_selection(selection)
    registration = load_registration(
        registration_path,
        census_path=census_path,
        selection_path=selection_path,
        expected_commit=producing_commit,
        repository=REPOSITORY,
    )
    for path in (generation_report_path, reconstruction_report_path):
        validate_generation_report(
            json.loads(path.read_text(encoding="utf-8")),
            registration=registration,
            selection=selection,
        )

    expected_ids = registration["selection"]["sample_ids"]
    _root_inventory(validation_root, expected_ids, "Validation")
    _root_inventory(reconstruction_root, expected_ids, "reconstruction")
    selected_by_id = {
        f"{config.TASK_ID}_{config.TASK_NAME}_{int(item['candidate_ordinal']):09d}": item
        for item in selection["selected"]
    }
    samples: list[dict[str, Any]] = []
    payload_bytes = 0
    for sample_id in expected_ids:
        selected = selected_by_id[sample_id]
        directory = validation_root / sample_id
        reconstruction = reconstruction_root / sample_id
        expected_kwargs = {
            "expected_commit": producing_commit,
            "expected_prompt": selected["prompt"],
            "expected_sample_id": sample_id,
            "expected_selection_sha256": selection["selection_sha256"],
            "expected_generation_run_id": registration["generation_run_id"],
            "expected_run_registration_sha256": registration["registration_sha256"],
        }
        validation = validate_sample(directory, **expected_kwargs)
        reconstruction_validation = validate_sample(reconstruction, **expected_kwargs)
        files = {name: file_identity(directory / name) for name in PAYLOAD_FILES}
        reconstruction_files = {
            name: file_identity(reconstruction / name) for name in PAYLOAD_FILES
        }
        if files != reconstruction_files:
            raise ValueError(f"independent reconstruction differs: {sample_id}")
        payload_bytes += sum(item["bytes"] for item in files.values())
        metadata_text = (directory / "metadata.json").read_text(encoding="utf-8")
        metadata = json.loads(metadata_text)
        reconstruction_metadata = json.loads(
            (reconstruction / "metadata.json").read_text(encoding="utf-8")
        )
        source = {key: metadata["source"][key] for key in ("dataset", "sample_id", "uri")}
        distractor_count = len(selected["visible_distractor_ycb_ids"])
        strata = [
            f"target:{selected['target_visual_description']}",
            f"primary-camera:{selected['primary_camera_index']}",
            f"reference-camera:{selected['reference_camera_index']}",
            f"motion:{selected['motion_stratum']}",
            f"distractors:{distractor_count}",
        ]
        samples.append(
            {
                "candidate_ordinal": selected["candidate_ordinal"],
                "sample_id": sample_id,
                "sequence": selected["sequence"],
                "strata": strata,
                "selection_reason": (
                    "Frozen sequence-unique coverage member with target "
                    f"{selected['target_visual_description']}, primary camera "
                    f"{selected['primary_camera_index']}, complementary camera "
                    f"{selected['reference_camera_index']}, and "
                    f"{distractor_count} visible distractors."
                ),
                "source": source,
                "prompt": selected["prompt"],
                "metadata": metadata,
                "metadata_text": metadata_text,
                "files": files,
                "media": {
                    "input": validation["media"]["input"],
                    "target": validation["media"]["target"],
                    "reference": validation["media"]["reference"],
                },
                "automated_checks": [
                    check(
                        "five-part-rv2v-contract",
                        "Four core files and the declared alternate-view Reference passed exact validation.",
                        {"core_objects": 4, "reference_objects": 1, "payload_objects": 5},
                    ),
                    check(
                        "pre-action-language-grounding",
                        "Both context videos end before contact or committed reach and contain the named target plus shared distractors.",
                        {
                            "prompt": selected["prompt"],
                            "shared_distractors": selected["shared_visible_distractor_ycb_ids"],
                            "input_hand_visible_frames": selected["input_hand_visible_frames"],
                            "reference_hand_visible_frames": selected["reference_hand_visible_frames"],
                        },
                    ),
                    check(
                        "complementary-synchronized-reference",
                        "Reference uses the same 16 timestamps from a different qualified camera.",
                        {
                            "primary_camera_index": selected["primary_camera_index"],
                            "reference_camera_index": selected["reference_camera_index"],
                            "complementarity_score": selected["reference_complementarity_score"],
                        },
                    ),
                    check(
                        "byte-identical-independent-reconstruction",
                        "A second clean output root reproduced all five payload files byte-for-byte.",
                        {
                            "files": files,
                            "reconstruction_sample_fingerprint": reconstruction_metadata[
                                "identity"
                            ]["sample_fingerprint"],
                        },
                    ),
                ],
            }
        )

    tree = git_tree_digest(REPOSITORY, producing_commit)
    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA,
        "status": "formal-validation",
        "task": {
            "id": config.TASK_ID,
            "name": config.TASK_NAME,
            "modality": "rv2v",
            "work_type": "pipeline",
            "root": TASK_ROOT,
        },
        "producing_commit": producing_commit,
        "task_tree_sha256": tree,
        "run_registration": {
            "generation_run_id": registration["generation_run_id"],
            "registration_sha256": registration["registration_sha256"],
            "validation_prefix": registration["validation_prefix"],
        },
        "source_census": {
            **registration["census"],
            "eligible_sequence_count": census["eligible_sequence_count"],
            "exclusions_by_reason": census["exclusions_by_reason"],
            "machine_audited_unit_count": census["available_candidate_count"],
        },
        "selection": {
            **registration["selection"],
            "selection_policy_sha256": selection["selection_policy_sha256"],
        },
        "environment": {
            "python": sys.version.split()[0],
            "ffmpeg": ffmpeg_version(),
            "tools": {
                "numpy": np.__version__,
                "opencv": cv2.__version__,
                "pyyaml": yaml.__version__,
                "task391-pipeline": config.PIPELINE_VERSION,
            },
            "dependency_lock_sha256": registration["dependency_lock_sha256"],
        },
        "data": {
            "sample_count": len(samples),
            "core_object_count": len(samples) * 4,
            "reference_object_count": len(samples),
            "payload_object_count": len(samples) * 5,
            "payload_bytes": payload_bytes,
        },
        "coverage": coverage_records(samples),
        "samples": samples,
        "automated_checks": [
            check(
                "complete-subject-01-census",
                "All 800 subject-01 primary views were evaluated under the frozen Reference-aware policy.",
                {
                    "machine_audited_unit_count": census["available_candidate_count"],
                    "eligible_candidate_count": census["eligible_candidate_count"],
                    "excluded_candidate_count": census["excluded_candidate_count"],
                },
            ),
            check(
                "sequence-unique-formal-selection",
                "Eight frozen Validation samples use eight distinct physical grasp sequences.",
                {
                    "sample_ids": expected_ids,
                    "sequence_count": selection["sequence_count"],
                },
            ),
            check(
                "complete-local-readback-and-reconstruction",
                "All 40 payload files passed semantic validation and byte-identical reconstruction.",
                {"payload_object_count": 40, "payload_bytes": payload_bytes},
            ),
        ],
        "validation_run_id": "0" * 64,
        "audit_sha256": "0" * 64,
    }
    report["validation_run_id"] = validation_run_id(report)
    report["audit_sha256"] = record_digest(report, "audit_sha256")
    validate_audit(report, registration)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--run-registration", type=Path, required=True)
    parser.add_argument("--generation-report", type=Path, required=True)
    parser.add_argument("--reconstruction-report", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--reconstruction-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY)
    report = build_audit(
        census_path=args.census,
        selection_path=args.selection,
        registration_path=args.run_registration,
        generation_report_path=args.generation_report,
        reconstruction_report_path=args.reconstruction_report,
        validation_root=args.validation_root,
        reconstruction_root=args.reconstruction_root,
        producing_commit=commit,
    )
    payload = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    status = write_create_only(args.output, payload)
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "generation_run_id": report["run_registration"][
                    "generation_run_id"
                ],
                "validation_run_id": report["validation_run_id"],
                "sample_count": report["data"]["sample_count"],
                "payload_object_count": report["data"]["payload_object_count"],
                "audit_sha256": report["audit_sha256"],
                "output": str(args.output),
                "write_status": status,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
