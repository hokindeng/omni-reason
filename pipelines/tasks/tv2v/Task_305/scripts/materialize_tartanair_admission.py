#!/usr/bin/env python3
"""Materialize candidate admission records from one sealed Task305 population."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.population import validate_sealed_population
from src.pipeline.privacy_evidence import validate_privacy_human_review
from src.pipeline.publication_evidence import validate_publication_audit
from src.pipeline.source import (
    SOURCE_TARTANAIR,
    TARTANAIR_LICENSE,
    TARTANAIR_LICENSE_URL,
    TARTANAIR_SOURCE_URL,
    parse_tartanair_raw_receipt,
)

TASK_ROOT = PIPELINE_ROOT
REPOSITORY_ROOT = TASK_ROOT.parents[2]
OUTPUT_RELATIVE_ROOT = Path("eval/2026-09-11_tartanair-population-admission")


def json_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def require_external(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    repository = REPOSITORY_ROOT.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError(f"{label} must stay outside the Git repository")
    return resolved


def require_output_root(path: Path) -> Path:
    expected = (TASK_ROOT / OUTPUT_RELATIVE_ROOT).resolve()
    if path.resolve() != expected:
        raise ValueError(
            f"output_root is frozen at {OUTPUT_RELATIVE_ROOT.as_posix()}"
        )
    return expected


def write_new_or_same(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing to write through a symlink: {path}")
    try:
        with path.open("xb") as handle:
            handle.write(payload)
        return "created"
    except FileExistsError:
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different evidence: {path}")
        return "verified-existing"


def reference(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    if TASK_ROOT.resolve() not in resolved.parents:
        raise ValueError("admission evidence path must stay inside the Task directory")
    return {
        "record_path": resolved.relative_to(TASK_ROOT.resolve()).as_posix(),
        "record_sha256": sha256_bytes(path.read_bytes()),
    }


def candidate_path(root: Path, category: str, logical_id: str) -> Path:
    environment, difficulty, trajectory, camera = logical_id.split("/")
    return (
        root
        / category
        / environment
        / difficulty
        / trajectory
        / f"{camera}.{category.rstrip('s')}.json"
    )


def raw_receipt_path(root: Path, official_path: str) -> Path:
    relative = Path(official_path)
    return (
        root
        / "raw_receipts"
        / relative.parent
        / (relative.name + ".raw-receipt.json")
    )


def build_privacy(
    candidate: dict[str, Any],
    *,
    population_sha256: str,
    human_review_reference: dict[str, str] | None,
    engineering_audit_reference: dict[str, str] | None = None,
) -> dict[str, Any]:
    content = candidate["content"]
    screen = candidate["privacy_technical_screen"]
    candidate_box_count = (
        screen["face_candidate_box_count"]
        + screen["plate_candidate_box_count"]
    )
    if (
        screen["frames_screened"] != content["window_frame_count"]
        or candidate["privacy_candidate_box_count"] != candidate_box_count
    ):
        raise ValueError("privacy screen does not cover the frozen candidate window")
    if (
        not isinstance(population_sha256, str)
        or len(population_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in population_sha256
        )
    ):
        raise ValueError("privacy evidence requires the sealed population digest")
    if engineering_audit_reference is not None:
        if human_review_reference is not None:
            raise ValueError("engineering audit cannot claim a human review")
    elif candidate_box_count and human_review_reference is None:
        raise ValueError(
            "privacy candidates require a bound human disposition before PASS"
        )
    if not candidate_box_count and human_review_reference is not None:
        raise ValueError("zero-candidate privacy evidence cannot claim human review")
    return {
        "schema_version": ("task305-tartanair-privacy/3" if engineering_audit_reference is not None else "task305-tartanair-privacy/2"),
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "logical_id": candidate["logical_id"],
        "archive_sha256": candidate["archive_sha256"],
        "archive_version_id": candidate["archive_version_id"],
        "selected_frame_paths_sha256": content["selected_frame_paths_sha256"],
        "selected_frame_content_sha256": content["selected_frame_content_sha256"],
        "frames_screened": screen["frames_screened"],
        "technical_candidate_box_count": candidate_box_count,
        "population_sha256": population_sha256,
        **({"engineering_audit": engineering_audit_reference} if engineering_audit_reference is not None else {"human_review": human_review_reference}),
        "status": "PASS",
    }


def build_attribution(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "task305-tartanair-attribution/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "logical_id": candidate["logical_id"],
        "archive_sha256": candidate["archive_sha256"],
        "source_url": TARTANAIR_SOURCE_URL,
        "license": TARTANAIR_LICENSE,
        "license_url": TARTANAIR_LICENSE_URL,
        "modification_notice": (
            "Task 305 derives the Target from the selected TartanAir RGB frames "
            "by adding only a deterministic 128x128 trajectory mini-map; the "
            "Input is encoded without crop or resize."
        ),
        "no_endorsement_notice": (
            "No endorsement by TartanAir, CMU AirLab, or source contributors "
            "is claimed."
        ),
        "metadata_conflict_disclosed": True,
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-census", type=Path, required=True)
    parser.add_argument("--privacy-human-review", type=Path)
    parser.add_argument("--publication-audit", type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=TASK_ROOT / OUTPUT_RELATIVE_ROOT,
    )
    args = parser.parse_args()
    population_path = require_external(
        args.population_census, label="population_census"
    )
    output_root = require_output_root(args.output_root)
    population_payload = population_path.read_bytes()
    population = validate_sealed_population(
        json.loads(population_payload.decode("utf-8"))
    )
    has_privacy_candidates = any(
        candidate["privacy_candidate_box_count"] > 0
        for candidate in population["candidates"]
    )
    human_review_payload: bytes | None = None
    engineering_reference = None
    if args.publication_audit is not None:
        if args.privacy_human_review is not None:
            raise ValueError("use one disposition record, not both")
        audit_path = args.publication_audit.resolve()
        validate_publication_audit(json.loads(audit_path.read_text()), population=population)
        engineering_reference = reference(audit_path)
    if has_privacy_candidates and engineering_reference is None:
        if args.privacy_human_review is None:
            raise ValueError(
                "sealed population privacy candidates require --privacy-human-review"
            )
        human_review_path = require_external(
            args.privacy_human_review,
            label="privacy_human_review",
        )
        if human_review_path.is_symlink() or not human_review_path.is_file():
            raise ValueError("privacy_human_review must be a regular file")
        human_review_payload = human_review_path.read_bytes()
        validate_privacy_human_review(
            json.loads(human_review_payload.decode("utf-8")),
            population=population,
        )
    elif args.privacy_human_review is not None:
        raise ValueError(
            "privacy_human_review was supplied but no candidate requires it"
        )
    raw_references: dict[str, dict[str, str]] = {}
    created = 0
    verified_existing = 0
    human_review_reference: dict[str, str] | None = None
    if human_review_payload is not None:
        human_review_destination = (
            output_root / "2026-09-11_tartanair-privacy-human-review.json"
        )
        disposition = write_new_or_same(
            human_review_destination, human_review_payload
        )
        created += disposition == "created"
        verified_existing += disposition == "verified-existing"
        human_review_reference = reference(human_review_destination)
    for archive in population["archives"]:
        source_path = Path(archive["raw_receipt_path"])
        if source_path.is_symlink() or not source_path.is_file():
            raise ValueError("population Raw receipt is absent or unsafe")
        payload = source_path.read_bytes()
        receipt = parse_tartanair_raw_receipt(json.loads(payload))
        if (
            sha256_bytes(payload) != archive["raw_receipt_sha256"]
            or receipt["archive"]["official_path"] != archive["official_path"]
            or receipt["archive"]["version_id"] != archive["version_id"]
            or receipt["archive"]["bytes"] != archive["bytes"]
            or receipt["archive"]["sha256"] != archive["sha256"]
        ):
            raise ValueError("population Raw receipt binding has drifted")
        destination = raw_receipt_path(output_root, archive["official_path"])
        disposition = write_new_or_same(destination, payload)
        created += disposition == "created"
        verified_existing += disposition == "verified-existing"
        raw_references[archive["official_path"]] = reference(destination)

    admission_rows: list[dict[str, Any]] = []
    for candidate in population["candidates"]:
        privacy_path = candidate_path(
            output_root, "privacy", candidate["logical_id"]
        )
        attribution_path = candidate_path(
            output_root, "attribution", candidate["logical_id"]
        )
        for destination, value in (
            (
                privacy_path,
                build_privacy(
                    candidate,
                    population_sha256=population["population_sha256"],
                    engineering_audit_reference=engineering_reference,
                    human_review_reference=(
                        human_review_reference
                        if candidate["privacy_candidate_box_count"] > 0
                        else None
                    ),
                ),
            ),
            (attribution_path, build_attribution(candidate)),
        ):
            disposition = write_new_or_same(destination, json_bytes(value))
            created += disposition == "created"
            verified_existing += disposition == "verified-existing"
        admission_rows.append(
            {
                "logical_id": candidate["logical_id"],
                "raw_receipt": raw_references[
                    candidate["archive_official_path"]
                ],
                "privacy": reference(privacy_path),
                "attribution": reference(attribution_path),
            }
        )

    population_receipt = {
        "schema_version": "task305-tartanair-population-receipt/2",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "manifest_sha256": population["manifest_sha256"],
        "population_sha256": population["population_sha256"],
        "population_census_file_sha256": sha256_bytes(population_payload),
        "archive_count": population["archive_count"],
        "eligible_count": population["eligible_count"],
        "excluded_count": population["excluded_count"],
        "detector_sha256": population["detector_sha256"],
        "gate_b_cohort": population["gate_b_cohort"],
        "privacy_human_review": human_review_reference,
        "engineering_publication_audit": engineering_reference,
        "status": "PASS",
    }
    population_receipt_path = output_root / "2026-09-11_population-receipt.json"
    disposition = write_new_or_same(
        population_receipt_path, json_bytes(population_receipt)
    )
    created += disposition == "created"
    verified_existing += disposition == "verified-existing"

    admission_manifest = {
        "schema_version": "task305-tartanair-admission-manifest/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "candidates": admission_rows,
    }
    manifest_path = output_root / "2026-09-11_tartanair-admission-manifest.json"
    disposition = write_new_or_same(
        manifest_path, json_bytes(admission_manifest)
    )
    created += disposition == "created"
    verified_existing += disposition == "verified-existing"
    print(
        json.dumps(
            {
                "status": "PASS",
                "archive_count": len(raw_references),
                "candidate_count": len(admission_rows),
                "created_file_count": created,
                "verified_existing_file_count": verified_existing,
                "population_receipt": reference(population_receipt_path),
                "admission_manifest": reference(manifest_path),
                "external_service_mutations": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        KeyError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
