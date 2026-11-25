#!/usr/bin/env python3
"""Validate Raw evidence and seal the complete Task305 TartanAir population."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.population import select_gate_b_cohort, validate_sealed_population
from src.pipeline.privacy_evidence import validate_privacy_rescan
from src.pipeline.source import (
    MIXED_CONTENT_KEYS,
    SOURCE_TARTANAIR,
    TARTANAIR_MANIFEST_SHA256,
    canonical_json,
    mixed_candidate_sort_key,
    parse_tartanair_raw_receipt,
)
from src.pipeline.tartanair_remote import (
    CENSUS_SCHEMA,
    ManifestArchive,
    parse_pinned_lcam_front_manifest,
)

POPULATION_SCHEMA = "task305-tartanair-population-census/1"
TRANSFER_SCHEMA = "task305-tartanair-raw-transfer-evidence/1"
CLEANUP_SCHEMA = "task305-tartanair-temporary-cleanup/1"

def outside_repository(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    repository = PIPELINE_ROOT.parents[2].resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError(f"{label} must stay outside the Git repository")
    return resolved


def json_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def evidence_path(root: Path, category: str, archive: ManifestArchive) -> Path:
    suffix = {
        "receipts": ".raw-receipt.json",
        "transfers": ".transfer-evidence.json",
        "cleanup": ".cleanup.json",
        "privacy": ".privacy-rescan.json",
    }[category]
    relative = Path(archive.official_path)
    return root / category / relative.parent / (relative.name + suffix)


def load_object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"evidence path must be a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"evidence must contain a JSON object: {path}")
    return value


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
            raise FileExistsError(f"refusing to overwrite a different census: {path}")
        return "verified-existing"


def candidate_content(row: dict[str, Any]) -> dict[str, Any]:
    content = {key: row[key] for key in MIXED_CONTENT_KEYS}
    if list(content) != MIXED_CONTENT_KEYS:
        raise AssertionError("candidate content ordering drifted")
    return content


def validate_archive_evidence(
    root: Path, archive: ManifestArchive
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    receipt_path = evidence_path(root, "receipts", archive)
    transfer_path = evidence_path(root, "transfers", archive)
    cleanup_path = evidence_path(root, "cleanup", archive)
    receipt_payload = receipt_path.read_bytes()
    receipt = parse_tartanair_raw_receipt(json.loads(receipt_payload))
    transfer = load_object(transfer_path)
    cleanup = load_object(cleanup_path)
    census = transfer.get("census", {})
    if (
        receipt["archive"]["official_path"] != archive.official_path
        or receipt["official_manifest"]["row"] != archive.row
        or transfer.get("schema_version") != TRANSFER_SCHEMA
        or transfer.get("official_path") != archive.official_path
        or transfer.get("raw_receipt_sha256") != sha256_bytes(receipt_payload)
        or transfer.get("s3", {}).get("version_id")
        != receipt["archive"]["version_id"]
        or transfer.get("s3", {}).get("exact_version_readback_sha256")
        != receipt["archive"]["sha256"]
        or transfer.get("status") != "PASS"
        or cleanup.get("schema_version") != CLEANUP_SCHEMA
        or cleanup.get("official_path") != archive.official_path
        or cleanup.get("recoverable_raw_version_id")
        != receipt["archive"]["version_id"]
        or cleanup.get("sha256") != receipt["archive"]["sha256"]
        or cleanup.get("status") != "verified-absent"
        or census.get("schema_version") != CENSUS_SCHEMA
        or census.get("status") != "census-pass"
        or census.get("official_manifest", {}).get("official_path")
        != archive.official_path
        or census.get("eligible_count", 0) + census.get("excluded_count", 0)
        != census.get("trajectory_count")
        or len(census.get("trajectories", [])) != census.get("trajectory_count")
    ):
        raise ValueError(f"Raw/census evidence disagrees for {archive.official_path}")
    return receipt, transfer, cleanup


def collect(
    manifest: Path, evidence_root: Path
) -> tuple[dict[str, Any], list[ManifestArchive]]:
    archives = parse_pinned_lcam_front_manifest(manifest)
    missing: list[ManifestArchive] = []
    archive_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    privacy_missing: list[str] = []
    detector_digests: set[str] = set()
    maximum_members = 0
    maximum_uncompressed = 0
    for archive in archives:
        required = [
            evidence_path(evidence_root, category, archive)
            for category in ("receipts", "transfers", "cleanup")
        ]
        if any(not path.is_file() for path in required):
            missing.append(archive)
            continue
        receipt, transfer, _ = validate_archive_evidence(evidence_root, archive)
        census = transfer["census"]
        receipt_path = required[0]
        receipt_payload = receipt_path.read_bytes()
        detector = census.get("privacy_detector")
        rescan_screens: dict[str, dict[str, Any]] = {}
        privacy_evidence: dict[str, Any]
        if detector is None:
            privacy_path = evidence_path(evidence_root, "privacy", archive)
            if privacy_path.exists() or privacy_path.is_symlink():
                privacy_payload = privacy_path.read_bytes()
                detector, rescan_screens = validate_privacy_rescan(
                    load_object(privacy_path),
                    official_path=archive.official_path,
                    raw_receipt_sha256=sha256_bytes(receipt_payload),
                    raw_uri=receipt["archive"]["uri"],
                    raw_version_id=receipt["archive"]["version_id"],
                    raw_bytes=receipt["archive"]["bytes"],
                    raw_sha256=receipt["archive"]["sha256"],
                    census=census,
                )
                privacy_evidence = {
                    "mode": "exact-version-rescan-sidecar",
                    "path": str(privacy_path),
                    "sha256": sha256_bytes(privacy_payload),
                }
            else:
                privacy_evidence = {"mode": "missing"}
        else:
            privacy_evidence = {"mode": "embedded-transfer-census"}
        if detector is not None:
            detector_digests.add(
                hashlib.sha256(canonical_json(detector).encode("utf-8")).hexdigest()
            )
        maximum_members = max(maximum_members, census["zip"]["member_count"])
        maximum_uncompressed = max(
            maximum_uncompressed, census["zip"]["uncompressed_bytes"]
        )
        archive_rows.append(
            {
                "official_path": archive.official_path,
                "raw_receipt_path": str(receipt_path),
                "raw_receipt_sha256": sha256_bytes(receipt_payload),
                "version_id": receipt["archive"]["version_id"],
                "bytes": receipt["archive"]["bytes"],
                "sha256": receipt["archive"]["sha256"],
                "eligible_count": census["eligible_count"],
                "excluded_count": census["excluded_count"],
                "privacy_evidence": privacy_evidence,
            }
        )
        for row in census["trajectories"]:
            if row["status"] != "eligible":
                exclusions.append(
                    {
                        "logical_id": row["logical_id"],
                        "reason": row.get("exclusion_reason", "unspecified"),
                    }
                )
                continue
            logical_id = row["logical_id"]
            environment, difficulty, _, _ = logical_id.split("/")
            screen = row.get("privacy_technical_screen") or rescan_screens.get(
                logical_id
            )
            if (
                detector is None
                or not isinstance(screen, dict)
                or screen.get("status") != "screen-complete"
                or screen.get("frames_screened") != 60
            ):
                privacy_missing.append(logical_id)
                face_count = 0
                plate_count = 0
            else:
                face_count = screen["face_candidate_box_count"]
                plate_count = screen["plate_candidate_box_count"]
            candidates.append(
                {
                    "logical_id": logical_id,
                    "environment": environment,
                    "difficulty": difficulty,
                    "archive_official_path": archive.official_path,
                    "archive_bytes": archive.declared_bytes,
                    "archive_sha256": receipt["archive"]["sha256"],
                    "archive_version_id": receipt["archive"]["version_id"],
                    "content": candidate_content(row),
                    "selected_frame_bytes": row["selected_frame_bytes"],
                    "planar_path_length": row["planar_path_length"],
                    "planar_span": row["planar_span"],
                    "privacy_candidate_box_count": face_count + plate_count,
                    "privacy_technical_screen": screen,
                }
            )
    candidates.sort(
        key=lambda row: mixed_candidate_sort_key(
            SOURCE_TARTANAIR, row["logical_id"]
        )
    )
    exclusions.sort(key=lambda row: row["logical_id"])
    logical_ids = [row["logical_id"] for row in candidates]
    if len(logical_ids) != len(set(logical_ids)):
        raise ValueError("population census contains duplicate logical IDs")
    digest_groups: dict[str, list[str]] = {}
    for row in candidates:
        digest_groups.setdefault(
            row["content"]["selected_frame_content_sha256"], []
        ).append(row["logical_id"])
    duplicates = [
        {"selected_frame_content_sha256": digest, "logical_ids": logicals}
        for digest, logicals in sorted(digest_groups.items())
        if len(logicals) > 1
    ]
    result = {
        "archive_count": len(archive_rows),
        "missing_archive_count": len(missing),
        "eligible_count": len(candidates),
        "excluded_count": len(exclusions),
        "privacy_screen_missing_count": len(privacy_missing),
        "exact_duplicate_group_count": len(duplicates),
        "detector_digest_count": len(detector_digests),
        "maximum_archive_member_count": maximum_members,
        "maximum_archive_uncompressed_bytes": maximum_uncompressed,
        "archives": archive_rows,
        "candidates": candidates,
        "exclusions": exclusions,
        "privacy_screen_missing_logical_ids": privacy_missing,
        "exact_duplicate_groups": duplicates,
        "detector_sha256": sorted(detector_digests),
    }
    return result, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    evidence_root = outside_repository(args.evidence_root, label="evidence_root")
    population, missing = collect(args.manifest.resolve(), evidence_root)
    if args.output is not None:
        args.output = outside_repository(args.output, label="output")
    summary = {
        key: population[key]
        for key in (
            "archive_count",
            "missing_archive_count",
            "eligible_count",
            "excluded_count",
            "privacy_screen_missing_count",
            "exact_duplicate_group_count",
            "detector_digest_count",
            "maximum_archive_member_count",
            "maximum_archive_uncompressed_bytes",
        )
    }
    if missing:
        summary["next_missing_official_path"] = missing[0].official_path
    if args.allow_incomplete:
        print(json.dumps(summary, sort_keys=True))
        return 0
    if missing:
        raise ValueError("cannot seal an incomplete 148-archive population")
    if population["privacy_screen_missing_count"]:
        raise ValueError("cannot seal before every eligible candidate is privacy-screened")
    if population["detector_digest_count"] != 1:
        raise ValueError("privacy detector identity drifted across archive censuses")
    if population["exact_duplicate_group_count"]:
        raise ValueError("cannot seal a population with exact duplicate content")
    cohort = select_gate_b_cohort(population["candidates"])
    draft = {
        "schema_version": POPULATION_SCHEMA,
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "manifest_sha256": TARTANAIR_MANIFEST_SHA256,
        **population,
        "gate_b_cohort": cohort,
        "population_sha256": "",
        "status": "PASS",
    }
    digest_value = dict(draft)
    digest_value["population_sha256"] = ""
    draft["population_sha256"] = hashlib.sha256(
        canonical_json(digest_value).encode("utf-8")
    ).hexdigest()
    if args.output is None:
        raise ValueError("--output is required when sealing the complete population")
    payload = json_bytes(draft)
    # Validate the persisted representation, including the serialization round trip.
    validate_sealed_population(json.loads(payload))
    disposition = write_new_or_same(args.output, payload)
    print(
        json.dumps(
            {
                **summary,
                "gate_b_cohort_count": len(cohort),
                "population_sha256": draft["population_sha256"],
                "output_disposition": disposition,
                "output": str(args.output),
                "external_service_mutations": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
