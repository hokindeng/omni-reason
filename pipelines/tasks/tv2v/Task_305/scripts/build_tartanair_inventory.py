#!/usr/bin/env python3
"""Build a fail-closed, multi-candidate TartanAir V2 Task 305 inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import DEFAULT_CONFIG
from src.pipeline.population import validate_sealed_population
from src.pipeline.source import (
    GROUP_SPLIT_SCHEMA,
    MIXED_SELECTION_POLICY,
    MIXED_CONTENT_KEYS,
    POLICY_ALLOWED,
    SOURCE_DL3DV,
    SOURCE_ORDER,
    SOURCE_POLICY_SCHEMA,
    SOURCE_TARTANAIR,
    TARTANAIR_DATA_REVISION,
    TARTANAIR_MANIFEST_BYTES,
    TARTANAIR_MANIFEST_LINE_COUNT,
    TARTANAIR_MANIFEST_RAW_RELATIVE_PATH,
    TARTANAIR_MANIFEST_SHA256,
    TARTANAIR_MANIFEST_URI,
    ArchiveRecord,
    canonical_group_split,
    evidence_reference_for_path,
    load_task_evidence_record,
    mixed_candidate_sort_key,
    parse_mixed_source_inventory,
    parse_tartanair_raw_receipt,
    seal_mixed_inventory,
    sha256_file,
    verify_tartanair_candidate_admission,
    verify_tartanair_manifest_file,
)

TASK_ROOT = PIPELINE_ROOT
REPOSITORY_ROOT = TASK_ROOT.parents[2]
POLICY_RELATIVE_PATH = Path("core/2026-08-24_source-policy.json")


def outside_repository(path: Path, *, label: str) -> Path:
    resolved = path.resolve()
    repository = REPOSITORY_ROOT.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError(f"{label} must stay outside the Git repository")
    return resolved


def write_new_or_same(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing to write through a symlink: {path}")
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(
                f"refusing to overwrite a different source inventory: {path}"
            )
        return "verified-existing"
    with path.open("xb") as handle:
        handle.write(payload)
    return "created"


def validate_policy_record(path: Path) -> tuple[str, dict]:
    expected = (TASK_ROOT / POLICY_RELATIVE_PATH).resolve()
    if path.resolve() != expected or not expected.is_file():
        raise ValueError("policy record must be the checked-in Task 305 source policy")
    value = json.loads(expected.read_text(encoding="utf-8"))
    sources = value.get("sources") if isinstance(value, dict) else None
    gate_b = value.get("gate_b") if isinstance(value, dict) else None
    publication = (
        value.get("publication_authorization") if isinstance(value, dict) else None
    )
    if not isinstance(publication, dict):
        raise TypeError("checked-in publication authorization is absent")
    authorization = load_task_evidence_record(
        TASK_ROOT,
        {
            "record_path": publication.get("record_path"),
            "record_sha256": publication.get("record_sha256"),
        },
        field="source policy publication_authorization",
    )
    tartanair = sources.get(SOURCE_TARTANAIR, {})
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != SOURCE_POLICY_SCHEMA
        or value.get("task_id") != "Task_305"
        or value.get("mode") != "fail_closed"
        or not isinstance(sources, dict)
        or not isinstance(gate_b, dict)
        or publication.get("terms_handling") != "delegated-to-responsible-team"
        or publication.get("external_permission_inquiry_reliance") != "none"
        or not isinstance(authorization, dict)
        or authorization.get("schema_version") != "task305-publication-authorization/1"
        or authorization.get("task_id") != "Task_305"
        or authorization.get("source_families")
        != {
            SOURCE_TARTANAIR: "public-html-allowed",
            SOURCE_DL3DV: "public-html-allowed",
        }
        or authorization.get("terms_handling") != "delegated-to-responsible-team"
        or authorization.get("external_permission_inquiry_reliance") != "none"
        or authorization.get("status") != "PASS"
        or sources.get(SOURCE_TARTANAIR, {}).get("public_review_status")
        != POLICY_ALLOWED
        or sources.get(SOURCE_DL3DV, {}).get("public_review_status") != POLICY_ALLOWED
        or gate_b.get("source_allowlist") != [SOURCE_TARTANAIR, SOURCE_DL3DV]
        or gate_b.get("source_blocklist") != []
        or tartanair.get("data_revision") != TARTANAIR_DATA_REVISION
        or tartanair.get("download_manifest", {}).get("url") != TARTANAIR_MANIFEST_URI
        or tartanair.get("download_manifest", {}).get("bytes")
        != TARTANAIR_MANIFEST_BYTES
        or tartanair.get("download_manifest", {}).get("line_count")
        != TARTANAIR_MANIFEST_LINE_COUNT
        or tartanair.get("download_manifest", {}).get("sha256")
        != TARTANAIR_MANIFEST_SHA256
        or not isinstance(gate_b.get("current_eligible_ordinals"), list)
        or not isinstance(gate_b.get("cohort_record"), dict)
    ):
        raise ValueError("checked-in Task 305 source policy has drifted")
    return sha256_file(expected), value


def read_json_object(path: Path, *, label: str) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular JSON file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{label} must contain a JSON object")
    return value


def parse_admission_manifest(value: dict) -> list[dict]:
    expected_keys = ["schema_version", "task_id", "source_family", "candidates"]
    if list(value) != expected_keys:
        raise ValueError("admission manifest top-level schema drifted")
    rows = value["candidates"]
    if (
        value["schema_version"] != "task305-tartanair-admission-manifest/1"
        or value["task_id"] != "Task_305"
        or value["source_family"] != SOURCE_TARTANAIR
        or not isinstance(rows, list)
        or not rows
    ):
        raise ValueError("admission manifest identity or candidates are invalid")
    keys = ["logical_id", "raw_receipt", "privacy", "attribution"]
    for row in rows:
        if not isinstance(row, dict) or list(row) != keys:
            raise ValueError("admission manifest candidate schema drifted")
        mixed_candidate_sort_key(SOURCE_TARTANAIR, row["logical_id"])
        for field in ("raw_receipt", "privacy", "attribution"):
            load_task_evidence_record(
                TASK_ROOT,
                row[field],
                field=f"admission manifest {row['logical_id']} {field}",
            )
    expected = sorted(
        rows,
        key=lambda row: mixed_candidate_sort_key(
            SOURCE_TARTANAIR,
            row["logical_id"],
        ),
    )
    if rows != expected:
        raise ValueError("admission manifest candidates are not in canonical order")
    logical_ids = [row["logical_id"] for row in rows]
    if len(set(logical_ids)) != len(logical_ids):
        raise ValueError("admission manifest contains a duplicate logical_id")
    return rows


def validated_population_content(
    population_candidate: dict,
    *,
    logical_id: str,
    archive_receipt: dict,
) -> dict:
    content = population_candidate["content"]
    if not isinstance(content, dict) or set(content) != set(MIXED_CONTENT_KEYS):
        raise ValueError(f"sealed population binding content schema disagrees for {logical_id}")
    # Inventory records retain their schema order after reading a sorted census.
    content = {key: content[key] for key in MIXED_CONTENT_KEYS}
    privacy_screen = population_candidate["privacy_technical_screen"]
    if (
        population_candidate["logical_id"] != logical_id
        or population_candidate["archive_official_path"]
        != archive_receipt["official_path"]
        or population_candidate["archive_bytes"] != archive_receipt["bytes"]
        or population_candidate["archive_sha256"] != archive_receipt["sha256"]
        or population_candidate["archive_version_id"]
        != archive_receipt["version_id"]
        or privacy_screen["frames_screened"] != content["window_frame_count"]
        or privacy_screen["status"] != "screen-complete"
    ):
        raise ValueError(f"sealed population binding disagrees for {logical_id}")
    return content


def build_candidate(
    row: dict,
    *,
    raw_root: Path,
    population_candidate: dict,
    population_sha256: str,
) -> tuple[dict, tuple[str, str, str, int, str]]:
    logical_id = row["logical_id"]
    receipt = parse_tartanair_raw_receipt(
        load_task_evidence_record(
            TASK_ROOT,
            row["raw_receipt"],
            field=f"{logical_id} raw receipt",
        )
    )
    privacy = load_task_evidence_record(
        TASK_ROOT,
        row["privacy"],
        field=f"{logical_id} privacy",
    )
    if (
        privacy.get("schema_version") not in ("task305-tartanair-privacy/2", "task305-tartanair-privacy/3")
        or privacy.get("population_sha256") != population_sha256
    ):
        raise ValueError(
            f"repaired privacy evidence is not population-bound for {logical_id}"
        )
    attribution = load_task_evidence_record(
        TASK_ROOT,
        row["attribution"],
        field=f"{logical_id} attribution",
    )
    manifest_path = raw_root / TARTANAIR_MANIFEST_RAW_RELATIVE_PATH
    if raw_root not in manifest_path.resolve().parents:
        raise ValueError("official manifest path escapes raw_root")
    verify_tartanair_manifest_file(manifest_path, receipt)
    archive_receipt = receipt["archive"]
    relative_path = Path(archive_receipt["relative_path"])
    expected_uri = DEFAULT_CONFIG.raw_s3_prefix + relative_path.as_posix()
    if archive_receipt["uri"] != expected_uri:
        raise ValueError(f"archive URI is outside canonical Raw for {logical_id}")
    archive = ArchiveRecord(
        uri=archive_receipt["uri"],
        version_id=archive_receipt["version_id"],
        bytes=archive_receipt["bytes"],
        sha256=archive_receipt["sha256"],
        relative_path=relative_path,
    )
    content = validated_population_content(
        population_candidate,
        logical_id=logical_id,
        archive_receipt=archive_receipt,
    )
    environment = logical_id.split("/", 1)[0]
    admission = {
        "status": "source-evidence-pass",
        "raw_receipt": dict(row["raw_receipt"]),
        "privacy": {
            "status": privacy.get("status"),
            **row["privacy"],
            "frames_screened": privacy.get("frames_screened"),
            "selected_frame_content_sha256": privacy.get(
                "selected_frame_content_sha256"
            ),
        },
        "attribution": {
            "status": attribution.get("status"),
            **row["attribution"],
            "license": attribution.get("license"),
            "license_url": attribution.get("license_url"),
            "source_url": attribution.get("source_url"),
            "modification_notice": attribution.get("modification_notice"),
            "no_endorsement_notice": attribution.get("no_endorsement_notice"),
            "metadata_conflict_disclosed": attribution.get(
                "metadata_conflict_disclosed"
            ),
        },
    }
    candidate = {
        "ordinal": -1,
        "source_family": SOURCE_TARTANAIR,
        "logical_id": logical_id,
        "group_id": environment,
        "split": canonical_group_split(SOURCE_TARTANAIR, environment),
        "policy_status": POLICY_ALLOWED,
        "dataset": "TartanAir V2",
        "dataset_repository_revision": receipt["dataset_revision"],
        "admission": admission,
        "archive": {
            "uri": archive.uri,
            "version_id": archive.version_id,
            "bytes": archive.bytes,
            "sha256": archive.sha256,
            "relative_path": archive.relative_path.as_posix(),
        },
        "content": content,
    }
    manifest = receipt["official_manifest"]
    manifest_binding = (
        manifest["raw_uri"],
        manifest["raw_version_id"],
        manifest["sha256"],
        manifest["line_count"],
        manifest["raw_relative_path"],
    )
    return candidate, manifest_binding


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--population-census", type=Path, required=True)
    parser.add_argument("--admission-manifest", type=Path, required=True)
    parser.add_argument(
        "--policy-record",
        type=Path,
        default=TASK_ROOT / POLICY_RELATIVE_PATH,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw_root = outside_repository(args.raw_root, label="raw_root")
    population_path = outside_repository(
        args.population_census, label="population_census"
    )
    output = outside_repository(args.output, label="output")
    policy_sha256, policy = validate_policy_record(args.policy_record)
    admission_manifest_reference = evidence_reference_for_path(
        args.admission_manifest,
        task_root=TASK_ROOT,
    )
    admission_rows = parse_admission_manifest(
        read_json_object(args.admission_manifest, label="admission manifest")
    )
    population = validate_sealed_population(
        read_json_object(population_path, label="population census")
    )
    population_candidates = {
        candidate["logical_id"]: candidate
        for candidate in population["candidates"]
    }
    if [row["logical_id"] for row in admission_rows] != list(
        population_candidates
    ):
        raise ValueError(
            "admission manifest does not exactly cover the sealed population"
        )
    candidates: list[dict] = []
    manifest_bindings: set[tuple[str, str, str, int, str]] = set()
    for row in admission_rows:
        candidate, manifest_binding = build_candidate(
            row,
            raw_root=raw_root,
            population_candidate=population_candidates[row["logical_id"]],
            population_sha256=population["population_sha256"],
        )
        candidates.append(candidate)
        manifest_bindings.add(manifest_binding)
    if len(manifest_bindings) != 1:
        raise ValueError("candidate receipts disagree on the exact Raw manifest object")
    for ordinal, candidate in enumerate(candidates):
        candidate["ordinal"] = ordinal
    gate_b = policy["gate_b"]
    draft = {
        "schema_version": "task305-source-inventory/2",
        "source_mode": "formal",
        "source_order": list(SOURCE_ORDER),
        "source_policy": {
            "schema_version": SOURCE_POLICY_SCHEMA,
            "record_path": POLICY_RELATIVE_PATH.as_posix(),
            "record_sha256": policy_sha256,
            SOURCE_TARTANAIR: POLICY_ALLOWED,
            SOURCE_DL3DV: POLICY_ALLOWED,
        },
        "selection": {
            "policy": MIXED_SELECTION_POLICY,
            "split_schema": GROUP_SPLIT_SCHEMA,
            "candidate_count": len(candidates),
            "admission_manifest": admission_manifest_reference,
            "formal_cohort_ordinals": list(gate_b["current_eligible_ordinals"]),
            "cohort_record": dict(gate_b["cohort_record"]),
        },
        "candidates": candidates,
        "inventory_sha256": "",
    }
    inventory = seal_mixed_inventory(draft)
    parsed = parse_mixed_source_inventory(inventory)
    for candidate in parsed.candidates:
        verify_tartanair_candidate_admission(
            candidate,
            task_root=TASK_ROOT,
            raw_root=raw_root,
        )
    payload = (
        json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    disposition = write_new_or_same(output, payload)
    result = {
        "status": "ok",
        "output_disposition": disposition,
        "candidate_count": len(candidates),
        "population_sha256": population["population_sha256"],
        "inventory_sha256": inventory["inventory_sha256"],
        "output": str(output),
        "external_service_mutations": False,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
