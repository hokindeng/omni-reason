#!/usr/bin/env python3
"""Build the frozen Task 7 formal-Validation or complete Full manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.config import (  # noqa: E402
    ACCEPTED_IDENTITY_SHA256,
    EXPECTED_FULL_UNITS,
    FULL_MANIFEST_SCHEMA,
    PRE_GENERATION_EXCLUSION_COUNT,
    SELECTION_SCHEMA,
    SOURCE_INVENTORY_SHA256,
    STRUCTURAL_CANDIDATE_COUNT,
    TASK_ID,
    TASK_NAME,
)
from src.manifest import (  # noqa: E402
    build_full_records,
    load_complete_audit,
    manifest_identity,
    pre_generation_exclusions,
    validate_generation_manifest,
)


def payload_bytes(record: dict[str, object]) -> int:
    members = record["members"]
    return sum(int(members[role]["bytes"]) for role in ("prompt", "input", "target", "reference"))


def choose_validation(records: list[dict[str, object]]) -> list[dict[str, object]]:
    by_split = {
        split: [record for record in records if record["split"] == split]
        for split in ("train", "validation", "test")
    }
    choices = [
        (records[0], "canonical:first", "First accepted candidate in canonical source order."),
        (records[-1], "canonical:last", "Last accepted candidate in canonical source order."),
        (min(records, key=lambda row: (payload_bytes(row), row["sample_id"])), "payload:minimum", "Minimum complete source payload bytes."),
        (max(records, key=lambda row: (payload_bytes(row), row["sample_id"])), "payload:maximum", "Maximum complete source payload bytes."),
        (max(records, key=lambda row: (int(row["reference"]["bytes"]), row["sample_id"])), "reference:maximum", "Maximum publisher Reference-image bytes."),
        (min(records, key=lambda row: (int(row["input"]["frame_count"]), row["sample_id"])), "duration:short-tail", "Unique decoded 35-frame duration tail."),
        (min(by_split["validation"], key=lambda row: (abs(payload_bytes(row) - 3_794_218), row["sample_id"])), "split:validation", "Validation-split sample nearest the global median payload."),
        (min(by_split["test"], key=lambda row: (abs(payload_bytes(row) - 9_705_060), row["sample_id"])), "split:test", "Test-split sample nearest the global p95 payload."),
    ]
    if len({record["sample_id"] for record, _, _ in choices}) != len(choices):
        raise RuntimeError("formal Validation role selection collided")
    selected = []
    for record, role, reason in choices:
        item = dict(record)
        natural = {
            f"split:{record['split']}",
            f"orientation:{'landscape' if record['input']['width'] > record['input']['height'] else 'portrait'}",
            f"frames:{record['input']['frame_count']}",
            role,
        }
        item["strata"] = sorted(natural)
        item["selection_reason"] = reason
        selected.append(item)
    return sorted(selected, key=lambda row: row["sample_id"])


def load_generation_exclusions(
    path: Path | None, records: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Validate an operator-reviewed ledger for permanent Full-generation exclusions."""
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("exclusions") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("generation exclusions input must contain an exclusions list")
    by_id = {record["sample_id"]: record for record in records}
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "sample_id", "source_sample_id", "reason", "evidence"
        }:
            raise ValueError("generation exclusion input fields are invalid")
        record = by_id.get(row["sample_id"])
        if record is None or row["source_sample_id"] != record["source_sample_id"]:
            raise ValueError("generation exclusion does not match the frozen Full roster")
        if not all(isinstance(row[field], str) and row[field].strip() for field in row):
            raise ValueError("generation exclusion rationale is incomplete")
        result.append({
            "sample_id": row["sample_id"],
            "canonical_ordinal": record["canonical_ordinal"],
            "source_sample_id": row["source_sample_id"],
            "reason": row["reason"].strip(),
            "evidence": row["evidence"].strip(),
        })
    result.sort(key=lambda row: row["canonical_ordinal"])
    if len({row["sample_id"] for row in result}) != len(result):
        raise ValueError("generation exclusion sample IDs are not unique")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete-audit", type=Path, required=True)
    parser.add_argument("--source-census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("validation", "full"), required=True)
    parser.add_argument("--generation-exclusions", type=Path)
    args = parser.parse_args()

    audit = load_complete_audit(args.complete_audit)
    census = json.loads(args.source_census.read_text(encoding="utf-8"))
    full_records = build_full_records(audit, census)
    if args.mode == "validation":
        if args.generation_exclusions:
            raise ValueError("generation exclusions apply only to Full manifests")
        samples = choose_validation(full_records)
        schema = SELECTION_SCHEMA
        count_field = "formal_validation_sample_count"
        generation_exclusions = []
    else:
        generation_exclusions = load_generation_exclusions(
            args.generation_exclusions, full_records
        )
        excluded_ids = {row["sample_id"] for row in generation_exclusions}
        samples = [record for record in full_records if record["sample_id"] not in excluded_ids]
        schema = FULL_MANIFEST_SCHEMA
        count_field = "full_sample_count"
    manifest = {
        "schema_version": schema,
        "task": f"{TASK_ID}_{TASK_NAME}",
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "accepted_identity_sha256": ACCEPTED_IDENTITY_SHA256,
        "source_full_unit_count": EXPECTED_FULL_UNITS,
        count_field: len(samples),
        "selection_policy": (
            "Eight deterministic non-overlapping risk roles over the complete audited roster; "
            "includes canonical endpoints, payload and Reference byte tails, the unique short "
            "duration, and validation/test split representatives."
            if args.mode == "validation"
            else "Every accepted candidate in numeric-shard then publisher-ID order."
        ),
        "samples": samples,
    }
    if args.mode == "full":
        exclusions = pre_generation_exclusions(audit)
        manifest.update({
            "source_candidate_count": STRUCTURAL_CANDIDATE_COUNT,
            "pre_generation_excluded_count": PRE_GENERATION_EXCLUSION_COUNT,
            "pre_generation_exclusions": exclusions,
            "generation_excluded_count": len(generation_exclusions),
            "generation_exclusions": generation_exclusions,
        })
    validate_generation_manifest(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "sample_count": len(samples),
        "manifest_identity_sha256": manifest_identity(manifest),
        "first": samples[0]["sample_id"],
        "last": samples[-1]["sample_id"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
