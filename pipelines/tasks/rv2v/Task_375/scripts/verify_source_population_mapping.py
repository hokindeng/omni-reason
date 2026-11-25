#!/usr/bin/env python3
"""Bind the legacy full extraction inventory to the frozen Task 375 population."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any


SOURCE_ARCHIVE_BYTES = 21_475_254_280
SOURCE_ARCHIVE_SHA256 = (
    "65d3f1bec7d95ca80214eb1ce1c5deb1a79f0ceb9517eb516b8a5e88dae52510"
)
POPULATION_FILE_SHA256 = (
    "15a0094d6fa65e4ad0ba3a656f8a65778b89d019056a76e4d4ac74b907aea058"
)
POPULATION_DIGEST = (
    "d64f29ca101b3255f8a373d58397b268d7445d4336c66b0e7f7195bf8d330311"
)
EXTRACTION_REPORT_BYTES = 59_439_108
EXTRACTION_REPORT_SHA256 = (
    "b3b92473b6983d2990f6fcfd31abbe1950467ad76770022e0c7338c95c810a98"
)
EXPECTED_UNITS = 150_000
FAMILIES = (
    "follow_order",
    "pick_in_order_then_restore",
    "rearrange_then_restore",
)
MEMBERS = ("trajectory.pkl", "action.pkl")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_create(path: Path, payload: bytes) -> None:
    if os.path.lexists(path):
        raise FileExistsError(f"create-only output collision: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_population(path: Path) -> list[tuple[int, str, str]]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != POPULATION_FILE_SHA256:
        raise ValueError("population inventory file SHA-256 mismatch")
    document = json.loads(gzip.decompress(payload).decode("utf-8"))
    if document.get("schema") != "task375-vima-data-population/1":
        raise ValueError("population inventory schema mismatch")
    digest = document.get("inventory_digest")
    digest_input = dict(document)
    digest_input.pop("inventory_digest", None)
    if (
        digest != POPULATION_DIGEST
        or hashlib.sha256(canonical_bytes(digest_input)).hexdigest() != digest
        or document.get("source_archive_sha256") != SOURCE_ARCHIVE_SHA256
        or document.get("expected_full_units") != EXPECTED_UNITS
    ):
        raise ValueError("population inventory identity mismatch")
    families = document.get("families")
    if not isinstance(families, list) or [row.get("name") for row in families] != list(
        FAMILIES
    ):
        raise ValueError("population inventory family order mismatch")
    expected: list[tuple[int, str, str]] = []
    for family_index, row in enumerate(families):
        ids = row.get("trajectory_ids")
        if (
            row.get("included_trajectory_count") != 50_000
            or not isinstance(ids, list)
            or len(ids) != 50_000
            or any(
                not isinstance(value, str)
                or len(value) != 6
                or not value.isdigit()
                for value in ids
            )
            or ids != sorted(set(ids), key=int)
        ):
            raise ValueError(f"population inventory differs for {row.get('name')}")
        offset = family_index * 50_000
        expected.extend(
            (offset + index, row["name"], trajectory_id)
            for index, trajectory_id in enumerate(ids)
        )
    if len(expected) != EXPECTED_UNITS:
        raise ValueError("population inventory unit count mismatch")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population-inventory", type=Path, required=True)
    parser.add_argument("--extraction-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.path.lexists(args.output):
        raise FileExistsError(f"create-only output collision: {args.output}")

    expected = load_population(args.population_inventory)
    extraction_payload = args.extraction_report.read_bytes()
    if (
        len(extraction_payload) != EXTRACTION_REPORT_BYTES
        or hashlib.sha256(extraction_payload).hexdigest() != EXTRACTION_REPORT_SHA256
    ):
        raise ValueError("legacy extraction report byte identity mismatch")
    extraction = json.loads(extraction_payload.decode("utf-8"))
    if set(extraction) != {"schema", "archive", "record_count", "records"} or extraction[
        "schema"
    ] != "task375-source-extraction/1":
        raise ValueError("legacy extraction report fields or schema mismatch")
    if extraction["archive"] != {
        "bytes": SOURCE_ARCHIVE_BYTES,
        "sha256": SOURCE_ARCHIVE_SHA256,
    }:
        raise ValueError("legacy extraction archive identity mismatch")
    records = extraction["records"]
    if extraction["record_count"] != EXPECTED_UNITS or len(records) != EXPECTED_UNITS:
        raise ValueError("legacy extraction record count mismatch")

    for ordinal, (record, expected_identity) in enumerate(zip(records, expected)):
        if not isinstance(record, dict) or set(record) != {
            "family",
            "trajectory_id",
            "population_ordinal",
            "relative_directory",
            "member_sha256",
        }:
            raise ValueError(f"legacy extraction record fields mismatch at {ordinal}")
        observed_identity = (
            record["population_ordinal"],
            record["family"],
            record["trajectory_id"],
        )
        if observed_identity != expected_identity:
            raise ValueError(f"legacy extraction/population identity mismatch at {ordinal}")
        if record["relative_directory"] != f"{record['family']}/{record['trajectory_id']}":
            raise ValueError(f"legacy extraction relative directory mismatch at {ordinal}")
        member_hashes = record["member_sha256"]
        if (
            not isinstance(member_hashes, dict)
            or set(member_hashes) != set(MEMBERS)
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in member_hashes.values()
            )
        ):
            raise ValueError(f"legacy extraction member identity mismatch at {ordinal}")

    report: dict[str, Any] = {
        "schema": "task375-source-population-mapping/1",
        "status": "PASS",
        "source_archive": {
            "bytes": SOURCE_ARCHIVE_BYTES,
            "sha256": SOURCE_ARCHIVE_SHA256,
        },
        "population_inventory_bytes": args.population_inventory.stat().st_size,
        "population_inventory_sha256": POPULATION_FILE_SHA256,
        "population_inventory_digest": POPULATION_DIGEST,
        "extraction_report_bytes": EXTRACTION_REPORT_BYTES,
        "extraction_report_sha256": EXTRACTION_REPORT_SHA256,
        "verified_unit_count": EXPECTED_UNITS,
        "verified_member_identity_count": EXPECTED_UNITS * len(MEMBERS),
        "ordinal_family_trajectory_mapping_exact": True,
        "verifier_script_sha256": sha256_file(Path(__file__)),
        "report_sha256": "",
    }
    unsigned = dict(report)
    unsigned.pop("report_sha256")
    report["report_sha256"] = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    atomic_create(
        args.output,
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
