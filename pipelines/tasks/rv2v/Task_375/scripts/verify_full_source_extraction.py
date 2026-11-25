#!/usr/bin/env python3
"""Read-only integrity verification for the Task 375 full source extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


EXPECTED_ARCHIVE_BYTES = 21_475_254_280
EXPECTED_ARCHIVE_SHA256 = (
    "65d3f1bec7d95ca80214eb1ce1c5deb1a79f0ceb9517eb516b8a5e88dae52510"
)
EXPECTED_UNITS = 150_000
EXPECTED_FAMILIES = (
    "follow_order",
    "pick_in_order_then_restore",
    "rearrange_then_restore",
)
MEMBERS = ("trajectory.pkl", "action.pkl")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def atomic_create(path: Path, payload: bytes) -> None:
    if path.exists():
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--extraction-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"create-only output collision: {args.output}")

    archive_identity = {
        "bytes": args.source_archive.stat().st_size,
        "sha256": sha256_file(args.source_archive),
    }
    if archive_identity != {
        "bytes": EXPECTED_ARCHIVE_BYTES,
        "sha256": EXPECTED_ARCHIVE_SHA256,
    }:
        raise ValueError("source archive identity mismatch")

    extraction_payload = args.extraction_report.read_bytes()
    extraction = json.loads(extraction_payload.decode("utf-8"))
    if set(extraction) != {"schema", "archive", "record_count", "records"}:
        raise ValueError("legacy extraction report fields mismatch")
    if extraction["schema"] != "task375-source-extraction/1":
        raise ValueError("legacy extraction report schema mismatch")
    if extraction["archive"] != archive_identity:
        raise ValueError("legacy extraction archive identity mismatch")
    records = extraction["records"]
    if extraction["record_count"] != EXPECTED_UNITS or len(records) != EXPECTED_UNITS:
        raise ValueError("legacy extraction record count mismatch")

    expected_directories: set[tuple[str, str]] = set()
    verified_members = 0
    for ordinal, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != {
            "family",
            "trajectory_id",
            "population_ordinal",
            "relative_directory",
            "member_sha256",
        }:
            raise ValueError(f"extraction record fields mismatch at {ordinal}")
        if record["population_ordinal"] != ordinal:
            raise ValueError(f"extraction ordinal mismatch at {ordinal}")
        expected_relative = f"{record['family']}/{record['trajectory_id']}"
        if record["relative_directory"] != expected_relative:
            raise ValueError(f"extraction relative directory mismatch at {ordinal}")
        expected_directories.add((record["family"], record["trajectory_id"]))
        directory = args.source_root / expected_relative
        if (
            not directory.is_dir()
            or directory.is_symlink()
            or {item.name for item in directory.iterdir()} != set(MEMBERS)
        ):
            raise ValueError(f"source directory shape mismatch at {ordinal}")
        hashes = record["member_sha256"]
        if not isinstance(hashes, dict) or set(hashes) != set(MEMBERS):
            raise ValueError(f"source member inventory mismatch at {ordinal}")
        for member in MEMBERS:
            path = directory / member
            if not path.is_file() or path.is_symlink() or sha256_file(path) != hashes[member]:
                raise ValueError(f"source member bytes mismatch at {ordinal}/{member}")
            verified_members += 1

    observed_directories: set[tuple[str, str]] = set()
    if not args.source_root.is_dir() or args.source_root.is_symlink():
        raise ValueError("source root is not a real directory")
    family_roots = sorted(args.source_root.iterdir(), key=lambda path: path.name)
    if [path.name for path in family_roots] != list(EXPECTED_FAMILIES):
        raise ValueError("source root family inventory differs")
    for family_root in family_roots:
        if not family_root.is_dir() or family_root.is_symlink():
            raise ValueError("source root contains an unexpected entry")
        for directory in family_root.iterdir():
            if not directory.is_dir() or directory.is_symlink():
                raise ValueError("source family contains an unexpected entry")
            observed_directories.add((family_root.name, directory.name))
    if observed_directories != expected_directories:
        raise ValueError("source directory inventory differs from extraction report")

    report = {
        "schema": "task375-full-source-extraction-integrity/2",
        "status": "PASS",
        "source_archive": archive_identity,
        "source_root": str(args.source_root.resolve()),
        "extraction_report_bytes": len(extraction_payload),
        "extraction_report_sha256": hashlib.sha256(extraction_payload).hexdigest(),
        "verified_unit_count": len(records),
        "verified_member_count": verified_members,
        "verifier_script_sha256": sha256_file(Path(__file__)),
        "directory_inventory_exact": True,
        "member_hashes_exact": True,
        "report_sha256": "",
    }
    digest_input = dict(report)
    digest_input.pop("report_sha256")
    report["report_sha256"] = hashlib.sha256(canonical_bytes(digest_input)).hexdigest()
    atomic_create(
        args.output,
        json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n",
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
