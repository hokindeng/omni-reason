#!/usr/bin/env python3
"""Rescan legacy Task305 Raw archives by exact S3 VersionId without full download."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.privacy_evidence import (
    PRIVACY_RESCAN_SCHEMA,
    census_without_privacy,
    census_without_privacy_sha256,
    validate_privacy_rescan,
)
from src.pipeline.s3_range import S3RangeReader, probe_s3_object
from src.pipeline.source import parse_tartanair_raw_receipt
from src.pipeline.tartanair_ingest import (
    RAW_BUCKET,
    raw_key,
    verify_receipt_object,
)
from src.pipeline.tartanair_remote import (
    ManifestArchive,
    inspect_zip_contents,
    parse_pinned_lcam_front_manifest,
)

TRANSFER_SCHEMA = "task305-tartanair-raw-transfer-evidence/1"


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
            raise FileExistsError(f"refusing to overwrite different evidence: {path}")
        return "verified-existing"


def validate_inputs(
    evidence_root: Path,
    archive: ManifestArchive,
) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    receipt_path = evidence_path(evidence_root, "receipts", archive)
    transfer_path = evidence_path(evidence_root, "transfers", archive)
    receipt_payload = receipt_path.read_bytes()
    receipt = parse_tartanair_raw_receipt(json.loads(receipt_payload))
    transfer = load_object(transfer_path)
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
    ):
        raise ValueError(f"Raw/transfer evidence disagrees for {archive.official_path}")
    return receipt, receipt_payload, transfer


def validate_sidecar(
    value: dict[str, Any],
    *,
    archive: ManifestArchive,
    receipt: dict[str, Any],
    receipt_payload: bytes,
    transfer: dict[str, Any],
) -> None:
    validate_privacy_rescan(
        value,
        official_path=archive.official_path,
        raw_receipt_sha256=sha256_bytes(receipt_payload),
        raw_uri=receipt["archive"]["uri"],
        raw_version_id=receipt["archive"]["version_id"],
        raw_bytes=receipt["archive"]["bytes"],
        raw_sha256=receipt["archive"]["sha256"],
        census=transfer["census"],
    )


def scan_archive(
    archive: ManifestArchive,
    *,
    receipt: dict[str, Any],
    receipt_payload: bytes,
    transfer: dict[str, Any],
    git_commit: str,
    s3: Any,
) -> dict[str, Any]:
    archive_value = receipt["archive"]
    expected_key = raw_key(archive)
    expected_uri = f"s3://{RAW_BUCKET}/{expected_key}"
    if archive_value["uri"] != expected_uri:
        raise ValueError("Raw receipt URI disagrees with the pinned official archive")
    verify_receipt_object(receipt, s3=s3, readback=False)
    identity = probe_s3_object(
        s3,
        bucket=RAW_BUCKET,
        key=expected_key,
        version_id=archive_value["version_id"],
        expected_size=archive_value["bytes"],
    )
    reader = S3RangeReader(s3, identity)
    try:
        with zipfile.ZipFile(reader, "r") as bundle:
            observed = inspect_zip_contents(bundle, archive)
        if census_without_privacy(observed) != census_without_privacy(
            transfer["census"]
        ):
            raise ValueError(
                f"privacy rescan changed non-privacy census for {archive.official_path}"
            )
        screens = sorted(
            (
                {
                    "logical_id": row["logical_id"],
                    "privacy_technical_screen": row["privacy_technical_screen"],
                }
                for row in observed["trajectories"]
                if row["status"] == "eligible"
            ),
            key=lambda row: row["logical_id"],
        )
        value = {
            "schema_version": PRIVACY_RESCAN_SCHEMA,
            "task_id": "Task_305",
            "git_commit": git_commit,
            "official_path": archive.official_path,
            "raw_receipt_sha256": sha256_bytes(receipt_payload),
            "raw": {
                "uri": archive_value["uri"],
                "version_id": archive_value["version_id"],
                "bytes": archive_value["bytes"],
                "sha256": archive_value["sha256"],
                "etag": identity.etag,
            },
            "privacy_detector": observed["privacy_detector"],
            "privacy_screens": screens,
            "census_without_privacy_sha256": census_without_privacy_sha256(
                transfer["census"]
            ),
            "range_read": {
                "request_count": reader.request_count,
                "bytes_downloaded": reader.bytes_downloaded,
            },
            "status": "PASS",
        }
        validate_sidecar(
            value,
            archive=archive,
            receipt=receipt,
            receipt_payload=receipt_payload,
            transfer=transfer,
        )
        return value
    finally:
        reader.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--official-path", action="append", required=True)
    args = parser.parse_args()
    if len(args.git_commit) != 40 or any(
        char not in "0123456789abcdef" for char in args.git_commit
    ):
        raise ValueError("--git-commit must be a lowercase 40-character commit hash")
    evidence_root = outside_repository(args.evidence_root, label="evidence_root")
    archives = parse_pinned_lcam_front_manifest(args.manifest.resolve())
    by_path = {archive.official_path: archive for archive in archives}
    if len(args.official_path) != len(set(args.official_path)):
        raise ValueError("--official-path values must be unique")
    missing = sorted(set(args.official_path) - set(by_path))
    if missing:
        raise ValueError(f"official paths are absent from the pinned manifest: {missing}")
    s3 = boto3.client("s3", region_name="us-east-1")
    for official_path in args.official_path:
        archive = by_path[official_path]
        receipt, receipt_payload, transfer = validate_inputs(
            evidence_root, archive
        )
        output = evidence_path(evidence_root, "privacy", archive)
        if output.exists() or output.is_symlink():
            value = load_object(output)
            validate_sidecar(
                value,
                archive=archive,
                receipt=receipt,
                receipt_payload=receipt_payload,
                transfer=transfer,
            )
            verify_receipt_object(receipt, s3=s3, readback=False)
            disposition = "verified-existing"
        else:
            value = scan_archive(
                archive,
                receipt=receipt,
                receipt_payload=receipt_payload,
                transfer=transfer,
                git_commit=args.git_commit,
                s3=s3,
            )
            disposition = write_new_or_same(output, json_bytes(value))
        print(
            json.dumps(
                {
                    "official_path": official_path,
                    "disposition": disposition,
                    "raw_version_id": receipt["archive"]["version_id"],
                    "eligible_count": transfer["census"]["eligible_count"],
                    "privacy_candidate_box_count": sum(
                        row["privacy_technical_screen"][
                            "face_candidate_box_count"
                        ]
                        + row["privacy_technical_screen"][
                            "plate_candidate_box_count"
                        ]
                        for row in value["privacy_screens"]
                    ),
                    "range_read": value["range_read"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
