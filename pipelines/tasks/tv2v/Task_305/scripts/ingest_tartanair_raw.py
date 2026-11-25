#!/usr/bin/env python3
"""Sequentially ingest all pinned TartanAir lcam_front archives into versioned Raw."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.http_range import probe_http_object
from src.pipeline.source import canonical_json, parse_tartanair_raw_receipt
from src.pipeline.tartanair_ingest import (
    RAW_BUCKET,
    REQUIRED_TAGS,
    build_raw_receipt,
    download_verified_source,
    hash_file,
    local_census,
    raw_key,
    upload_and_verify_raw,
    verify_receipt_object,
)
from src.pipeline.tartanair_remote import (
    CENSUS_SCHEMA,
    ManifestArchive,
    parse_pinned_lcam_front_manifest,
)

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
        json.dumps(value, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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


def archive_evidence_path(root: Path, category: str, archive: ManifestArchive) -> Path:
    suffix = {
        "receipts": ".raw-receipt.json",
        "transfers": ".transfer-evidence.json",
        "cleanup": ".cleanup.json",
    }[category]
    relative = Path(archive.official_path)
    return root / category / relative.parent / (relative.name + suffix)


def load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"evidence path must be a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or json_bytes(value) != path.read_bytes():
        raise ValueError(f"evidence is not canonical JSON: {path}")
    return value


def load_legacy_receipts(paths: list[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        parsed = parse_tartanair_raw_receipt(value)
        official_path = parsed["archive"]["official_path"]
        if official_path in result:
            raise ValueError("legacy Raw receipts repeat an official archive")
        result[official_path] = parsed
    return result


def validate_census(value: dict[str, Any], archive: ManifestArchive) -> None:
    manifest = value.get("official_manifest", {})
    if (
        value.get("schema_version") != CENSUS_SCHEMA
        or value.get("status") != "census-pass"
        or manifest.get("official_path") != archive.official_path
        or manifest.get("row") != archive.row
        or value.get("eligible_count", 0) + value.get("excluded_count", 0)
        != value.get("trajectory_count")
    ):
        raise ValueError("legacy census record is absent or mismatched")


def transfer_evidence(
    archive: ManifestArchive,
    *,
    git_commit: str,
    receipt_payload: bytes,
    receipt: dict[str, Any],
    identity: Any,
    census: dict[str, Any],
    download_disposition: str,
    upload_disposition: str,
    s3_head: dict[str, Any],
    readback_sha256: str,
) -> dict[str, Any]:
    archive_value = receipt["archive"]
    return {
        "schema_version": TRANSFER_SCHEMA,
        "task_id": "Task_305",
        "git_commit": git_commit,
        "official_path": archive.official_path,
        "official_manifest_row": archive.row,
        "source_http": {
            "url": identity.url,
            "bytes": identity.size,
            "etag": identity.etag,
            "last_modified": identity.last_modified,
            "static_large_object": identity.static_large_object,
        },
        "source_download_disposition": download_disposition,
        "census": census,
        "raw_receipt_sha256": sha256_bytes(receipt_payload),
        "s3": {
            "bucket": RAW_BUCKET,
            "key": raw_key(archive),
            "version_id": archive_value["version_id"],
            "bytes": s3_head["ContentLength"],
            "etag": str(s3_head["ETag"]).strip('"'),
            "server_side_encryption": s3_head["ServerSideEncryption"],
            "tags": REQUIRED_TAGS,
            "upload_disposition": upload_disposition,
            "exact_version_readback_sha256": readback_sha256,
        },
        "status": "PASS",
    }


def validate_existing_pair(
    receipt_path: Path,
    evidence_path: Path,
    archive: ManifestArchive,
    *,
    s3: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt = parse_tartanair_raw_receipt(load_json(receipt_path))
    evidence = load_json(evidence_path)
    receipt_payload = receipt_path.read_bytes()
    if (
        receipt["archive"]["official_path"] != archive.official_path
        or receipt["official_manifest"]["row"] != archive.row
        or evidence.get("schema_version") != TRANSFER_SCHEMA
        or evidence.get("official_path") != archive.official_path
        or evidence.get("raw_receipt_sha256") != sha256_bytes(receipt_payload)
        or evidence.get("s3", {}).get("version_id")
        != receipt["archive"]["version_id"]
        or evidence.get("s3", {}).get("exact_version_readback_sha256")
        != receipt["archive"]["sha256"]
        or evidence.get("status") != "PASS"
    ):
        raise ValueError("existing Raw receipt/transfer evidence pair has drifted")
    verify_receipt_object(receipt, s3=s3, readback=False)
    return receipt, evidence


def cleanup_temporary(
    temporary: Path,
    cleanup_path: Path,
    archive: ManifestArchive,
    receipt: dict[str, Any],
) -> str:
    expected = {
        "schema_version": CLEANUP_SCHEMA,
        "task_id": "Task_305",
        "official_path": archive.official_path,
        "temporary_path": str(temporary),
        "recoverable_raw_uri": receipt["archive"]["uri"],
        "recoverable_raw_version_id": receipt["archive"]["version_id"],
        "sha256": receipt["archive"]["sha256"],
        "status": "verified-absent",
    }
    if cleanup_path.exists() or cleanup_path.is_symlink():
        value = load_json(cleanup_path)
        if value != expected or temporary.exists():
            raise ValueError("temporary cleanup evidence disagrees with filesystem")
        return "verified-existing"
    if temporary.exists():
        total, digest, _ = hash_file(temporary)
        if total != receipt["archive"]["bytes"] or digest != receipt["archive"]["sha256"]:
            raise ValueError("refusing to remove an unverified temporary source archive")
        temporary.unlink()
    if temporary.exists():
        raise RuntimeError("temporary source archive still exists after cleanup")
    return write_new_or_same(cleanup_path, json_bytes(expected))


def select_archives(args: argparse.Namespace) -> tuple[ManifestArchive, ...]:
    archives = parse_pinned_lcam_front_manifest(args.manifest)
    if args.official_path:
        if args.archive_start != 0 or args.archive_stop is not None:
            raise ValueError("--official-path cannot be combined with archive ranges")
        requested = set(args.official_path)
        selected = tuple(a for a in archives if a.official_path in requested)
        if len(selected) != len(requested):
            raise ValueError("an official path is absent from the pinned manifest")
        return selected
    stop = len(archives) if args.archive_stop is None else args.archive_stop
    if args.archive_start < 0 or stop > len(archives) or args.archive_start >= stop:
        raise ValueError("archive range must be a non-empty subset of [0, 148)")
    return archives[args.archive_start:stop]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--archive-start", type=int, default=0)
    parser.add_argument("--archive-stop", type=int)
    parser.add_argument("--official-path", action="append", default=[])
    parser.add_argument("--legacy-receipt", type=Path, action="append", default=[])
    parser.add_argument("--legacy-census-root", type=Path)
    args = parser.parse_args()
    if len(args.git_commit) != 40 or any(c not in "0123456789abcdef" for c in args.git_commit):
        raise ValueError("--git-commit must be a lowercase 40-character commit hash")

    work_root = outside_repository(args.work_root, label="work_root")
    evidence_root = outside_repository(args.evidence_root, label="evidence_root")
    selected = select_archives(args)
    legacy = load_legacy_receipts(args.legacy_receipt)
    s3 = boto3.client("s3", region_name="us-east-1")

    completed = 0
    for archive in selected:
        receipt_path = archive_evidence_path(
            evidence_root, "receipts", archive
        )
        evidence_path = archive_evidence_path(
            evidence_root, "transfers", archive
        )
        cleanup_path = archive_evidence_path(
            evidence_root, "cleanup", archive
        )
        temporary = work_root.joinpath(*Path(archive.official_path).parts)

        if receipt_path.exists() and evidence_path.exists():
            receipt, evidence = validate_existing_pair(
                receipt_path, evidence_path, archive, s3=s3
            )
            cleanup_disposition = cleanup_temporary(
                temporary, cleanup_path, archive, receipt
            )
            summary = {
                "official_path": archive.official_path,
                "disposition": "verified-existing",
                "cleanup_disposition": cleanup_disposition,
                "eligible_count": evidence["census"]["eligible_count"],
                "excluded_count": evidence["census"]["excluded_count"],
            }
            print(json.dumps(summary, sort_keys=True), flush=True)
            completed += 1
            continue
        if receipt_path.exists() != evidence_path.exists():
            raise ValueError("Raw receipt and transfer evidence must appear together")

        identity = probe_http_object(
            archive.url, expected_size=archive.declared_bytes
        )
        legacy_receipt = legacy.get(archive.official_path)
        if legacy_receipt is not None:
            if args.legacy_census_root is None:
                raise ValueError("legacy receipt requires --legacy-census-root")
            verify_receipt_object(legacy_receipt, s3=s3, readback=True)
            census_path = args.legacy_census_root.joinpath(
                *Path(archive.official_path + ".census.json").parts
            )
            census = json.loads(census_path.read_text(encoding="utf-8"))
            validate_census(census, archive)
            receipt = legacy_receipt
            receipt_payload = json_bytes(receipt)
            s3_head = s3.head_object(
                Bucket=RAW_BUCKET,
                Key=raw_key(archive),
                VersionId=receipt["archive"]["version_id"],
            )
            evidence = transfer_evidence(
                archive,
                git_commit=args.git_commit,
                receipt_payload=receipt_payload,
                receipt=receipt,
                identity=identity,
                census=census,
                download_disposition="legacy-exact-version-reused",
                upload_disposition="legacy-exact-version-reused",
                s3_head=s3_head,
                readback_sha256=receipt["archive"]["sha256"],
            )
        else:
            sha256, download_disposition = download_verified_source(
                archive, identity, temporary
            )
            census = {
                "schema_version": CENSUS_SCHEMA,
                "task_id": "Task_305",
                "source_family": "tartanair_v2",
                "official_manifest": {
                    "official_path": archive.official_path,
                    "row": archive.row,
                },
                **local_census(temporary, archive),
                "status": "census-pass",
            }
            version_id, upload_disposition, s3_head, readback_sha256 = (
                upload_and_verify_raw(
                    temporary, archive, identity, sha256, s3=s3
                )
            )
            receipt = build_raw_receipt(
                archive, version_id=version_id, sha256=sha256
            )
            receipt_payload = json_bytes(receipt)
            evidence = transfer_evidence(
                archive,
                git_commit=args.git_commit,
                receipt_payload=receipt_payload,
                receipt=receipt,
                identity=identity,
                census=census,
                download_disposition=download_disposition,
                upload_disposition=upload_disposition,
                s3_head=s3_head,
                readback_sha256=readback_sha256,
            )

        write_new_or_same(receipt_path, receipt_payload)
        write_new_or_same(evidence_path, json_bytes(evidence))
        validate_existing_pair(receipt_path, evidence_path, archive, s3=s3)
        cleanup_disposition = cleanup_temporary(
            temporary, cleanup_path, archive, receipt
        )
        print(
            json.dumps(
                {
                    "official_path": archive.official_path,
                    "disposition": "created",
                    "cleanup_disposition": cleanup_disposition,
                    "eligible_count": evidence["census"]["eligible_count"],
                    "excluded_count": evidence["census"]["excluded_count"],
                    "raw_version_id": receipt["archive"]["version_id"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        completed += 1

    print(
        json.dumps(
            {
                "status": "ok",
                "selected_archive_count": len(selected),
                "completed_archive_count": completed,
                "external_service_mutations": True,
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
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
