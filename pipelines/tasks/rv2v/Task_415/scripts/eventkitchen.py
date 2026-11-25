#!/usr/bin/env python3
"""Task-ID-gated orchestration for sparse EventKitchen Gate B Validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from dulwich import porcelain
from dulwich.repo import Repo

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from src.pipeline.generation import (  # noqa: E402
    build_sample,
    build_sequence_census,
    sequence_source_from_extracted_root,
)
from src.pipeline.contract import TASK_ID, TASK_NAME, canonical_json, sha256_bytes  # noqa: E402
from src.pipeline.remote_zip import HTTPRangeSource, RemoteZipIndex  # noqa: E402
from src.pipeline.selection import select_validation  # noqa: E402
from src.pipeline.source_inventory import ARCHIVES, ARCHIVE_BY_SESSION, discover_sequences  # noqa: E402


def _load(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected one JSON object: {path}")
    return value


def _write_json_create_only(path: str | Path, value: dict[str, Any]) -> bool:
    destination = Path(path)
    expected = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if destination.exists():
        if not destination.is_file() or destination.read_text(encoding="utf-8") != expected:
            raise FileExistsError(f"create-only JSON collision: {destination}")
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        handle.write(expected)
    return False


def _archive_payload() -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema": "eventkitchen-official-archives/1",
        "archives": [item.to_dict() for item in ARCHIVES],
    }
    value["sha256"] = sha256_bytes(canonical_json(value))
    return value


def command_archives(args: argparse.Namespace) -> dict[str, Any]:
    payload = _archive_payload()
    if args.output:
        payload["resumed_verified_existing"] = _write_json_create_only(args.output, payload)
    return payload


def _load_official_index(session: str) -> tuple[Any, HTTPRangeSource, RemoteZipIndex]:
    try:
        archive = ARCHIVE_BY_SESSION[session]
    except KeyError as exc:
        raise ValueError(f"unknown EventKitchen v2 session: {session}") from exc
    source = HTTPRangeSource(archive.url)
    if source.size != archive.bytes:
        raise ValueError(
            f"official archive byte size drift for {session}: {source.size} != {archive.bytes}"
        )
    return archive, source, RemoteZipIndex.load(source)


def command_inventory_session(args: argparse.Namespace) -> dict[str, Any]:
    archive, source, index = _load_official_index(args.session)
    sequences = discover_sequences(index, archive.session)
    payload: dict[str, Any] = {
        "schema": "eventkitchen-session-central-directory/1",
        "archive": archive.to_dict(),
        "publisher_identity_probe": {
            "method": source.probe_method,
            "resolved_url": source.resolved_url,
            "content_length": source.size,
            "etag": source.etag,
        },
        "central_directory_member_count": len(index.members),
        "sequences": [
            {
                "sequence_key": sequence.sequence_key,
                "activity": sequence.activity,
                "archive_member_activity": sequence.archive_activity,
                "members": [
                    {
                        "path": member.name,
                        "central_directory_crc32": member.crc32_hex,
                        "compressed_bytes": member.compressed_size,
                        "uncompressed_bytes": member.uncompressed_size,
                        "compression_method": member.compression_method,
                    }
                    for member in sequence.members
                ],
            }
            for sequence in sequences
        ],
    }
    payload["central_directory_identity_sha256"] = sha256_bytes(canonical_json(payload))
    if args.output:
        payload["resumed_verified_existing"] = _write_json_create_only(args.output, payload)
    return payload


def command_extract_sequence(args: argparse.Namespace) -> dict[str, Any]:
    archive, source, index = _load_official_index(args.session)
    matches = [
        item for item in discover_sequences(index, args.session) if item.activity == args.activity
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one complete {args.session}/{args.activity} source sequence, found {len(matches)}"
        )
    sequence = matches[0]
    extraction_root = Path(args.output_root)
    receipts = []
    for member in sequence.members:
        receipt = index.extract_create_only(
            member.name,
            extraction_root / member.name,
            chunk_bytes=args.range_chunk_bytes,
        )
        receipt_value = receipt.to_dict()
        receipts.append(
            {
                "member": receipt_value["member"],
                "central_directory_crc32": receipt_value["central_directory_crc32"],
                "compressed_size": receipt_value["compressed_size"],
                "uncompressed_size": receipt_value["uncompressed_size"],
                "sha256": receipt_value["sha256"],
                "local_destination": receipt_value["destination"],
            }
        )
    payload: dict[str, Any] = {
        "schema": "eventkitchen-sparse-sequence-extraction/1",
        "archive": archive.to_dict(),
        "publisher_identity_probe": {
            "method": source.probe_method,
            "resolved_url": source.resolved_url,
            "content_length": source.size,
            "etag": source.etag,
        },
        "session": archive.session,
        "activity": args.activity,
        "archive_member_activity": sequence.archive_activity,
        "sequence_key": sequence.sequence_key,
        "split": archive.split,
        "extraction_root": str(extraction_root.resolve()),
        "members": receipts,
        "member_count": len(receipts),
        "all_central_directory_crc_verified": True,
        "sparse_member_only": True,
    }
    payload["source_identity_sha256"] = sha256_bytes(
        canonical_json(
            {
                "archive": payload["archive"],
                "sequence_key": payload["sequence_key"],
                "members": [
                    {key: item[key] for key in (
                        "member", "central_directory_crc32", "compressed_size",
                        "uncompressed_size", "sha256",
                    )}
                    for item in receipts
                ],
            }
        )
    )
    payload["resumed_verified_existing"] = _write_json_create_only(args.receipt, payload)
    return payload


def _source_from_receipt(receipt: dict[str, Any]):
    if receipt.get("schema") != "eventkitchen-sparse-sequence-extraction/1":
        raise ValueError("wrong sparse extraction receipt schema")
    archive = receipt["archive"]
    return sequence_source_from_extracted_root(
        extraction_root=receipt["extraction_root"],
        session=receipt["session"],
        activity=receipt["activity"],
        archive_activity=receipt.get("archive_member_activity", receipt["activity"]),
        split=receipt["split"],
        archive_filename=archive["filename"],
        archive_file_uuid=archive["file_uuid"],
        archive_bytes=int(archive["bytes"]),
        archive_publisher_md5=archive["publisher_md5"],
        member_receipts=receipt["members"],
    )


def command_census(args: argparse.Namespace) -> dict[str, Any]:
    source_receipt = _load(args.sequence_receipt)
    source = _source_from_receipt(source_receipt)
    payload = build_sequence_census(source)
    payload["source_identity_sha256"] = source_receipt["source_identity_sha256"]
    payload["resumed_verified_existing"] = _write_json_create_only(args.output, payload)
    return payload


def command_select(args: argparse.Namespace) -> dict[str, Any]:
    censuses = [_load(path) for path in args.census]
    payload = select_validation(censuses, sample_count=args.sample_count)
    payload["resumed_verified_existing"] = _write_json_create_only(args.output, payload)
    return payload


def _verify_clean_exact_commit(repo_root: Path, expected_commit: str) -> None:
    repository = Repo.discover(str(repo_root))
    head = repository.head().decode("ascii")
    if head != expected_commit:
        raise ValueError(f"fresh checkout head differs: {head} != {expected_commit}")
    status = porcelain.status(repository)
    if any(status.staged.values()) or status.unstaged or status.untracked:
        raise ValueError("formal generation checkout is not clean")


def command_build_validation(args: argparse.Namespace) -> dict[str, Any]:
    if args.task_id != TASK_ID:
        raise ValueError(f"formal generation task identity must equal {TASK_ID}")
    _verify_clean_exact_commit(Path(args.repo_root), args.expected_commit)
    selection = _load(args.selection)
    if selection.get("schema") != "eventkitchen-gate-b-selection/1":
        raise ValueError("wrong Gate B selection schema")
    source_receipts = [_load(path) for path in args.sequence_receipt]
    sources = {
        receipt["sequence_key"]: _source_from_receipt(receipt) for receipt in source_receipts
    }
    if len(sources) != len(source_receipts):
        raise ValueError("duplicate sequence receipt")
    results = []
    for sample in selection["samples"]:
        try:
            source = sources[sample["sequence_key"]]
        except KeyError as exc:
            raise ValueError(f"selection source receipt is absent: {sample['sequence_key']}") from exc
        results.append(
            build_sample(
                source=source,
                depth_start_index=int(sample["depth_start_index"]),
                task_id=args.task_id,
                sample_number=int(sample["sample_number"]),
                builder_commit=args.expected_commit,
                output_root=args.output_root,
                coverage_strata=sample["strata"],
                census_sha256=sample["sequence_census_sha256"],
                ffmpeg=args.ffmpeg,
            )
        )
    payload: dict[str, Any] = {
        "schema": "eventkitchen-validation-generation/1",
        "task_id": args.task_id,
        "task_name": TASK_NAME,
        "builder_commit": args.expected_commit,
        "selection_sha256": selection["selection_sha256"],
        "sample_count": len(results),
        "created_count": sum(not item["resumed_verified_existing"] for item in results),
        "resumed_verified_count": sum(item["resumed_verified_existing"] for item in results),
        "results": results,
    }
    payload["generation_identity_sha256"] = sha256_bytes(canonical_json(payload))
    payload["receipt_resumed_verified_existing"] = _write_json_create_only(args.receipt, payload)
    return payload


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    subparsers = result.add_subparsers(dest="command", required=True)
    archives = subparsers.add_parser("archives")
    archives.add_argument("--output", type=Path)
    archives.set_defaults(function=command_archives)

    inventory = subparsers.add_parser("inventory-session")
    inventory.add_argument("--session", required=True)
    inventory.add_argument("--output", type=Path)
    inventory.set_defaults(function=command_inventory_session)

    extract = subparsers.add_parser("extract-sequence")
    extract.add_argument("--session", required=True)
    extract.add_argument("--activity", required=True)
    extract.add_argument("--output-root", type=Path, required=True)
    extract.add_argument("--receipt", type=Path, required=True)
    extract.add_argument("--range-chunk-bytes", type=int, default=64 << 20)
    extract.set_defaults(function=command_extract_sequence)

    census = subparsers.add_parser("census")
    census.add_argument("--sequence-receipt", type=Path, required=True)
    census.add_argument("--output", type=Path, required=True)
    census.set_defaults(function=command_census)

    select = subparsers.add_parser("select")
    select.add_argument("--census", type=Path, action="append", required=True)
    select.add_argument("--sample-count", type=int, default=8)
    select.add_argument("--output", type=Path, required=True)
    select.set_defaults(function=command_select)

    build = subparsers.add_parser("build-validation")
    build.add_argument("--task-id", required=True)
    build.add_argument("--expected-commit", required=True)
    build.add_argument("--repo-root", type=Path, required=True)
    build.add_argument("--selection", type=Path, required=True)
    build.add_argument("--sequence-receipt", type=Path, action="append", required=True)
    build.add_argument("--output-root", type=Path, required=True)
    build.add_argument("--receipt", type=Path, required=True)
    build.add_argument("--ffmpeg", default="ffmpeg")
    build.set_defaults(function=command_build_validation)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    payload = args.function(args)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
