#!/usr/bin/env python3
"""Inventory the sealed BSCV Raw archives without extracting the 2 TB release."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator


SCHEMA = "task357-bscv-archive-inventory-shard/1"
RECEIPT_SCHEMA = "task357-bscv-complete-upstream-transfer-receipt/1"
FRAME_ROLES = {
    "BSC_JPEGImages",
    "GT_JPEGImages",
    "JPEGImages",
    "masks",
    "Annotations",
    "GT_masks",
    "BSC_mvs",
    "Diff",
}
KNOWN_ROLES = FRAME_ROLES | {"BSC_h264", "GT_h264"}
NUMBERED_FRAME = re.compile(r"^(\d{5})\.(jpg|png|npz)$")


@dataclass(frozen=True)
class RawObject:
    relative_path: str
    key: str
    size_bytes: int
    sha256: str
    version_id: str


@dataclass(frozen=True)
class ArchiveGroup:
    group_id: str
    archive_format: str
    objects: tuple[RawObject, ...]


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def load_receipt(path: Path) -> tuple[dict[str, Any], tuple[RawObject, ...]]:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError("transfer receipt must be an object")
    if receipt.get("schema_version") != RECEIPT_SCHEMA:
        raise ValueError(f"transfer receipt must use {RECEIPT_SCHEMA}")
    records = receipt.get("objects")
    if not isinstance(records, list) or not records:
        raise ValueError("transfer receipt objects must be non-empty")
    objects: list[RawObject] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get("status") != "complete":
            raise ValueError(f"objects[{index}] is not a completed transfer")
        relative_path = _require_string(
            record.get("relative_path"), f"objects[{index}].relative_path"
        )
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts:
            raise ValueError(f"objects[{index}].relative_path is unsafe")
        size_bytes = record.get("size_bytes")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0:
            raise ValueError(f"objects[{index}].size_bytes must be positive")
        digest = _require_string(record.get("sha256"), f"objects[{index}].sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"objects[{index}].sha256 is invalid")
        objects.append(
            RawObject(
                relative_path=relative_path,
                key=_require_string(record.get("key"), f"objects[{index}].key"),
                size_bytes=size_bytes,
                sha256=digest,
                version_id=_require_string(
                    record.get("version_id"), f"objects[{index}].version_id"
                ),
            )
        )
    if len(objects) != receipt.get("file_count"):
        raise ValueError("receipt file_count disagrees with objects")
    if sum(item.size_bytes for item in objects) != receipt.get("total_bytes"):
        raise ValueError("receipt total_bytes disagrees with objects")
    return receipt, tuple(objects)


def logical_groups(objects: Iterable[RawObject]) -> tuple[ArchiveGroup, ...]:
    materialized = tuple(objects)
    by_path = {item.relative_path: item for item in materialized}
    if len(by_path) != len(materialized):
        raise ValueError("duplicate relative_path in transfer receipt")
    consumed: set[str] = set()
    groups: list[ArchiveGroup] = []
    for relative_path in sorted(by_path, key=lambda value: value.encode("utf-8")):
        if relative_path in consumed:
            continue
        item = by_path[relative_path]
        if relative_path.endswith(".tar.gz.partaa"):
            base = relative_path[: -len(".partaa")]
            second_path = base + ".partab"
            if second_path not in by_path:
                raise ValueError(f"split archive is missing partab: {base}")
            second = by_path[second_path]
            consumed.update((relative_path, second_path))
            groups.append(ArchiveGroup(base, "tar.gz", (item, second)))
        elif relative_path.endswith(".partab"):
            raise ValueError(f"orphan split archive part: {relative_path}")
        elif relative_path.endswith(".tar.gz"):
            consumed.add(relative_path)
            groups.append(ArchiveGroup(relative_path, "tar.gz", (item,)))
        elif relative_path.endswith(".zip"):
            consumed.add(relative_path)
            groups.append(ArchiveGroup(relative_path, "zip", (item,)))
        else:
            raise ValueError(f"unsupported Raw archive format: {relative_path}")
    return tuple(groups)


def _aws_json(arguments: list[str]) -> dict[str, Any]:
    result = subprocess.run(
        ["aws", *arguments], text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "AWS CLI request failed")
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise RuntimeError("AWS CLI returned a non-object response")
    return value


def verify_current_objects(bucket: str, objects: Iterable[RawObject]) -> None:
    for item in objects:
        head = _aws_json(
            ["s3api", "head-object", "--bucket", bucket, "--key", item.key]
        )
        if head.get("ContentLength") != item.size_bytes:
            raise RuntimeError(f"current S3 size differs from receipt: {item.key}")
        if head.get("VersionId") != item.version_id:
            raise RuntimeError(f"current S3 version differs from receipt: {item.key}")


def _tar_names(bucket: str, group: ArchiveGroup) -> Iterator[str]:
    producers = []
    for item in group.objects:
        uri = f"s3://{bucket}/{item.key}"
        producers.append(
            "aws s3 cp " + shlex.quote(uri) + " - --only-show-errors"
        )
    shell_command = "( " + "; ".join(producers) + " ) | tar -tzf -"
    process = subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", shell_command],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            yield line.rstrip("\n")
    finally:
        process.stdout.close()
    stderr = process.stderr.read() if process.stderr is not None else ""
    return_code = process.wait()
    if return_code:
        raise RuntimeError(
            f"archive stream failed for {group.group_id}: {stderr.strip()}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _zip_names(bucket: str, group: ArchiveGroup) -> Iterator[str]:
    if len(group.objects) != 1:
        raise ValueError("zip archives cannot be split")
    item = group.objects[0]
    with tempfile.TemporaryDirectory(prefix="task357-zip-") as temporary_name:
        archive = Path(temporary_name) / "source.zip"
        result = subprocess.run(
            [
                "aws",
                "s3",
                "cp",
                f"s3://{bucket}/{item.key}",
                str(archive),
                "--only-show-errors",
            ],
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"zip download failed: {item.key}")
        if archive.stat().st_size != item.size_bytes:
            raise RuntimeError(f"downloaded zip size differs from receipt: {item.key}")
        if _sha256_file(archive) != item.sha256:
            raise RuntimeError(f"downloaded zip SHA-256 differs from receipt: {item.key}")
        with zipfile.ZipFile(archive) as handle:
            bad_member = handle.testzip()
            if bad_member is not None:
                raise RuntimeError(f"zip CRC failed: {bad_member}")
            for info in handle.infolist():
                yield info.filename


def _sequence_record() -> dict[str, Any]:
    return {
        "file_count": 0,
        "first_name": None,
        "last_name": None,
        "extensions": collections.Counter(),
        "numbered_frame_count": 0,
        "numbered_min": None,
        "numbered_max": None,
        "noncanonical_name_count": 0,
    }


def _observe_sequence(record: dict[str, Any], name: str) -> None:
    record["file_count"] += 1
    if record["first_name"] is None or name.encode("utf-8") < record["first_name"].encode("utf-8"):
        record["first_name"] = name
    if record["last_name"] is None or name.encode("utf-8") > record["last_name"].encode("utf-8"):
        record["last_name"] = name
    suffix = PurePosixPath(name).suffix.lower() or "<none>"
    record["extensions"][suffix] += 1
    match = NUMBERED_FRAME.fullmatch(name)
    if match:
        number = int(match.group(1))
        record["numbered_frame_count"] += 1
        current_min = record["numbered_min"]
        current_max = record["numbered_max"]
        record["numbered_min"] = number if current_min is None else min(current_min, number)
        record["numbered_max"] = number if current_max is None else max(current_max, number)
    else:
        record["noncanonical_name_count"] += 1


def inspect_group(bucket: str, group: ArchiveGroup) -> dict[str, Any]:
    verify_current_objects(bucket, group.objects)
    started = time.time()
    member_digest = hashlib.sha256()
    member_count = file_count = directory_count = invalid_path_count = 0
    role_roots: dict[str, dict[str, Any]] = {}
    unclassified_count = 0
    unclassified_examples: list[str] = []
    names = _tar_names(bucket, group) if group.archive_format == "tar.gz" else _zip_names(bucket, group)
    for name in names:
        member_count += 1
        member_digest.update(name.encode("utf-8") + b"\n")
        is_directory = name.endswith("/")
        if is_directory:
            directory_count += 1
            continue
        file_count += 1
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            invalid_path_count += 1
            continue
        role_position = next(
            (index for index, value in enumerate(path.parts) if value in KNOWN_ROLES),
            None,
        )
        if role_position is None:
            unclassified_count += 1
            if len(unclassified_examples) < 200:
                unclassified_examples.append(name)
        else:
            role = path.parts[role_position]
            root = PurePosixPath(*path.parts[:role_position]).as_posix()
            root_record = role_roots.setdefault(
                root,
                {"roles": {}},
            )
            role_record = root_record["roles"].setdefault(
                role,
                {"file_count": 0, "direct_files": [], "sequences": {}},
            )
            role_record["file_count"] += 1
            remainder = path.parts[role_position + 1 :]
            if role in FRAME_ROLES and len(remainder) >= 2:
                sequence = remainder[0]
                leaf = PurePosixPath(*remainder[1:]).as_posix()
                sequence_record = role_record["sequences"].setdefault(
                    sequence, _sequence_record()
                )
                _observe_sequence(sequence_record, leaf)
            elif len(role_record["direct_files"]) < 200:
                role_record["direct_files"].append(PurePosixPath(*remainder).as_posix())
        if member_count % 100_000 == 0:
            elapsed = max(time.time() - started, 0.001)
            print(
                f"{group.group_id}: members={member_count} rate={member_count / elapsed:.0f}/s",
                file=sys.stderr,
                flush=True,
            )
    verify_current_objects(bucket, group.objects)
    for root_record in role_roots.values():
        for role_record in root_record["roles"].values():
            role_record["sequences"] = dict(
                sorted(
                    role_record["sequences"].items(),
                    key=lambda item: item[0].encode("utf-8"),
                )
            )
            for sequence_record in role_record["sequences"].values():
                sequence_record["extensions"] = dict(
                    sorted(sequence_record["extensions"].items())
                )
            role_record["sequence_count"] = len(role_record["sequences"])
    return {
        "group_id": group.group_id,
        "archive_format": group.archive_format,
        "objects": [item.__dict__ for item in group.objects],
        "compressed_size_bytes": sum(item.size_bytes for item in group.objects),
        "member_count": member_count,
        "file_count": file_count,
        "directory_count": directory_count,
        "invalid_path_count": invalid_path_count,
        "member_name_sha256": member_digest.hexdigest(),
        "unclassified_file_count": unclassified_count,
        "unclassified_examples": unclassified_examples,
        "role_roots": dict(
            sorted(role_roots.items(), key=lambda item: item[0].encode("utf-8"))
        ),
        "elapsed_seconds": round(time.time() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--group", action="append", dest="groups")
    parser.add_argument("--group-index", action="append", type=int, dest="group_indices")
    parser.add_argument("--list-groups", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt, objects = load_receipt(args.receipt)
    groups = logical_groups(objects)
    if args.list_groups:
        for index, group in enumerate(groups):
            print(f"{index}\t{group.group_id}\t{sum(item.size_bytes for item in group.objects)}")
        return
    if not args.output:
        parser.error("--output is required unless --list-groups is used")
    if args.groups and args.group_indices:
        parser.error("--group and --group-index are mutually exclusive")
    if args.group_indices:
        if len(set(args.group_indices)) != len(args.group_indices):
            parser.error("--group-index values must be unique")
        if any(index < 0 or index >= len(groups) for index in args.group_indices):
            parser.error("--group-index is out of range")
        selected_ids = {groups[index].group_id for index in args.group_indices}
    else:
        selected_ids = set(args.groups or (group.group_id for group in groups))
    selected = tuple(group for group in groups if group.group_id in selected_ids)
    unknown = selected_ids - {group.group_id for group in selected}
    if unknown:
        parser.error("unknown --group values: " + ", ".join(sorted(unknown)))
    report = {
        "schema_version": SCHEMA,
        "source_receipt_sha256": receipt["receipt_sha256"],
        "source_manifest_sha256": receipt["source_manifest_sha256"],
        "bucket": args.bucket,
        "selected_group_count": len(selected),
        "groups": [inspect_group(args.bucket, group) for group in selected],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "groups"}, sort_keys=True))


if __name__ == "__main__":
    main()
