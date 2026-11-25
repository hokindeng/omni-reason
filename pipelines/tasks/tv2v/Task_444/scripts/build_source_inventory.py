#!/usr/bin/env python3
"""Build an exact-version Task 444 inventory from RefVideo-6M ZIP shards."""

from __future__ import annotations

import argparse
import binascii
import concurrent.futures
import gzip
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (
    BUCKET,
    DIRECTION_PARSER,
    EXPECTED_ARCHIVES,
    EXPECTED_ZIP_BYTES,
    INVENTORY_BUILDER,
    INVENTORY_SCHEMA,
    INVENTORY_SCOPE_FULL,
    INVENTORY_SCOPE_LOCAL,
    PROMPT_POLICY,
    RAW_PREFIX,
    SOURCE_REVISION,
)
from src.pipeline.direction import (
    normalize_instruction,
    parse_direction,
    reference_sha256,
)
from src.pipeline.inventory import canonical_digest
from src.pipeline.s3_source import (
    LOCAL_HEADER,
    LOCAL_SIGNATURE,
    make_s3_client,
)


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def archive_indices(value: str) -> frozenset[int]:
    selected: set[int] = set()
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise argparse.ArgumentTypeError("archive range is reversed")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(token))
    if not selected or min(selected) < 0:
        raise argparse.ArgumentTypeError("archive indices must be non-negative")
    return frozenset(selected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=positive_int, default=16)
    parser.add_argument("--member-workers", type=positive_int, default=8)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="optional create-only per-shard checkpoints for interruption-safe resume",
    )
    parser.add_argument(
        "--archive-indices",
        type=archive_indices,
        help="local inspection only, for example 100 or 90-110",
    )
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def _archive_number(key: str) -> int:
    match = re.fullmatch(r"(.*/)(\d+)\.zip", key)
    if match is None:
        raise ValueError(f"unexpected RefVideo-6M archive key: {key}")
    return int(PurePosixPath(key).stem)


def list_latest_archives(client) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=RAW_PREFIX):
        for item in page.get("Versions", []):
            key = item["Key"]
            if item.get("IsLatest") and key.endswith(".zip"):
                latest[key] = {
                    "key": key,
                    "version_id": item["VersionId"],
                    "etag": item["ETag"].strip('"'),
                    "size": int(item["Size"]),
                }
    return sorted(latest.values(), key=lambda item: _archive_number(item["key"]))


class S3Seek(io.RawIOBase):
    def __init__(self, client, archive: dict[str, Any]) -> None:
        self.client = client
        self.archive = archive
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        size = int(self.archive["size"])
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = size + offset
        else:
            raise ValueError("invalid seek mode")
        if position < 0:
            raise ValueError("negative seek")
        self.position = position
        return position

    def read(self, count: int = -1) -> bytes:
        size = int(self.archive["size"])
        if self.position >= size:
            return b""
        if count < 0:
            count = size - self.position
        if count == 0:
            return b""
        end = min(size - 1, self.position + count - 1)
        payload = _range(self.client, self.archive, self.position, end)
        self.position += len(payload)
        return payload


def _range(client, archive: dict[str, Any], start: int, end: int) -> bytes:
    last_error: Exception | None = None
    for attempt in range(8):
        body = None
        try:
            response = client.get_object(
                Bucket=BUCKET,
                Key=archive["key"],
                VersionId=archive["version_id"],
                Range=f"bytes={start}-{end}",
            )
            body = response["Body"]
            payload = body.read()
            if len(payload) != end - start + 1:
                raise OSError("short Task 444 source range")
            return payload
        except (BotoCoreError, ClientError, OSError) as error:
            last_error = error
            if attempt + 1 < 8:
                time.sleep(min(0.25 * (2**attempt), 5.0))
        finally:
            if body is not None:
                body.close()
    raise RuntimeError(
        f"Task 444 source range failed for {archive['key']}:{start}-{end}"
    ) from last_error


def _member_record(info: zipfile.ZipInfo) -> dict[str, Any]:
    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 0x9:
        raise ValueError(
            f"member is not direct-read unencrypted ZIP_STORED: {info.filename}"
        )
    if info.file_size <= 0 or info.compress_size != info.file_size:
        raise ValueError(f"invalid stored member size: {info.filename}")
    return {
        "name": info.filename,
        "header_offset": int(info.header_offset),
        "size": int(info.file_size),
        "crc32": int(info.CRC),
    }


def read_stored_member(client, archive: dict[str, Any], info: zipfile.ZipInfo) -> bytes:
    guessed_header = (
        LOCAL_HEADER.size + len(info.filename.encode("utf-8")) + len(info.extra)
    )
    payload = _range(
        client,
        archive,
        info.header_offset,
        info.header_offset + guessed_header + info.file_size - 1,
    )
    values = LOCAL_HEADER.unpack(payload[: LOCAL_HEADER.size])
    signature, _version, flags, compression = values[:4]
    crc32, compressed_size, uncompressed_size, name_length, extra_length = values[6:]
    if signature != LOCAL_SIGNATURE or flags & 0x1 or compression != zipfile.ZIP_STORED:
        raise ValueError(f"invalid local ZIP header: {info.filename}")
    if (
        crc32 != info.CRC
        or compressed_size != info.compress_size
        or uncompressed_size != info.file_size
    ):
        raise ValueError(f"central/local ZIP identity differs: {info.filename}")
    data_offset = LOCAL_HEADER.size + name_length + extra_length
    body = payload[data_offset : data_offset + info.file_size]
    if len(body) != info.file_size:
        body = _range(
            client,
            archive,
            info.header_offset + data_offset,
            info.header_offset + data_offset + info.file_size - 1,
        )
    if binascii.crc32(body) & 0xFFFFFFFF != info.CRC:
        raise ValueError(f"ZIP member CRC differs: {info.filename}")
    return body


def inspect_prompt(
    client,
    archive: dict[str, Any],
    infos: dict[str, zipfile.ZipInfo],
    prompt_info: zipfile.ZipInfo,
) -> tuple[str, dict[str, Any] | None]:
    try:
        record = json.loads(read_stored_member(client, archive, prompt_info))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return "invalid_prompt_records", None
    instructions = record.get("instructions")
    relight = (
        isinstance(instructions, list)
        and len(instructions) == 1
        and isinstance(instructions[0], str)
        and instructions[0].strip().casefold().startswith("relight ")
    )
    if not relight:
        return "non_relight_records", None
    reference_name = record.get("img_ref_path")
    if not reference_name:
        return "relight_without_reference", None
    if (
        record.get("img_bbox_path") is not None
        or record.get("img_circle_path") is not None
    ):
        return "relight_with_other_spatial_reference", None
    input_name = record.get("src_video_path")
    target_name = record.get("tgt_video_path")
    required = (reference_name, input_name, target_name)
    if not all(isinstance(name, str) and name in infos for name in required):
        return "relight_missing_member", None
    try:
        reference_body = read_stored_member(client, archive, infos[reference_name])
        direction = parse_direction(reference_body)
        prompt = normalize_instruction(instructions[0], direction)
        member_records = {
            "prompt_member": _member_record(prompt_info),
            "reference_member": _member_record(infos[reference_name]),
            "input_member": _member_record(infos[input_name]),
            "target_member": _member_record(infos[target_name]),
        }
    except (KeyError, TypeError, ValueError):
        return "relight_invalid_direction_or_member", None
    source_id = prompt_info.filename[: -len("_prompt.txt")]
    return (
        "eligible_candidates",
        {
            "source_id": source_id,
            "archive_key": archive["key"],
            **member_records,
            "reference_sha256": reference_sha256(reference_body),
            "raw_instruction": instructions[0],
            "prompt": prompt,
            "direction": direction.as_dict(),
        },
    )


def inspect_archive(
    client, archive: dict[str, Any], member_workers: int
) -> dict[str, Any]:
    with zipfile.ZipFile(S3Seek(client, archive)) as source:
        infos = {info.filename: info for info in source.infolist() if not info.is_dir()}
    prompts = sorted(
        (info for info in infos.values() if info.filename.endswith("_prompt.txt")),
        key=lambda info: info.filename,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=member_workers) as executor:
        inspected = executor.map(
            lambda prompt: inspect_prompt(client, archive, infos, prompt), prompts
        )
        results = list(inspected)
    candidates = []
    counts = Counter({"prompt_records": len(prompts)})
    direction_counts = Counter()
    angles = []
    for status, candidate in results:
        counts[status] += 1
        if status.startswith("relight_") or status == "eligible_candidates":
            counts["relight_records"] += 1
        if candidate is None:
            continue
        candidates.append(candidate)
        direction = candidate["direction"]
        direction_counts[direction["descriptor"]] += 1
        angles.append(direction["angle_degrees"])
    return {
        "archive": archive,
        "candidates": candidates,
        "counts": dict(counts),
        "direction_counts": dict(direction_counts),
        "angle_min": min(angles) if angles else None,
        "angle_max": max(angles) if angles else None,
    }


def _gzip_json(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    output = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
        compressed.write(encoded)
    return output.getvalue()


def _checkpoint_payload(
    archive: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    payload = {
        "schema_version": "task444-refvideo6m-shard-checkpoint/1",
        "inventory_builder": INVENTORY_BUILDER,
        "source_revision": SOURCE_REVISION,
        "prompt_policy": PROMPT_POLICY,
        "direction_parser": DIRECTION_PARSER,
        "archive": archive,
        "report": report,
    }
    payload["checkpoint_digest"] = canonical_digest(payload)
    return payload


def _load_checkpoint(path: Path, archive: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(gzip.decompress(path.read_bytes()))
    unsigned = dict(value)
    observed_digest = unsigned.pop("checkpoint_digest", None)
    if observed_digest != canonical_digest(unsigned):
        raise ValueError(f"Task 444 checkpoint digest differs: {path}")
    if (
        value.get("schema_version") != "task444-refvideo6m-shard-checkpoint/1"
        or value.get("inventory_builder") != INVENTORY_BUILDER
        or value.get("source_revision") != SOURCE_REVISION
        or value.get("prompt_policy") != PROMPT_POLICY
        or value.get("direction_parser") != DIRECTION_PARSER
        or value.get("archive") != archive
        or value.get("report", {}).get("archive") != archive
    ):
        raise ValueError(f"Task 444 checkpoint identity differs: {path}")
    return value["report"]


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(_gzip_json(payload))
    try:
        os.link(temporary, path)
    except FileExistsError:
        _load_checkpoint(path, payload["archive"])
    finally:
        temporary.unlink(missing_ok=True)


def inspect_or_load_archive(
    archive: dict[str, Any],
    member_workers: int,
    checkpoint_dir: Path | None,
    profile: str | None,
    region: str,
) -> tuple[dict[str, Any], bool]:
    checkpoint = None
    if checkpoint_dir is not None:
        checkpoint = (
            checkpoint_dir / f"archive_{_archive_number(archive['key']):05d}.json.gz"
        )
        if checkpoint.is_file():
            return _load_checkpoint(checkpoint, archive), True
    client = make_s3_client(profile=profile, region=region)
    report = inspect_archive(client, archive, member_workers)
    if checkpoint is not None:
        _write_checkpoint(checkpoint, _checkpoint_payload(archive, report))
    return report, False


def write_inventory(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(_gzip_json(payload))


def main() -> None:
    args = parse_args()
    if args.workers > 64 or args.member_workers > 32:
        raise ValueError("--workers must be at most 64 and --member-workers at most 32")
    if args.workers * args.member_workers > 128:
        raise ValueError("archive/member worker product must be at most 128")
    client = make_s3_client(profile=args.profile, region=args.region)
    all_archives = list_latest_archives(client)
    archive_numbers = [_archive_number(item["key"]) for item in all_archives]
    if (
        len(all_archives) != EXPECTED_ARCHIVES
        or sum(item["size"] for item in all_archives) != EXPECTED_ZIP_BYTES
        or archive_numbers != list(range(EXPECTED_ARCHIVES))
    ):
        raise ValueError(
            "Task 444 current ZIP roster differs from the pinned Raw census"
        )
    selected = all_archives
    if args.archive_indices is not None:
        selected = [
            item
            for item in all_archives
            if _archive_number(item["key"]) in args.archive_indices
        ]
        observed = {_archive_number(item["key"]) for item in selected}
        if observed != set(args.archive_indices):
            raise ValueError("one or more requested archive indices are absent")
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir else None
    reports = []
    resumed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(
                inspect_or_load_archive,
                item,
                args.member_workers,
                checkpoint_dir,
                args.profile,
                args.region,
            ): item
            for item in selected
        }
        for completed, future in enumerate(
            concurrent.futures.as_completed(pending), start=1
        ):
            report, reused = future.result()
            reports.append(report)
            resumed += int(reused)
            print(
                f"inventory progress {completed}/{len(selected)} "
                f"archive={_archive_number(report['archive']['key'])} "
                f"checkpoint={'reused' if reused else 'written' if checkpoint_dir else 'off'}",
                file=sys.stderr,
                flush=True,
            )
    reports.sort(key=lambda item: _archive_number(item["archive"]["key"]))
    candidates = sorted(
        (candidate for report in reports for candidate in report["candidates"]),
        key=lambda item: (_archive_number(item["archive_key"]), item["source_id"]),
    )
    for index, candidate in enumerate(candidates):
        candidate["index"] = index
    if len({item["source_id"] for item in candidates}) != len(candidates):
        raise ValueError("duplicate Task 444 source IDs across archives")
    counts = Counter()
    direction_counts = Counter()
    angles = []
    for report in reports:
        counts.update(report["counts"])
        direction_counts.update(report["direction_counts"])
        if report["angle_min"] is not None:
            angles.extend((report["angle_min"], report["angle_max"]))
    complete = args.archive_indices is None and len(selected) == len(all_archives)
    payload: dict[str, Any] = {
        "schema_version": INVENTORY_SCHEMA,
        "inventory_builder": INVENTORY_BUILDER,
        "source_revision": SOURCE_REVISION,
        "raw_prefix": RAW_PREFIX,
        "prompt_policy": PROMPT_POLICY,
        "direction_parser": DIRECTION_PARSER,
        "inventory_scope": (
            INVENTORY_SCOPE_FULL if complete else INVENTORY_SCOPE_LOCAL
        ),
        "complete": complete,
        "full_generation_eligible": complete,
        "archives": selected,
        "candidates": candidates,
        "stats": {
            "all_current_zip_archives": len(all_archives),
            "scanned_zip_archives": len(selected),
            **dict(sorted(counts.items())),
            "eligible_candidates": len(candidates),
            "direction_counts": dict(sorted(direction_counts.items())),
            "direction_angle_min": min(angles) if angles else None,
            "direction_angle_max": max(angles) if angles else None,
        },
    }
    payload["inventory_digest"] = canonical_digest(payload)
    write_inventory(args.output.resolve(), payload)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output.resolve()),
                "complete": complete,
                "inventory_digest": payload["inventory_digest"],
                "checkpoint_reports_reused": resumed,
                "stats": payload["stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
