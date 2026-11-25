#!/usr/bin/env python3
"""Materialize exact Task 311 annotations and selected composite-Raw videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import boto3
from botocore.config import Config as BotocoreConfig


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.composite_raw import (  # noqa: E402
    CompositeRawReader,
    load_inventory,
    materialize_object,
    parse_s3_uri,
)
from src.pipeline.source import NExTQASource  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402


EXPECTED_ACCOUNT = "__OMNI_AWS_ACCOUNT__"
ANNOTATION_PATHS = (
    "annotations/NExT-OE/train.csv",
    "annotations/NExT-OE/val.csv",
    "annotations/NExT-OE/test.csv",
    "annotations/NExT-QA/map_vid_vidorID.json",
)


def object_index(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    task_prefix = inventory["task_raw_prefix"].rstrip("/") + "/"
    _, prefix_key = parse_s3_uri(task_prefix)
    prefix_key += "/" if not prefix_key.endswith("/") else ""
    for item in inventory["objects"]:
        relative = item.get("relative_key")
        if not isinstance(relative, str) or not relative:
            raise ValueError("Raw object lacks relative_key")
        if item["key"] != prefix_key + relative:
            raise ValueError(f"Raw object key/relative_key mismatch: {relative}")
        if relative in result:
            raise ValueError(f"Duplicate Raw relative key: {relative}")
        result[relative] = item
    return result


def parse_indices(value: str) -> tuple[int, ...]:
    result = tuple(sorted(int(item.strip()) for item in value.split(",") if item.strip()))
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("indices must be unique non-negative integers")
    return result


def safe_destination(root: Path, logical_member: str) -> Path:
    pure = PurePosixPath(logical_member)
    if (
        pure.is_absolute()
        or ".." in pure.parts
        or len(pure.parts) != 3
        or pure.parts[0] != "NExTVideo"
        or pure.suffix != ".mp4"
    ):
        raise ValueError(f"Unsafe logical video member: {logical_member}")
    return root.joinpath(*pure.parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample-indices", type=parse_indices)
    selection.add_argument("--all-videos", action="store_true")
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--source-screening", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    inventory = load_inventory(args.raw_inventory.resolve())
    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    if session.client("sts").get_caller_identity()["Account"] != EXPECTED_ACCOUNT:
        raise ValueError("AWS account differs from frozen Task 311 source")
    s3 = session.client(
        "s3",
        config=BotocoreConfig(
            signature_version="s3v4",
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    dataset_root = args.dataset_root.resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)
    objects = object_index(inventory)
    records: list[dict[str, Any]] = []
    for relative in ANNOTATION_PATHS:
        record = objects.get(relative)
        if record is None:
            raise ValueError(f"Raw inventory lacks annotation: {relative}")
        status = materialize_object(s3, record, dataset_root / relative)
        records.append({"path": relative, "status": status, "sha256": record["sha256"]})

    source = NExTQASource(
        dataset_root,
        require_official_counts=True,
        require_media=False,
        source_screening=(
            None
            if args.source_screening is None
            else load_source_screening(
                args.source_screening.resolve(),
                raw_inventory=inventory,
            )
        ),
    )
    if args.all_videos:
        requested_members = {
            item["logical_member"] for item in inventory["videos"]
        }
    else:
        candidates = source.candidates()
        by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
        missing_indices = sorted(set(args.sample_indices) - set(by_ordinal))
        if missing_indices:
            raise ValueError(f"Unknown sample indices: {missing_indices}")
        requested_members = {
            by_ordinal[index].source_member for index in args.sample_indices
        }

    videos = {item["logical_member"]: item for item in inventory["videos"]}
    missing_members = sorted(requested_members - set(videos))
    if missing_members:
        raise ValueError(f"Raw registry lacks video members: {missing_members[:5]}")
    selected = [videos[member] for member in sorted(requested_members)]

    with CompositeRawReader(s3, inventory) as raw:
        for item in selected:
            status = raw.materialize_video(
                item,
                safe_destination(dataset_root, item["logical_member"]),
            )
            record = {
                "path": item["logical_member"],
                "backend": item["backend"],
                "status": status,
                "sha256": item["sha256"],
            }
            if item.get("archive_member") is not None:
                record["archive_member"] = item["archive_member"]
            records.append(record)

    report: dict[str, Any] = {
        "schema": "task311-composite-raw-materialization/1",
        "status": "PASS",
        "raw_inventory_sha256": inventory["inventory_sha256"],
        "selected_video_count": len(selected),
        "shared_video_count": sum(
            item["backend"] == "task309_shared_zip_member" for item in selected
        ),
        "supplement_video_count": sum(
            item["backend"] == "task311_supplement_object" for item in selected
        ),
        "created_count": sum(item["status"] == "CREATED" for item in records),
        "skipped_exact_count": sum(item["status"] == "SKIPPED_EXACT" for item in records),
        "records": sorted(records, key=lambda item: item["path"]),
    }
    report["report_sha256"] = hashlib.sha256(
        json.dumps(
            report,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    payload = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"
    output = args.report.resolve()
    if output.exists():
        if output.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as target:
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "schema",
                    "status",
                    "selected_video_count",
                    "shared_video_count",
                    "supplement_video_count",
                    "created_count",
                    "skipped_exact_count",
                    "report_sha256",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
