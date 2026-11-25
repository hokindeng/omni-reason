#!/usr/bin/env python3
"""Selectively create missing exact Task 309 shared video Raw archives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stage_raw import (  # noqa: E402
    EXPECTED_ACCOUNT,
    VIDOR_VIDEO_ARCHIVES,
    clean_git_head,
    parse_s3_prefix,
    verify_shared_archives,
    write_json_same_or_fail,
)
from src.pipeline.config import SHARED_VIDEO_RAW_S3_PREFIX  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument(
        "--archive",
        action="append",
        required=True,
        choices=[item[0] for item in VIDOR_VIDEO_ARCHIVES],
    )
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if len(args.archive) != len(set(args.archive)):
        parser.error("--archive values must be unique")
    return args


def main() -> int:
    args = parse_args()
    commit = clean_git_head(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("Clean checkout differs from --expected-commit")
    specs_by_name = {item[0]: item for item in VIDOR_VIDEO_ARCHIVES}
    selected = tuple(specs_by_name[name] for name in args.archive)
    bucket, prefix = parse_s3_prefix(SHARED_VIDEO_RAW_S3_PREFIX)
    plan = {
        "schema": "task311-selective-shared-raw-bootstrap/1",
        "status": "PLAN_ONLY" if not args.apply else "APPLYING",
        "raw_intake_commit": commit,
        "shared_video_raw_prefix": SHARED_VIDEO_RAW_S3_PREFIX.rstrip("/") + "/",
        "archives": [
            {
                "name": name,
                "bytes": size,
                "sha256": digest,
                "s3_uri": f"s3://{bucket}/{prefix}{name}",
            }
            for name, size, digest in selected
        ],
    }
    if not args.apply:
        print(json.dumps(plan, sort_keys=True))
        return 0

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    if session.client("sts", region_name=args.region).get_caller_identity()[
        "Account"
    ] != EXPECTED_ACCOUNT:
        raise ValueError("AWS account differs from frozen Task 311 destination")
    s3 = session.client(
        "s3",
        region_name=args.region,
        config=BotocoreConfig(
            signature_version="s3v4",
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    location = s3.get_bucket_location(Bucket=bucket).get("LocationConstraint")
    if (location or "us-east-1") != args.region:
        raise ValueError("Shared Raw bucket region differs")
    if s3.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise ValueError("Shared Raw bucket versioning must be Enabled")
    records_by_name = verify_shared_archives(
        s3,
        bucket=bucket,
        shared_prefix=prefix,
        work_dir=args.work_dir.resolve(),
        bootstrap_missing=True,
        intake_commit=commit,
        archive_specs=selected,
    )
    receipt = {
        **plan,
        "status": "PASS",
        "archive_count": len(selected),
        "archives": [records_by_name[name] for name in args.archive],
    }
    write_json_same_or_fail(args.receipt.resolve(), receipt)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "archive_count": receipt["archive_count"],
                "version_ids": [
                    record["version_id"] for record in receipt["archives"]
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
