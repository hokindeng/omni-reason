#!/usr/bin/env python3
"""Materialize exact Task 627 Raw versions needed by a generation cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.raw import materialize_raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-manifest-s3-uri", required=True)
    parser.add_argument("--raw-manifest-version-id", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--candidate-indices", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    indices = [int(value) for value in args.candidate_indices.split(",")]
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    report = materialize_raw(
        session.client("s3"), args.raw_manifest_s3_uri,
        args.raw_manifest_version_id, args.destination, indices,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
