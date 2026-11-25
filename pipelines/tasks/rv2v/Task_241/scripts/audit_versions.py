#!/usr/bin/env python3
"""Export Task 241 Final version history with an independent read-only identity."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import FINAL_URI, FULL_VERSION_INVENTORY_SCHEMA  # noqa: E402
from src.pipeline.publication import validate_final_prefix  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-prefix", default=FINAL_URI)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bucket, prefix = validate_final_prefix(args.final_prefix)
    command = ["aws"]
    if args.aws_profile:
        command.extend(("--profile", args.aws_profile))
    command.extend((
        "s3api", "list-object-versions", "--bucket", bucket,
        "--prefix", prefix + "/", "--region", args.region, "--output", "json",
    ))
    response = json.loads(
        subprocess.run(command, check=True, capture_output=True, text=True).stdout
    )
    versions = [{
        "relative": item["Key"][len(prefix) + 1 :],
        "version_id": item["VersionId"],
        "is_latest": item["IsLatest"],
        "etag": item["ETag"],
        "bytes": item["Size"],
    } for item in response.get("Versions", [])]
    versions.sort(key=lambda row: (row["relative"], row["version_id"]))
    markers = [{
        "relative": item["Key"][len(prefix) + 1 :],
        "version_id": item["VersionId"],
        "is_latest": item["IsLatest"],
    } for item in response.get("DeleteMarkers", [])]
    markers.sort(key=lambda row: (row["relative"], row["version_id"]))
    report = {
        "schema_version": FULL_VERSION_INVENTORY_SCHEMA,
        "prefix": args.final_prefix,
        "all_version_count": len(versions),
        "latest_version_count": sum(row["is_latest"] is True for row in versions),
        "deletion_marker_count": len(markers),
        "versions": versions,
        "delete_markers": markers,
        "verified_by": "independent-read-only-list-object-versions",
        "recorded_at_utc": utc_now(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("versions", "delete_markers")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
