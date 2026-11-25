#!/usr/bin/env python3
"""Export Task 24 Validation or Final version history with an independent identity."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    prefix = parser.add_mutually_exclusive_group(required=True)
    prefix.add_argument("--validation-prefix")
    prefix.add_argument("--final-prefix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    supplied_prefix = args.validation_prefix or args.final_prefix
    parsed = urlparse(supplied_prefix)
    if parsed.scheme != "s3" or parsed.netloc != "__OMNI_RV2V_BUCKET__":
        raise ValueError("Validation prefix must use the __OMNI_RV2V_BUCKET__ bucket")
    prefix = parsed.path.lstrip("/").rstrip("/")
    validation_root = "validation/Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation/runs/"
    final_root = "final/taxonomy/Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation"
    if args.validation_prefix:
        if not prefix.startswith(validation_root) or not prefix.endswith("/gate-b"):
            raise ValueError("Validation prefix is not canonical Task 24 Gate B")
    elif prefix != final_root:
        raise ValueError("Final prefix is not canonical Task 24 Final")
    command = ["aws"]
    if args.aws_profile:
        command.extend(("--profile", args.aws_profile))
    command.extend(
        (
            "s3api",
            "list-object-versions",
            "--bucket",
            parsed.netloc,
            "--prefix",
            prefix + "/",
            "--region",
            args.region,
            "--output",
            "json",
        )
    )
    response = json.loads(
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    versions = [
        {
            "relative": item["Key"][len(prefix) + 1 :],
            "version_id": item["VersionId"],
            "is_latest": item["IsLatest"],
            "etag": item["ETag"],
            "bytes": item["Size"],
        }
        for item in response.get("Versions", [])
    ]
    versions.sort(key=lambda item: (item["relative"], item["version_id"]))
    report = {
        "schema_version": "rv2v-task24-version-inventory/1",
        "prefix": supplied_prefix,
        "all_version_count": len(versions),
        "latest_version_count": sum(item["is_latest"] is True for item in versions),
        "deletion_marker_count": len(response.get("DeleteMarkers", [])),
        "versions": versions,
        "verified_by": "independent-read-only-list-object-versions",
        "recorded_at_utc": utc_now(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
