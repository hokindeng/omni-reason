#!/usr/bin/env python3
"""Capture current version IDs for the exact Task 37 ChronoMagic Raw prefix."""

from __future__ import annotations

import argparse
import json
import subprocess


PREFIX = "raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/chronomagic-cc-by-4-v1/"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = json.loads(subprocess.check_output([
        "aws", "s3api", "list-object-versions", "--bucket", "__OMNI_TV2V_BUCKET__", "--prefix", PREFIX,
        "--output", "json",
    ]))
    versions = {}
    for row in payload.get("Versions", []):
        if row.get("IsLatest"):
            relative = row["Key"][len("raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"):]
            versions[relative] = row["VersionId"]
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(versions, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"latest_version_count": len(versions)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
