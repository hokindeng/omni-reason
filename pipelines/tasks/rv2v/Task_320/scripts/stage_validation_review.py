#!/usr/bin/env python3
"""Stage the exact audited Validation versions on EC2 for restricted review."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import boto3

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))

from pipeline.reference_contract import validate_reference_bundle  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--readback", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    audit = json.loads(args.readback.read_text(encoding="utf-8"))
    if audit.get("schema_version") != "task320-gate-b-validation-readback/1":
        raise ValueError("Validation readback schema differs")
    prefix = audit["validation_prefix"].replace("s3://__OMNI_RV2V_BUCKET__/", "")
    args.output_root.mkdir(parents=True)
    client = boto3.client("s3", region_name=args.region)
    for item in audit["objects"]:
        if not item["key"].startswith(prefix):
            raise ValueError("readback object escaped Validation prefix")
        relative = item["key"][len(prefix) :].lstrip("/")
        path = args.output_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        response = client.get_object(
            Bucket="__OMNI_RV2V_BUCKET__",
            Key=item["key"],
            VersionId=item["version_id"],
            ChecksumMode="ENABLED",
        )
        digest = hashlib.sha256()
        with path.open("xb") as stream:
            for block in iter(lambda: response["Body"].read(1024 * 1024), b""):
                stream.write(block)
                digest.update(block)
        if (
            response.get("VersionId") != item["version_id"]
            or path.stat().st_size != item["bytes"]
            or digest.hexdigest() != item["sha256"]
        ):
            raise RuntimeError(f"staged Validation identity differs: {item['key']}")
    sample_roots = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if len(sample_roots) != 8:
        raise RuntimeError("staged formal sample count differs")
    for sample_root in sample_roots:
        metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
        validate_sample_directory(sample_root, expected_commit=audit["pipeline_commit"])
        validate_reference_bundle(
            sample_root / "reference", metadata["optional"]["embodiment_id"]
        )
    print(
        json.dumps(
            {
                "status": "STAGED",
                "sample_count": len(sample_roots),
                "object_count": len(audit["objects"]),
                "payload_bytes": sum(item["bytes"] for item in audit["objects"]),
                "output_root": str(args.output_root),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
