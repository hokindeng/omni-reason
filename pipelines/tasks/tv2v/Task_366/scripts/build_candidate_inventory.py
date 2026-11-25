#!/usr/bin/env python3
"""Build the complete immutable structural candidate inventory for Task 366."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import boto3
from botocore.config import Config


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config as defaults  # noqa: E402
from src.pipeline.inventory import build_candidate_inventory  # noqa: E402
from src.pipeline.pipeline import ensure_cached_object  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "task366-interhand-overlay",
    )
    parser.add_argument("--bucket", default=defaults.DEFAULT_BUCKET)
    parser.add_argument("--root-prefix", default=defaults.DEFAULT_ROOT_PREFIX)
    parser.add_argument("--profile", default="engineer")
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3 = session.client(
        "s3",
        config=Config(
            connect_timeout=15,
            read_timeout=300,
            max_pool_connections=24,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )
    annotation_prefix = args.root_prefix.rstrip("/") + "/annotations/machine_annot"
    paths: dict[str, Path] = {}
    identities: dict[str, dict[str, object]] = {}
    for split in ("train", "val", "test"):
        key = f"{annotation_prefix}/InterHand2.6M_{split}_data.json"
        paths[split], identities[split] = ensure_cached_object(
            s3, args.bucket, key, args.cache_dir
        )
    inventory = build_candidate_inventory(paths, identities)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    partial.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    partial.replace(args.output)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output),
                "inventory_sha256": inventory["inventory_sha256"],
                **inventory["summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
