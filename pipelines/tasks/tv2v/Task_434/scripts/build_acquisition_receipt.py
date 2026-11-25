#!/usr/bin/env python3
"""Full exact-VersionId S3 readback for Task 434's 31 Raw objects."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.acquisition import (  # noqa: E402
    AcquisitionError,
    build_acquisition_receipt,
    create_s3_clients,
)
from src.pipeline.source import CatalogError  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="local root containing CATALOG.csv and data/<modality>/<year>/*.h5",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="receipt JSON in an already-existing durable directory",
    )
    parser.add_argument(
        "--profile",
        help="optional AWS profile; omit on an approved instance-role worker",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        source_client, raw_client = create_s3_clients(profile=args.profile)
        result = build_acquisition_receipt(
            args.manifest,
            args.audit_output,
            args.raw_root,
            args.output,
            source_client=source_client,
            raw_client=raw_client,
        )
    except (AcquisitionError, CatalogError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
