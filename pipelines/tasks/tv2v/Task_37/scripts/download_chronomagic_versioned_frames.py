#!/usr/bin/env python3
"""Download every selected ChronoMagic frame by its frozen S3 VersionId."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import boto3


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmentation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    payload = json.loads(args.augmentation.read_text())
    records = {
        frame["relative_key"]: frame
        for source in payload["sources"]
        for side in ("input_frames", "target_frames")
        for frame in source[side]
    }
    client = boto3.client("s3")

    def download(item: tuple[str, dict]) -> str:
        relative_key, record = item
        destination = args.output_root / relative_key
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == record["sha256"]:
            return "cached"
        for attempt in range(5):
            try:
                response = client.get_object(
                    Bucket=BUCKET,
                    Key=PREFIX + relative_key,
                    VersionId=record["version_id"],
                )
                body = response["Body"].read()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        if hashlib.sha256(body).hexdigest() != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {relative_key}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(body)
        return "downloaded"

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(download, records.items()))
    summary = {
        "selected_frame_count": len(records),
        "downloaded_count": results.count("downloaded"),
        "cached_count": results.count("cached"),
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
