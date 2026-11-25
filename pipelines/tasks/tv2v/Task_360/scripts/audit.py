#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.source import SpaceNet7Source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = SpaceNet7Source(args.dataset_root).audit()
    payload = json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    digest = hashlib.sha256(payload).hexdigest()
    summary = {
        "schema_version": report["schema_version"],
        "aoi_count": report["aoi_count"],
        "candidate_count": report["candidate_count"],
        "monthly_image_count": report["monthly_image_count"],
        "confirmed_construction_count": report["confirmed_construction_count"],
        "confirmed_demolition_count": report["confirmed_demolition_count"],
        "all_aoi_have_candidate": report["all_aoi_have_candidate"],
        "audit_sha256": digest,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(payload + b"\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
