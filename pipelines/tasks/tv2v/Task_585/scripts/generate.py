#!/usr/bin/env python3
"""Generate Task 585 samples from the exact paired archive inventory."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import boto3

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.config import BUCKET, OWNER_TAG_VALUE, REGION, TASK_NAME, VALIDATION_SAMPLES  # noqa: E402
from src.pipeline.inventory import load_inventory, select_candidates  # noqa: E402
from src.pipeline.pipeline import LaiaWeatherPipeline, publish_sample_s3  # noqa: E402


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from error
    if not result:
        raise argparse.ArgumentTypeError("indices must be non-empty")
    return result


def parse_s3_prefix(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must have the form s3://bucket/prefix/")
    return parsed.netloc, parsed.path.lstrip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / "source_manifests/source_inventory.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--sample-indices", type=parse_indices)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--generation-run-id")
    parser.add_argument("--s3-prefix")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        raise SystemExit("--expected-commit must be a full lowercase commit SHA")
    if args.stage != "local" and resolve_clean_commit(REPOSITORY_ROOT) != args.expected_commit:
        raise SystemExit("formal generation commit differs from clean HEAD")
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    manifest, _, candidates = load_inventory(args.inventory)
    selected = select_candidates(candidates, num_samples=args.num_samples, sample_indices=args.sample_indices)
    if args.stage == "validation":
        selection = json.loads((TASK_ROOT / "verification/gate_b_selection.json").read_text(encoding="utf-8"))
        if [item.ordinal for item in selected] != selection["sample_indices"] or len(selected) != VALIDATION_SAMPLES:
            raise SystemExit("Validation selection differs from the frozen eight-sample cohort")
        expected = f"s3://{BUCKET}/validation/Task_585_{TASK_NAME}/runs/{args.generation_run_id}/gate-b/"
        if args.s3_prefix != expected:
            raise SystemExit(f"Validation prefix must equal {expected}")
    elif args.stage == "full":
        if manifest.get("scope") != "full":
            raise SystemExit("Full requires the complete full-scope source inventory")
        if args.num_samples is not None or args.sample_indices is not None:
            raise SystemExit("Full must process the complete frozen census")
        expected = f"s3://{BUCKET}/final/taxonomy/Task_585_{TASK_NAME}/"
        if args.s3_prefix != expected:
            raise SystemExit(f"Full prefix must equal {expected}")
    elif args.s3_prefix or args.generation_run_id:
        raise SystemExit("local generation cannot use formal S3/run arguments")
    pipeline = LaiaWeatherPipeline(
        output_root=args.output_root, cache_root=args.cache_root, commit=args.expected_commit,
    )
    audit = pipeline.generate(selected)
    audit.update({
        "stage": args.stage,
        "generation_run_id": args.generation_run_id,
        "source_inventory_sha256": manifest["groups_sha256"],
        "selected_indices": [item.ordinal for item in selected],
        "expected_full_samples": manifest["expected_full_samples"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "declared_s3_prefix": args.s3_prefix,
    })
    if args.s3_prefix:
        bucket, prefix = parse_s3_prefix(args.s3_prefix)
        client = boto3.client("s3", region_name=REGION)
        audit["s3"] = {
            item.sample_id: publish_sample_s3(
                client, args.output_root / item.sample_id,
                bucket=bucket, prefix=prefix, owner=OWNER_TAG_VALUE,
            ) for item in selected
        }
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    print(payload, end="")
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_bytes(payload.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
