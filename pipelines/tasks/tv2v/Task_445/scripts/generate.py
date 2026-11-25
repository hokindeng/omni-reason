#!/usr/bin/env python3
"""Generate Task 445 samples from the frozen source inventory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import boto3

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BUCKET,
    INVENTORY_RELATIVE_PATH,
    REGION,
    TASK_NAME,
    VALIDATION_MAX_SAMPLES,
    VALIDATION_MIN_SAMPLES,
)
from src.pipeline.inventory import load_inventory, select_candidates  # noqa: E402
from src.pipeline.pipeline import WeatherEditingPipeline, publish_sample_s3  # noqa: E402


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("indices must be non-empty")
    return result


def parse_s3_prefix(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must have the form s3://bucket/prefix/")
    return parsed.netloc, parsed.path.lstrip("/")


def sha256_digest(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return value


def repository_head() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / INVENTORY_RELATIVE_PATH)
    parser.add_argument("--output-root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--sample-indices", type=parse_indices)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--expected-commit")
    parser.add_argument("--generation-run-id", type=sha256_digest)
    parser.add_argument("--s3-prefix")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    if args.stage in {"validation", "full"}:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.expected_commit is not None and args.expected_commit != commit:
            raise SystemExit("--expected-commit differs from clean repository HEAD")
    else:
        commit = args.expected_commit
        if commit is None or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
            raise SystemExit("local generation requires --expected-commit as a full lowercase SHA")
        if commit != repository_head():
            raise SystemExit("local --expected-commit differs from repository HEAD")
    if args.stage == "local" and (args.s3_prefix or args.generation_run_id):
        raise SystemExit("local stage cannot accept formal-run or S3 arguments")
    if args.stage != "local" and (not args.s3_prefix or not args.generation_run_id or not args.audit_output):
        raise SystemExit("formal generation requires --generation-run-id, --s3-prefix, and --audit-output")
    manifest, candidates = load_inventory(args.inventory)
    selected = select_candidates(candidates, num_samples=args.num_samples, sample_indices=args.sample_indices)
    if args.stage == "validation":
        expected_prefix = (
            f"s3://{BUCKET}/validation/Task_445_{TASK_NAME}/runs/"
            f"{args.generation_run_id}/gate-b/"
        )
        if args.s3_prefix != expected_prefix:
            raise SystemExit(f"Validation prefix must equal {expected_prefix}")
        selection = json.loads((TASK_ROOT / "verification/gate_b_selection.json").read_text(encoding="utf-8"))
        if [row.ordinal for row in selected] != selection["sample_indices"]:
            raise SystemExit("Validation indices must equal the committed Gate B selection")
        if not VALIDATION_MIN_SAMPLES <= len(selected) <= VALIDATION_MAX_SAMPLES:
            raise SystemExit("Validation sample count differs from the Task contract")
    elif args.stage == "full":
        expected_prefix = f"s3://{BUCKET}/final/taxonomy/Task_445_{TASK_NAME}/"
        if args.s3_prefix != expected_prefix:
            raise SystemExit(f"Full prefix must equal {expected_prefix}")
        if args.num_samples is not None or args.sample_indices is not None:
            raise SystemExit("Full must process the complete frozen census")
    pipeline = WeatherEditingPipeline(output_root=args.output_root, commit=commit)
    audit = pipeline.generate(selected)
    audit.update(
        {
            "stage": args.stage,
            "generation_run_id": args.generation_run_id,
            "source_inventory_sha256": manifest["candidate_identity_sha256"],
            "expected_full_samples": len(candidates),
            "selected_indices": [row.ordinal for row in selected],
            "payload_objects": 4 * len(selected),
            "payload_bytes": sum(
                (args.output_root / row.sample_id / name).stat().st_size
                for row in selected
                for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
            ),
            "declared_s3_prefix": args.s3_prefix,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if args.s3_prefix:
        bucket, prefix = parse_s3_prefix(args.s3_prefix)
        client = boto3.client("s3", region_name=REGION)
        audit["s3"] = {
            sample.sample_id: publish_sample_s3(client, args.output_root / sample.sample_id, bucket=bucket, prefix=prefix)
            for sample in selected
        }
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    print(payload, end="")
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
