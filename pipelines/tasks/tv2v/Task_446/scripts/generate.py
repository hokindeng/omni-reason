#!/usr/bin/env python3
"""Generate Task 446 four-file samples from a runtime source inventory."""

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

from core import resolve_clean_commit
from src.pipeline.config import BUCKET, REGION, TASK_NAME, VALIDATION_MAX_SAMPLES, VALIDATION_MIN_SAMPLES
from src.pipeline.inventory import load_inventory, select_candidates
from src.pipeline.pipeline import SeasonEnvironmentPipeline, publish_sample_s3


def parse_indices(value: str) -> tuple[int, ...]:
    try: result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc: raise argparse.ArgumentTypeError("indices must be comma-separated integers") from exc
    if not result: raise argparse.ArgumentTypeError("indices must be non-empty")
    return result


def parse_s3_prefix(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must have the form s3://bucket/prefix/")
    return parsed.netloc, parsed.path.lstrip("/")


def repository_head() -> str:
    return subprocess.run(["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True,
                        help="Output of scripts/build_inventory.py; may live outside the repository")
    parser.add_argument("--output-root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--sample-indices", type=parse_indices)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--expected-commit")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--s3-prefix")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if args.audit_output is not None and args.audit_output.exists(): raise FileExistsError("refusing to overwrite audit")
    if args.stage in {"validation", "full"}:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.expected_commit is not None and args.expected_commit != commit: raise SystemExit("expected commit differs")
    else:
        commit = args.expected_commit
        if commit is None or re.fullmatch(r"[0-9a-f]{40}", commit) is None or commit != repository_head():
            raise SystemExit("local generation requires current full --expected-commit")
    if args.stage == "local" and (args.s3_prefix or args.generation_run_id): raise SystemExit("local stage cannot publish")
    if args.stage != "local":
        if not args.s3_prefix or not args.audit_output or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id or ""):
            raise SystemExit("formal generation requires run ID, S3 prefix, and audit output")
    manifest, candidates = load_inventory(args.inventory, require_complete=args.stage != "local")
    selected = select_candidates(candidates, num_samples=args.num_samples, sample_indices=args.sample_indices)
    if args.stage == "validation":
        expected = f"s3://{BUCKET}/validation/Task_446_{TASK_NAME}/runs/{args.generation_run_id}/gate-b/"
        selection = json.loads((TASK_ROOT / "verification/gate_b_selection.json").read_text(encoding="utf-8"))
        if args.s3_prefix != expected or [row.ordinal for row in selected] != selection["sample_indices"]:
            raise SystemExit("Validation prefix or committed selection differs")
        if not VALIDATION_MIN_SAMPLES <= len(selected) <= VALIDATION_MAX_SAMPLES: raise SystemExit("invalid Validation count")
    elif args.stage == "full":
        if args.s3_prefix != f"s3://{BUCKET}/final/taxonomy/Task_446_{TASK_NAME}/": raise SystemExit("invalid Full prefix")
        if args.num_samples is not None or args.sample_indices is not None: raise SystemExit("Full must use all candidates")
    audit = SeasonEnvironmentPipeline(output_root=args.output_root, commit=commit).generate(selected)
    audit.update({"stage": args.stage, "generation_run_id": args.generation_run_id,
        "source_inventory_sha256": manifest["candidate_identity_sha256"], "expected_full_samples": len(candidates),
        "selected_indices": [row.ordinal for row in selected], "payload_objects": 4 * len(selected),
        "payload_bytes": sum((args.output_root / row.sample_id / name).stat().st_size for row in selected
                             for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")),
        "declared_s3_prefix": args.s3_prefix, "created_at_utc": datetime.now(timezone.utc).isoformat()})
    if args.s3_prefix:
        bucket, prefix = parse_s3_prefix(args.s3_prefix); client = boto3.client("s3", region_name=REGION)
        audit["s3"] = {row.sample_id: publish_sample_s3(client, args.output_root / row.sample_id,
                                                        bucket=bucket, prefix=prefix) for row in selected}
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    print(payload, end="")
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True); args.audit_output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
