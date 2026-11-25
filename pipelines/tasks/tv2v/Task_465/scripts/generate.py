#!/usr/bin/env python3
"""Generate Task 465 four-file samples from the frozen Raw inventory."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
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
    EXPECTED_CANDIDATES,
    GATE_B_SAMPLE_INDICES,
    RAW_INVENTORY_SHA256,
    REGION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.inventory import load_candidates  # noqa: E402
from src.pipeline.pipeline import OrganelleChannelPipeline, publish_sample_s3  # noqa: E402


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from exc
    if not result or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("indices must be non-empty and unique")
    return result


def parse_s3_prefix(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must have the form s3://bucket/prefix/")
    return parsed.netloc, parsed.path.lstrip("/")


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
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(tempfile.gettempdir()) / "tv2v-task465-output",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--sample-indices", type=parse_indices)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--expected-commit")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--s3-prefix")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--cleanup-local-after-publish", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and not 0 <= args.num_samples <= EXPECTED_CANDIDATES:
        parser.error(f"--num-samples must be in [0, {EXPECTED_CANDIDATES}]")
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError("refusing to overwrite an existing audit output")
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("--shard-index and --num-shards must be supplied together")
    if args.num_shards is not None and (
        args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards
    ):
        parser.error("invalid shard selection")
    if args.num_shards is not None and (
        args.num_samples is not None or args.sample_indices is not None
    ):
        parser.error("sharding is mutually exclusive with explicit sample selection")

    if args.stage in {"validation", "full"}:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.expected_commit is not None and args.expected_commit != commit:
            raise SystemExit("--expected-commit differs from the clean repository HEAD")
    else:
        commit = args.expected_commit or repository_head()
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or commit != repository_head():
            raise SystemExit("local generation requires the current full commit")
    if args.stage == "local" and (args.s3_prefix or args.generation_run_id):
        raise SystemExit("local generation cannot publish or claim a generation run")
    if args.stage != "local":
        if (
            not args.s3_prefix
            or not args.audit_output
            or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id or "")
        ):
            raise SystemExit("formal generation requires run ID, S3 prefix, and audit output")
    if args.cleanup_local_after_publish and not args.s3_prefix:
        raise SystemExit("local cleanup is allowed only after verified S3 publication")
    if args.stage == "validation" and args.num_shards is not None:
        raise SystemExit("Validation uses the exact unsharded risk selection")
    if args.stage == "full" and args.num_shards is None:
        raise SystemExit("Full requires an explicit deterministic shard selection")
    if args.stage == "full" and not args.cleanup_local_after_publish:
        raise SystemExit("Full shards must clean local payloads after verified S3 publication")

    if args.sample_indices is not None:
        requested_indices = set(args.sample_indices)
    elif args.num_samples is not None:
        requested_indices = set(range(args.num_samples))
    elif args.stage == "full":
        requested_indices = None
    else:
        raise SystemExit("local generation requires --num-samples or --sample-indices")
    manifest, selected = load_candidates(
        selected_indices=requested_indices,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    indices = tuple(candidate.ordinal for candidate in selected)

    if args.stage == "validation":
        expected_prefix = (
            f"s3://{BUCKET}/validation/{TASK_ID}_{TASK_NAME}/runs/"
            f"{args.generation_run_id}/gate-b/"
        )
        if args.s3_prefix != expected_prefix or indices != GATE_B_SAMPLE_INDICES:
            raise SystemExit("Validation prefix or risk selection differs from the frozen contract")
    elif args.stage == "full":
        expected_prefix = f"s3://{BUCKET}/final/taxonomy/{TASK_ID}_{TASK_NAME}/"
        if args.s3_prefix != expected_prefix:
            raise SystemExit("Full must use the canonical Final prefix")

    pipeline = OrganelleChannelPipeline(output_root=args.output_root, commit=commit)
    audit = pipeline.generate(selected)
    audit.update(
        {
            "stage": args.stage,
            "generation_run_id": args.generation_run_id,
            "raw_inventory_sha256": RAW_INVENTORY_SHA256,
            "expected_full_samples": EXPECTED_CANDIDATES,
            "selected_indices": list(indices),
            "source_census": manifest,
            "shard": manifest["shard"],
            "payload_objects": 4 * len(selected),
            "payload_bytes": sum(
                (args.output_root / candidate.sample_id / name).stat().st_size
                for candidate in selected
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
            candidate.sample_id: publish_sample_s3(
                client,
                args.output_root / candidate.sample_id,
                bucket=bucket,
                prefix=prefix,
                stage="Validation" if args.stage == "validation" else "Final",
            )
            for candidate in selected
        }
        if args.cleanup_local_after_publish:
            for candidate in selected:
                shutil.rmtree(args.output_root / candidate.sample_id)
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    print(payload, end="")
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
