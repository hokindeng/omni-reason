#!/usr/bin/env python3
"""Generate deterministic Task 349 four-file samples."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
DEFAULT_INVENTORY = PIPELINE_ROOT / "verification" / "source_inventory.json.gz"
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import GenerationConfig, ReCoPipeline  # noqa: E402
from src.pipeline.config import TASK_NAME  # noqa: E402


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def sample_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(result))


def full_commit(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise argparse.ArgumentTypeError("must be a full lowercase commit SHA")
    return value


def sha256_digest(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=sample_indices)
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--generation-run-id", type=sha256_digest)
    parser.add_argument("--s3-prefix")
    parser.add_argument("--defer-s3-publication", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--config-cache-dir", type=Path)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--expected-commit", type=full_commit)
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def resolve_commit(stage: str, expected: str | None) -> str:
    if stage != "local":
        commit = resolve_clean_commit(REPOSITORY_ROOT)
    else:
        result = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        commit = result.stdout.strip()
    if expected is not None and expected != commit:
        raise ValueError(f"generation commit {commit} differs from --expected-commit {expected}")
    return commit


def validate_stage(args: argparse.Namespace) -> str | None:
    if args.workers > 32:
        raise ValueError("--workers must be at most 32")
    if args.stage == "local":
        if args.generation_run_id or args.s3_prefix or args.defer_s3_publication:
            raise ValueError("local stage does not accept formal-run arguments")
        return None
    if args.generation_run_id is None or args.s3_prefix is None or args.audit_output is None:
        raise ValueError(
            "formal generation requires --generation-run-id, --s3-prefix, and --audit-output"
        )
    if args.stage == "validation":
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/validation/Task_349_"
            f"{TASK_NAME}/runs/{args.generation_run_id}/gate-b/"
        )
        if args.s3_prefix != expected:
            raise ValueError(f"Validation prefix must equal {expected}")
        if args.sample_indices is None or len(args.sample_indices) != 8:
            raise ValueError("Task 349 Gate B requires exactly 8 explicit risk-selected indices")
        if args.num_samples is not None:
            raise ValueError("Gate B Validation does not accept --num-samples")
    else:
        expected = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_349_{TASK_NAME}/"
        if args.s3_prefix != expected:
            raise ValueError(f"Full prefix must equal {expected}")
        if args.sample_indices is not None or args.num_samples is not None:
            raise ValueError("Full must process the complete frozen census")
    return None if args.defer_s3_publication else args.s3_prefix


def write_audit(path: Path, audit: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as output:
            json.dump(audit, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except FileExistsError as error:
        raise FileExistsError(f"refusing to overwrite generation audit: {path}") from error


def main() -> None:
    args = parse_args()
    publication_prefix = validate_stage(args)
    commit = resolve_commit(args.stage, args.expected_commit)
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite generation audit: {args.audit_output}")
    config = GenerationConfig(
        repository_root=REPOSITORY_ROOT,
        inventory_path=args.inventory.resolve(),
        output_root=args.output_root.resolve(),
        expected_commit=commit,
        stage=args.stage,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
        s3_prefix=publication_prefix,
        profile=args.profile,
        region=args.region,
        workers=args.workers,
        config_cache_dir=(
            args.config_cache_dir.resolve()
            if args.config_cache_dir is not None
            else None
        ),
    )
    audit = ReCoPipeline(config).generate()
    audit.update(
        {
            "generation_run_id": args.generation_run_id,
            "declared_s3_prefix": args.s3_prefix,
            "s3_publication": "deferred" if args.defer_s3_publication else (
                "inline" if args.s3_prefix else "not-applicable"
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if args.audit_output is not None:
        write_audit(args.audit_output.resolve(), audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
