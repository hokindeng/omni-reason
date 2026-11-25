#!/usr/bin/env python3
"""Generate deterministic Task 403 four-file samples from official publisher archives."""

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
DEFAULT_PUBLISHER_INVENTORY = PIPELINE_ROOT / "verification" / "publisher_inventory.json.gz"
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import GenerationConfig, Task403Pipeline  # noqa: E402
from src.pipeline.config import TASK_NAME  # noqa: E402


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def candidate_indices(value: str) -> tuple[int, ...]:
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
    parser.add_argument(
        "--publisher-inventory",
        type=Path,
        default=DEFAULT_PUBLISHER_INVENTORY,
    )
    parser.add_argument("--staged-inventory", type=Path)
    parser.add_argument("--local-source-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--candidate-indices", type=candidate_indices)
    parser.add_argument(
        "--stage",
        choices=("raw", "local", "validation", "full"),
        default="raw",
        help=(
            "raw reads verified canonical Raw S3 and writes local four-file samples; "
            "local reads an explicit local publisher mirror; validation/full are formal"
        ),
    )
    parser.add_argument("--generation-run-id", type=sha256_digest)
    parser.add_argument("--s3-prefix")
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--expected-commit", type=full_commit)
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def resolve_commit(stage: str, expected: str | None) -> str:
    if stage in {"validation", "full"}:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
    else:
        result = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        commit = result.stdout.strip()
    if expected is not None and expected != commit:
        raise ValueError(
            f"generation commit {commit} differs from --expected-commit {expected}"
        )
    return commit


def validate_stage(args: argparse.Namespace) -> None:
    if args.stage == "raw":
        if (
            args.generation_run_id
            or args.s3_prefix
            or args.staged_inventory
            or args.local_source_root
            or args.audit_output
        ):
            raise ValueError("raw stage does not accept formal/local-source arguments")
        return
    if args.stage == "local":
        if args.generation_run_id or args.s3_prefix or args.staged_inventory:
            raise ValueError("local stage does not accept formal-run arguments")
        if args.local_source_root is None:
            raise ValueError("local stage requires --local-source-root")
        return
    if args.local_source_root is not None:
        raise ValueError("formal generation cannot use --local-source-root")
    if (
        args.generation_run_id is None
        or args.s3_prefix is None
        or args.staged_inventory is None
        or args.audit_output is None
    ):
        raise ValueError(
            "formal generation requires --generation-run-id, --s3-prefix, "
            "--staged-inventory, and --audit-output"
        )
    if args.stage == "validation":
        expected = (
            f"s3://__OMNI_TV2V_BUCKET__/validation/Task_403_{TASK_NAME}/"
            f"runs/{args.generation_run_id}/gate-b/"
        )
        if args.s3_prefix != expected:
            raise ValueError(f"Validation prefix must equal {expected}")
        if args.candidate_indices is None or not 6 <= len(args.candidate_indices) <= 8:
            raise ValueError("Gate B Validation requires 6-8 explicit risk-selected indices")
        if args.num_samples is not None:
            raise ValueError("Gate B Validation does not accept --num-samples")
    else:
        expected = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_403_{TASK_NAME}/"
        if args.s3_prefix != expected:
            raise ValueError(f"Full prefix must equal {expected}")
        if args.candidate_indices is not None or args.num_samples is not None:
            raise ValueError("Full must process the complete frozen 818-scene census")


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
    validate_stage(args)
    commit = resolve_commit(args.stage, args.expected_commit)
    if args.audit_output is not None and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite generation audit: {args.audit_output}")
    config = GenerationConfig(
        repository_root=REPOSITORY_ROOT,
        publisher_inventory_path=args.publisher_inventory.resolve(),
        staged_inventory_path=(
            args.staged_inventory.resolve() if args.staged_inventory is not None else None
        ),
        local_source_root=(
            args.local_source_root.resolve() if args.local_source_root is not None else None
        ),
        output_root=args.output_root.resolve(),
        expected_commit=commit,
        stage=args.stage,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
        s3_prefix=args.s3_prefix,
        profile=args.profile,
        region=args.region,
    )
    audit = Task403Pipeline(config).generate()
    audit.update(
        {
            "generation_run_id": args.generation_run_id,
            "declared_s3_prefix": args.s3_prefix,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if args.audit_output is not None:
        write_audit(args.audit_output.resolve(), audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
