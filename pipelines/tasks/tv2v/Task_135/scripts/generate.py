#!/usr/bin/env python3
"""Generate deterministic Task 135 four-file samples."""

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
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import (  # noqa: E402
    GenerationConfig,
    TaskPipeline,
    sha256_file,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def sample_indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def full_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError(
            "must be a full lowercase 40-character commit SHA"
        )
    return value


def digest(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 135 low-light enhancement samples"
    )
    parser.add_argument("--sdsd-root", type=Path, required=True)
    did_source = parser.add_mutually_exclusive_group(required=True)
    did_source.add_argument("--did-zip", type=Path)
    did_source.add_argument("--did-s3-uri")
    parser.add_argument("--did-version-id")
    parser.add_argument("--did-expected-size", type=positive_int)
    parser.add_argument(
        "--inventory",
        type=Path,
        action="append",
        required=True,
        help="repeat exactly twice: one SDSD and one DID inventory",
    )
    parser.add_argument("--quality-dispositions", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=sample_indices)
    parser.add_argument(
        "--stage", choices=("local", "validation", "full"), default="local"
    )
    parser.add_argument("--generation-run-id", type=digest)
    parser.add_argument("--s3-prefix")
    parser.add_argument(
        "--defer-s3-publication",
        action="store_true",
        help=(
            "render and audit formal output locally for later conditional "
            "publication by an authorized credentialed host"
        ),
    )
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--expected-commit", type=full_sha)
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def validate_stage(args: argparse.Namespace) -> None:
    if len(args.inventory) != 2:
        raise SystemExit("repeat --inventory exactly twice")
    if args.did_s3_uri is not None:
        if args.did_version_id is None or args.did_expected_size is None:
            raise SystemExit(
                "--did-s3-uri requires --did-version-id and --did-expected-size"
            )
    elif args.did_version_id is not None or args.did_expected_size is not None:
        raise SystemExit(
            "--did-version-id and --did-expected-size require --did-s3-uri"
        )
    if args.workers not in {1, 2}:
        raise SystemExit("--workers must be 1 or 2")
    if args.stage == "local":
        if (
            args.generation_run_id is not None
            or args.s3_prefix is not None
            or args.defer_s3_publication
        ):
            raise SystemExit(
                "local stage does not accept generation-run-id, s3-prefix, "
                "or defer-s3-publication"
            )
        return
    if (
        args.generation_run_id is None
        or args.s3_prefix is None
        or args.audit_output is None
    ):
        raise SystemExit(
            "formal Validation/Full requires generation-run-id, s3-prefix, "
            "and audit-output"
        )
    if args.stage == "validation":
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/validation/Task_135_low_light_video_enhancement/"
            f"runs/{args.generation_run_id}/gate-b/"
        )
        if args.s3_prefix != expected:
            raise SystemExit(f"Validation s3-prefix must equal {expected}")
        if (
            args.sample_indices is None
            or args.num_samples is not None
            or not 6 <= len(args.sample_indices) <= 8
        ):
            raise SystemExit(
                "Gate B Validation requires 6-8 explicit risk-based sample-indices"
            )
    else:
        expected = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_135_low_light_video_enhancement/"
        if args.s3_prefix != expected:
            raise SystemExit(f"Full s3-prefix must equal {expected}")
        if args.sample_indices is not None or args.num_samples is not None:
            raise SystemExit(
                "Full generation must process the complete eligible catalogue"
            )


def resolve_commit(stage: str, expected_commit: str | None) -> str:
    if stage == "local" and expected_commit is not None:
        return expected_commit
    if stage != "local":
        return resolve_clean_commit(REPOSITORY_ROOT)
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def write_audit(path: Path, audit: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as destination:
            json.dump(audit, destination, ensure_ascii=False, indent=2)
            destination.write("\n")
    except FileExistsError as error:
        raise FileExistsError(
            f"refusing to overwrite generation audit: {path}"
        ) from error


def main() -> None:
    args = parse_args()
    validate_stage(args)
    if args.audit_output is not None and args.audit_output.exists():
        raise SystemExit(f"refusing to overwrite generation audit: {args.audit_output}")
    commit = resolve_commit(args.stage, args.expected_commit)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise SystemExit(
            f"generation commit {commit} differs from "
            f"--expected-commit {args.expected_commit}"
        )
    inventories = tuple(path.resolve() for path in args.inventory)
    config = GenerationConfig(
        repository_root=REPOSITORY_ROOT,
        sdsd_root=args.sdsd_root.resolve(),
        did_zip=args.did_zip.resolve() if args.did_zip is not None else None,
        did_s3_uri=args.did_s3_uri,
        did_version_id=args.did_version_id,
        did_expected_size=args.did_expected_size,
        inventories=inventories,
        quality_dispositions=args.quality_dispositions.resolve(),
        output_root=args.output_root.resolve(),
        expected_commit=commit,
        sample_indices=args.sample_indices,
        num_samples=args.num_samples,
        s3_prefix=None if args.defer_s3_publication else args.s3_prefix,
        profile=args.profile,
        region=args.region,
        workers=args.workers,
    )
    pipeline = TaskPipeline(config)
    audit = pipeline.validate_output_set()
    audit.update(
        {
            "schema_version": "task135-generation-audit/1",
            "stage": args.stage,
            "generation_run_id": args.generation_run_id,
            "code_commit": commit,
            "inventories": [
                {"file": path.name, "sha256": sha256_file(path)} for path in inventories
            ],
            "quality_dispositions": {
                "file": config.quality_dispositions.name,
                "sha256": sha256_file(config.quality_dispositions),
            },
            "s3_prefix": args.s3_prefix,
            "s3_publication": (
                "deferred" if args.defer_s3_publication else "inline"
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if args.audit_output is not None:
        write_audit(args.audit_output.resolve(), audit)
    print(
        json.dumps(
            {key: audit[key] for key in ("stage", "sample_count", "code_commit")}
        )
    )


if __name__ == "__main__":
    main()
