#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (  # noqa: E402
    CandidateLedger,
    RealEstate10KArchive,
    SceneNovelViewPipeline,
    create_store,
)
from src.pipeline.screening import (  # noqa: E402
    SENSITIVE_CONTENT_ENFORCED,
    SENSITIVE_CONTENT_IGNORED,
    IntervalScreener,
)
from src.pipeline.cache import (  # noqa: E402
    SOURCE_CACHE_DISABLED,
    SOURCE_CACHE_POLICIES,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate approved Task 16 sparse-to-dense samples"
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        help="Local RealEstate10K.tar.gz; default reads Raw S3",
    )
    parser.add_argument(
        "--output-root",
        default="output",
        help="Local path or guarded Validation/Final S3 URI",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        help="Process the first N deterministic train candidates",
    )
    parser.add_argument(
        "--candidate-indices", help="Comma-separated one-based inventory indices"
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path("task16_candidate_ledger.json")
    )
    parser.add_argument("--human-screening-ledger", type=Path)
    parser.add_argument(
        "--sensitive-content-policy",
        choices=[SENSITIVE_CONTENT_ENFORCED, SENSITIVE_CONTENT_IGNORED],
        default=SENSITIVE_CONTENT_ENFORCED,
        help=(
            "Keep fail-closed screening, or explicitly record the Task 16 "
            "leader override without claiming human review"
        ),
    )
    parser.add_argument("--prepare-screening-root", type=Path)
    parser.add_argument(
        "--source-cache-root",
        type=Path,
        help="Verified full-source cache root; required by required cache policy",
    )
    parser.add_argument(
        "--source-cache-policy",
        choices=SOURCE_CACHE_POLICIES,
        default=SOURCE_CACHE_DISABLED,
        help="Use existing direct retrieval, or require an exact verified cache entry",
    )
    parser.add_argument(
        "--head-sha", help="Required exact head when output is Validation S3"
    )
    parser.add_argument(
        "--allow-final",
        action="store_true",
        help="Enable separately authorized Final mode",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")
    try:
        candidate_indices = (
            {int(value) for value in args.candidate_indices.split(",")}
            if args.candidate_indices
            else None
        )
    except ValueError as exc:
        raise SystemExit(
            "--candidate-indices must be comma-separated positive integers"
        ) from exc
    if candidate_indices and min(candidate_indices) < 1:
        raise SystemExit(
            "--candidate-indices must be comma-separated positive integers"
        )
    if args.prepare_screening_root and args.human_screening_ledger:
        raise SystemExit("prepare mode does not consume a human screening ledger")
    if (
        args.sensitive_content_policy == SENSITIVE_CONTENT_IGNORED
        and args.human_screening_ledger is not None
    ):
        raise SystemExit(
            "--human-screening-ledger must not be supplied when sensitive content is ignored"
        )
    if (
        not args.prepare_screening_root
        and args.sensitive_content_policy == SENSITIVE_CONTENT_ENFORCED
        and args.human_screening_ledger is None
    ):
        raise SystemExit(
            "--human-screening-ledger is required for fail-closed generation"
        )
    if (
        args.source_cache_policy == SOURCE_CACHE_DISABLED
        and args.source_cache_root is not None
    ):
        raise SystemExit("--source-cache-root requires --source-cache-policy required")
    if (
        args.source_cache_policy != SOURCE_CACHE_DISABLED
        and args.source_cache_root is None
    ):
        raise SystemExit("--source-cache-policy required needs --source-cache-root")
    pipeline = SceneNovelViewPipeline(
        IntervalScreener(sensitive_content_policy=args.sensitive_content_policy),
        source_cache_root=args.source_cache_root,
        source_cache_policy=args.source_cache_policy,
    )
    ledger = CandidateLedger(args.ledger)
    with RealEstate10KArchive(args.archive_path) as archive:
        if args.prepare_screening_root:
            outputs = pipeline.prepare_screening(
                archive,
                args.prepare_screening_root,
                num_samples=args.num_samples,
                candidate_indices=candidate_indices,
                ledger=ledger,
            )
        else:
            store = create_store(
                args.output_root,
                expected_head=args.head_sha,
                allow_final=args.allow_final,
            )
            outputs = pipeline.generate(
                archive,
                store,
                num_samples=args.num_samples,
                candidate_indices=candidate_indices,
                human_screening_ledger=args.human_screening_ledger,
                ledger=ledger,
            )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
