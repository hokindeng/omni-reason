#!/usr/bin/env python3
"""Standard Task 30 entry point."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT, resolve_clean_commit  # noqa: E402
from src.generator.dataset import (  # noqa: E402
    MAX_ACTIONS_PER_VIDEO,
    MIN_ACTIONS_PER_VIDEO,
    SCALED_SAMPLE_ID_STRIDE,
    enumerate_candidates,
    enumerate_scaled_candidates,
    write_manifest,
)
from src.generator.pipeline import (  # noqa: E402
    InsufficientCandidatesError,
    generate_first_n,
    generate_scaled_first_n,
)
from src.generator.contract import validate_metadata_set, validate_sample  # noqa: E402
from src.generator.task_graph import semantic_capacity  # noqa: E402


def _development_commit(repository_root: Path, supplied: str | None) -> str:
    if supplied is not None:
        if not FULL_COMMIT.fullmatch(supplied):
            raise ValueError("--pipeline-commit must be one full lowercase Git SHA")
        return supplied
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("unable to resolve development Git commit")
    return commit


def _formal_commit(repository_root: Path, supplied: str | None) -> str:
    if supplied is not None and not FULL_COMMIT.fullmatch(supplied):
        raise ValueError("--pipeline-commit must be one full lowercase Git SHA")
    try:
        commit = resolve_clean_commit(repository_root)
    except subprocess.CalledProcessError as error:
        if supplied is None:
            raise ValueError(
                "a sealed task export outside Git requires --pipeline-commit"
            ) from error
        if (repository_root / ".git").exists():
            raise
        return supplied
    if supplied is not None and supplied != commit:
        raise ValueError("--pipeline-commit does not equal clean repository HEAD")
    return commit


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate physically replayed CALVIN temporal-rewrite pairs"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ["TV2V_DATASET_ROOT"])
        if "TV2V_DATASET_ROOT" in os.environ
        else None,
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_dir",
        type=Path,
        default=Path(os.environ["TV2V_OUTPUT_ROOT"])
        if "TV2V_OUTPUT_ROOT" in os.environ
        else None,
    )
    parser.add_argument("--count", "--num-samples", dest="count", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-source-gap-frames", type=int, default=1500)
    parser.add_argument("--max-source-span-frames", type=int)
    parser.add_argument("--actions-per-video", type=int, default=2)
    parser.add_argument("--scene-variants", type=int, default=1)
    parser.add_argument("--input-order-variants", type=int, default=1)
    parser.add_argument("--target-order-variants", type=int, default=1)
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument(
        "--max-candidates",
        type=int,
        help="stop deterministic manifest enumeration at this many variants",
    )
    parser.add_argument("--transition-frames", type=int, default=45)
    parser.add_argument("--settle-frames", type=int, default=8)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-egl", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument(
        "--capacity-report",
        action="store_true",
        help="report the supported deduplicated semantic upper bound for N=2..4 and exit",
    )
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--validate-output", action="store_true")
    parser.add_argument("--pipeline-commit")
    parser.add_argument(
        "--development-dirty-ok",
        action="store_true",
        help="local smoke only; output is not formal Validation/Full evidence",
    )
    return parser.parse_args(argv)


def _write_report(path: Path, report: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite generation report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = _parse_args()
    if args.capacity_report:
        report = semantic_capacity(
            minimum_actions=MIN_ACTIONS_PER_VIDEO,
            maximum_actions=MAX_ACTIONS_PER_VIDEO,
        )
        report["supported_actions_per_video"] = {
            "minimum": MIN_ACTIONS_PER_VIDEO,
            "maximum": MAX_ACTIONS_PER_VIDEO,
        }
        for row in report["rows"]:
            row["canonical_namespace_cap"] = SCALED_SAMPLE_ID_STRIDE
            row["max_addressable_unique_samples"] = min(
                row["max_unique_semantic_signatures"], SCALED_SAMPLE_ID_STRIDE
            )
        report["max_addressable_unique_samples"] = sum(
            row["max_addressable_unique_samples"] for row in report["rows"]
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.dataset_root is None:
        raise ValueError(
            "--dataset-root or TV2V_DATASET_ROOT is required for the retained CALVIN Raw"
        )
    legacy_pair_mode = (
        args.actions_per_video == 2
        and args.scene_variants == 1
        and args.input_order_variants == 1
        and args.target_order_variants == 1
        and args.order_seed == 0
        and args.scene_seed == 0
        and args.max_source_span_frames is None
        and args.max_candidates is None
    )

    def candidates_for_run():
        if legacy_pair_mode:
            return enumerate_candidates(
                args.dataset_root,
                max_source_gap_frames=args.max_source_gap_frames,
            )
        return enumerate_scaled_candidates(
            args.dataset_root,
            actions_per_video=args.actions_per_video,
            scene_variants=args.scene_variants,
            input_order_variants=args.input_order_variants,
            target_order_variants=args.target_order_variants,
            order_seed=args.order_seed,
            scene_seed=args.scene_seed,
            max_source_gap_frames=args.max_source_gap_frames,
            max_source_span_frames=args.max_source_span_frames,
            max_candidates=args.max_candidates,
        )

    if args.manifest_only:
        candidates = candidates_for_run()
        if args.manifest_out is not None:
            candidate_count = write_manifest(candidates, args.manifest_out)
        else:
            candidate_count = sum(1 for _ in candidates)
        print(
            json.dumps(
                {
                    "candidate_count": candidate_count,
                    "mode": "legacy_pair_reverse" if legacy_pair_mode else "scaled_permutation",
                    "actions_per_video": args.actions_per_video,
                    "scene_variants": args.scene_variants,
                    "input_order_variants": args.input_order_variants,
                    "target_order_variants": args.target_order_variants,
                    "manifest": str(args.manifest_out) if args.manifest_out else None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --manifest-only is used")

    if args.development_dirty_ok:
        pipeline_commit = _development_commit(REPOSITORY_ROOT, args.pipeline_commit)
    else:
        pipeline_commit = _formal_commit(REPOSITORY_ROOT, args.pipeline_commit)

    if args.validate_output:
        sample_dirs = sorted(
            path
            for path in args.output_dir.iterdir()
            if path.is_dir() and path.name.startswith("S-269_temporal_rewrite_")
        )
        reports = [
            validate_sample(path, expected_commit=pipeline_commit) for path in sample_dirs
        ]
        validate_metadata_set(
            [path / "metadata.json" for path in sample_dirs],
            expected_commit=pipeline_commit,
        )
        print(json.dumps({"validated": reports}, ensure_ascii=False, indent=2))
        return 0

    if args.manifest_out is not None:
        write_manifest(candidates_for_run(), args.manifest_out)

    try:
        generator = generate_first_n if legacy_pair_mode else generate_scaled_first_n
        report = generator(
            dataset_root=args.dataset_root,
            output_root=args.output_dir,
            candidates=candidates_for_run(),
            count=args.count,
            pipeline_commit=pipeline_commit,
            start_index=args.start_index,
            transition_frames=args.transition_frames,
            settle_frames=args.settle_frames,
            fps=args.fps,
            resume=args.resume,
            use_egl=args.use_egl,
            verify_runtime_commit=not args.development_dirty_ok,
            max_source_gap_frames=args.max_source_gap_frames,
        )
    except InsufficientCandidatesError as error:
        report = error.report
        if args.report_out is not None:
            _write_report(args.report_out, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2
    if args.report_out is not None:
        _write_report(args.report_out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
