#!/usr/bin/env python3
"""Generate Task_1 from one validated global candidate manifest."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config as defaults
from src.pipeline.global_stream import validate_candidate_manifest
from src.pipeline.pipeline import TaskPipeline
from src.pipeline.registry import load_registries


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def full_commit_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError(
            "must be a full 40-character lowercase Git commit SHA"
        )
    return value


def global_index_list(value: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be comma-separated non-negative integers"
        ) from error
    if (
        not parsed
        or any(item < 0 for item in parsed)
        or len(parsed) != len(set(parsed))
    ):
        raise argparse.ArgumentTypeError(
            "must contain unique non-negative integers"
        )
    return sorted(parsed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the deterministic global Task_1 candidate stream"
    )
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--source-registry", type=Path, default=defaults.SOURCE_REGISTRY)
    parser.add_argument("--profile-registry", type=Path, default=defaults.PROFILE_REGISTRY)
    parser.add_argument(
        "--global-sample-indices",
        type=global_index_list,
        help="Generate selected global IDs without renumbering",
    )
    parser.add_argument(
        "--stage",
        choices=("local", "validation", "final"),
        default="local",
    )
    parser.add_argument("--pr-number", type=positive_int)
    parser.add_argument("--head-sha", type=full_commit_sha)
    parser.add_argument("--approved-merge-commit", type=full_commit_sha)
    args = parser.parse_args()

    if args.stage == "validation" and (
        args.pr_number is None or args.head_sha is None
    ):
        parser.error("--stage validation requires --pr-number and --head-sha")
    if args.stage != "validation" and (
        args.pr_number is not None or args.head_sha is not None
    ):
        parser.error("--pr-number and --head-sha require --stage validation")
    if args.stage == "final" and args.approved_merge_commit is None:
        parser.error("--stage final requires --approved-merge-commit")
    if args.stage != "final" and args.approved_merge_commit is not None:
        parser.error("--approved-merge-commit requires --stage final")
    if args.stage == "final" and args.global_sample_indices is not None:
        parser.error("Final generation must cover the complete global stream")

    registries = load_registries(args.source_registry, args.profile_registry)
    manifest = validate_candidate_manifest(
        args.candidate_manifest,
        registries,
        args.profile_registry,
        args.source_registry,
    )
    selected_global = set(args.global_sample_indices or ())
    total = int(manifest["total_candidate_count"])
    if selected_global and max(selected_global) >= total:
        parser.error(
            f"--global-sample-indices exceeds manifest range 0-{total - 1}"
        )
    generated: list[Path] = []
    for profile_range in manifest["profile_ranges"]:
        start = int(profile_range["start_index"])
        end = int(profile_range["end_index_exclusive"])
        local_indices = sorted(
            index - start
            for index in selected_global
            if start <= index < end
        )
        if selected_global and not local_indices:
            continue
        config = {
            "stage": args.stage,
            "profile_id": profile_range["profile_id"],
            "sample_index_offset": start,
            "global_stream_run": True,
            "candidate_manifest": args.candidate_manifest,
            "source_registry": args.source_registry,
            "profile_registry": args.profile_registry,
        }
        if local_indices:
            config["sample_indices"] = local_indices
        if args.raw_root is not None:
            config["raw_root"] = args.raw_root
        if args.output_root is not None:
            config["output_root"] = args.output_root
        if args.pr_number is not None:
            config["pr_number"] = args.pr_number
        if args.head_sha is not None:
            config["head_sha"] = args.head_sha
        if args.approved_merge_commit is not None:
            config["approved_merge_commit"] = args.approved_merge_commit
        pipeline = TaskPipeline(config)
        outputs = pipeline.run()
        generated.extend(outputs)
        if not selected_global:
            observed = pipeline.last_candidate_count
            expected = int(profile_range["candidate_count"])
            if observed != expected:
                raise RuntimeError(
                    f"{profile_range['profile_id']} candidate drift: "
                    f"manifest={expected}, observed={observed}"
                )
    print(
        f"Generated and validated {len(generated)} sample(s) from the "
        f"global candidate stream"
    )
    for output in generated:
        print(output)


if __name__ == "__main__":
    main()
