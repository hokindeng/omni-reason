#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import (  # noqa: E402
    GeoNamesSource,
    NaturalEarthTexture,
    PipelineConfig,
    TaskPipeline,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def unique_non_negative_ints(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate canonical Task 654 rotating-globe samples"
    )
    parser.add_argument(
        "--cities-archive",
        type=Path,
        default=PIPELINE_ROOT / "raw" / "cities15000.zip",
    )
    parser.add_argument(
        "--texture-archive",
        type=Path,
        default=PIPELINE_ROOT / "raw" / "NE2_50M_SR_W.zip",
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=unique_non_negative_ints)
    selection.add_argument("--geoname-ids", type=unique_non_negative_ints)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--verify-sources", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--expect-count", type=positive_int)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        cities_archive=args.cities_archive.resolve(),
        texture_archive=args.texture_archive.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        formal=args.formal,
        verify_sources=args.verify_sources or args.formal,
    )
    source = GeoNamesSource(config.cities_archive, verify_source=config.verify_sources)
    texture = NaturalEarthTexture(
        config.texture_archive, verify_source=config.verify_sources
    )
    pipeline = TaskPipeline(config, source, texture)
    candidates = pipeline.inventory()
    report = pipeline.inventory_report(candidates)
    selected = pipeline.select(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
        geoname_ids=args.geoname_ids,
    )
    report["execution"] = {
        "formal": config.formal,
        "sources_verified": config.verify_sources,
        "local_worktree_dirty": pipeline.local_dirty,
        "generation_commit": pipeline.generation_commit,
        "selected_candidate_indices": [candidate.index for candidate in selected],
        "selected_geoname_ids": [candidate.geoname_id for candidate in selected],
        "selected_sample_ids": [candidate.sample_id for candidate in selected],
    }
    if args.audit_only:
        report["execution"]["audit"] = pipeline.audit_output_root(
            candidates, expect_count=args.expect_count
        )
    else:
        results = pipeline.generate(selected)
        report["execution"]["results"] = [
            {key: value for key, value in result.items() if key != "output"}
            for result in results
        ]
        report["execution"]["output_audit"] = pipeline.audit_output_root(
            candidates, expect_count=args.expect_count or len(selected)
        )
        for result in results:
            print(
                f"{result['status']}\t{result['sample_id']}\t"
                f"{result['stable_key']}\t{result['output']}"
            )
    if args.report is not None:
        pipeline.write_report(args.report.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
