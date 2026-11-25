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


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit canonical Task 654 samples")
    parser.add_argument("--cities-archive", type=Path, required=True)
    parser.add_argument("--texture-archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expect-count", type=int, required=True)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = PipelineConfig(
        cities_archive=args.cities_archive.resolve(),
        texture_archive=args.texture_archive.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        formal=args.formal,
        verify_sources=args.formal,
    )
    source = GeoNamesSource(config.cities_archive, verify_source=config.verify_sources)
    texture = NaturalEarthTexture(
        config.texture_archive, verify_source=config.verify_sources
    )
    pipeline = TaskPipeline(config, source, texture)
    candidates = pipeline.inventory()
    report = {
        "inventory": pipeline.inventory_report(candidates),
        "output": pipeline.audit_output_root(
            candidates, expect_count=args.expect_count
        ),
    }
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
