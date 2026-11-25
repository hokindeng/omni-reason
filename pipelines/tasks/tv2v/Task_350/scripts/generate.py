#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402


def indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(
            sorted(int(item.strip()) for item in value.split(",") if item.strip())
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not result or min(result) <= 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("must contain unique positive indices")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Task 350 V2V samples")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--sample-indices", type=indices, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--ffmpeg", default=imageio_ffmpeg.get_ffmpeg_exe())
    parser.add_argument("--report", type=Path)
    parser.add_argument("--publish-s3-uri")
    parser.add_argument("--generation-run-id")
    args = parser.parse_args()
    if bool(args.publish_s3_uri) != bool(args.generation_run_id):
        parser.error("--publish-s3-uri and --generation-run-id are required together")
    if args.publish_s3_uri and not args.formal:
        parser.error("S3 publication requires --formal")
    pipeline = TaskPipeline(
        PipelineConfig(
            args.raw_root.resolve(),
            args.output_root.resolve(),
            REPOSITORY_ROOT,
            args.ffmpeg,
            args.formal,
        ),
        args.candidate_manifest.resolve(),
    )
    selected = pipeline.select(args.sample_indices)
    report: dict[str, object] = {
        "schema": "task350-generation-report/1",
        "task_id": "Task_350",
        "formal": args.formal,
        "local_worktree_dirty": pipeline.local_dirty,
        "generation_commit": pipeline.commit,
        "candidate_manifest_sha256": pipeline.manifest["manifest_sha256"],
        "selected_candidate_indices": list(args.sample_indices),
        "selected_sample_ids": [candidate.sample_id for candidate in selected],
    }
    if not args.audit_only:
        report["results"] = list(pipeline.generate(selected))
        if args.publish_s3_uri:
            report["s3_objects"] = list(
                pipeline.publish(
                    selected, uri=args.publish_s3_uri, run_id=args.generation_run_id
                )
            )
    if args.report:
        pipeline.write_report(args.report.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
