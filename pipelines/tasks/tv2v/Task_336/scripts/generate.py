from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import PipelineConfig  # noqa: E402
from src.pipeline.pipeline import TaskPipeline  # noqa: E402


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def indices(value: str) -> tuple[int, ...]:
    parsed = tuple(int(x) for x in value.split(",") if x != "")
    if not parsed or any(x < 0 for x in parsed) or len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("indices must be unique non-negative integers")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--meta-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--num-samples", type=positive)
    selection.add_argument("--sample-indices", type=indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PipelineConfig(args.raw_root.resolve(), args.meta_json.resolve(), args.output_root.resolve(), REPOSITORY_ROOT, args.formal, args.ffmpeg, args.ffprobe)
    pipeline = TaskPipeline(config)
    candidates = pipeline.inventory()
    selected = pipeline.select(candidates, num_samples=args.num_samples, sample_indices=args.sample_indices) if not args.all_samples else candidates
    report = {
        "schema": "task336-generation-report/1",
        "candidate_count": len(candidates),
        "selected_indices": [x.index for x in selected],
        "selected_sample_ids": [x.sample_id for x in selected],
        "generation_commit": pipeline.commit,
        "formal": args.formal,
    }
    if args.audit_only:
        report["candidates"] = [
            {
                "index": candidate.index,
                "sample_id": candidate.sample_id,
                "stable_key": candidate.stable_key,
                "video_id": candidate.video_id,
                "object_id": candidate.object_id,
                "start": candidate.start,
                "end": candidate.start + len(candidate.frame_names) - 1,
                "first_frame_pixels": candidate.first_frame_pixels,
            }
            for candidate in candidates
        ]
    if not args.audit_only:
        report["results"] = pipeline.generate(selected)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
