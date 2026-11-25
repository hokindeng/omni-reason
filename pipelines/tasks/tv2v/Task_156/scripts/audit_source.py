#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import MeViSSource, PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.config import SOURCE_SPLITS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit MeViS train/valid_u metadata, frames, expressions, and RLE masks"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-root", type=Path)
    source.add_argument("--raw-s3-prefix")
    parser.add_argument("--aws-profile")
    parser.add_argument(
        "--deep-jpeg",
        action="store_true",
        help="Open and verify every local JPEG and its RLE geometry",
    )
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository_root = PIPELINE_ROOT.parents[2]
    config = PipelineConfig(
        raw_root=args.raw_root.resolve() if args.raw_root else None,
        raw_s3_prefix=(args.raw_s3_prefix.rstrip("/") if args.raw_s3_prefix else None),
        aws_profile=args.aws_profile,
        output_root=PIPELINE_ROOT / "output",
        repository_root=repository_root,
    )
    source = MeViSSource(
        raw_root=config.raw_root,
        raw_s3_prefix=config.raw_s3_prefix,
        aws_profile=config.aws_profile,
    )
    pipeline = TaskPipeline(config, source)
    candidates, exclusions = pipeline.inventory()
    report = pipeline.inventory_report(candidates, exclusions)

    per_split: dict[str, dict[str, object]] = {}
    records_by_video = {
        (candidate.record.split, candidate.record.video_id): candidate.record
        for candidate in candidates
    }
    for split in SOURCE_SPLITS:
        meta = source._json(split, "meta_expressions.json")
        masks = source._json(split, "mask_dict.json")
        videos = meta["videos"]
        expression_count = sum(len(item["expressions"]) for item in videos.values())
        frame_count = sum(len(item["frames"]) for item in videos.values())
        split_report: dict[str, object] = {
            "meta_video_count": len(videos),
            "meta_expression_count": expression_count,
            "unique_frame_count": frame_count,
            "mask_annotation_id_count": len(masks),
        }
        if source.raw_root is not None:
            jpeg_root = source.raw_root / split / "JPEGImages"
            observed_video_dirs = sorted(
                item.name for item in jpeg_root.iterdir() if item.is_dir()
            )
            expected_video_dirs = sorted(videos)
            if observed_video_dirs != expected_video_dirs:
                raise ValueError(
                    f"{split} JPEG video directories do not match meta_expressions.json"
                )
            observed_jpegs = 0
            deep_verified = 0
            for video_id in expected_video_dirs:
                expected_frames = sorted(videos[video_id]["frames"])
                video_root = jpeg_root / video_id
                observed_frames = sorted(
                    path.stem
                    for path in video_root.iterdir()
                    if path.suffix.lower() == ".jpg"
                )
                if observed_frames != expected_frames:
                    raise ValueError(
                        f"{split}/{video_id} JPEG files do not match metadata frames"
                    )
                observed_jpegs += len(observed_frames)
                if args.deep_jpeg:
                    record = records_by_video.get((split, video_id))
                    expected_size = (
                        (record.width, record.height) if record is not None else None
                    )
                    for frame_name in expected_frames:
                        path = video_root / f"{frame_name}.jpg"
                        with Image.open(path) as image:
                            if image.format != "JPEG":
                                raise ValueError(f"Not JPEG: {path}")
                            if expected_size is None:
                                expected_size = image.size
                            if image.size != expected_size:
                                raise ValueError(
                                    f"JPEG/RLE geometry mismatch: {path} {image.size}"
                                )
                            image.verify()
                        deep_verified += 1
            split_report["observed_jpeg_count"] = observed_jpegs
            split_report["deep_verified_jpeg_count"] = deep_verified
        per_split[split] = split_report
    report["split_source_audit"] = per_split
    report["deep_jpeg"] = args.deep_jpeg
    report["source_audit_result"] = "PASS"
    TaskPipeline.write_report(args.report.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
