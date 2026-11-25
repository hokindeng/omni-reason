#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import FILES, validate_sample  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CRF_LADDER,
    PROMPT,
    SEGMENTATION_MODE,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.media import audit_pair  # noqa: E402
from src.pipeline.segmentation import plan_b  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit")
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()
    records = []
    coverage: dict[str, list[tuple[int, int, bool, str]]] = {}
    source_frame_counts: dict[str, int] = {}
    for sample_dir in sorted(
        path for path in args.output_root.iterdir() if path.is_dir()
    ):
        if {path.name for path in sample_dir.iterdir()} != FILES:
            raise ValueError(f"four-file mismatch: {sample_dir}")
        metadata = validate_sample(sample_dir, args.expected_commit)
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
            raise ValueError(f"task contract mismatch: {sample_dir}")
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"prompt mismatch: {sample_dir}")
        pair = audit_pair(
            sample_dir / "input_video.mp4", sample_dir / "target_video.mp4"
        )
        crf = metadata["optional"]["degradation"]["crf"]
        if crf not in CRF_LADDER:
            raise ValueError(f"unexpected CRF: {sample_dir}")
        segmentation = metadata["optional"]["segmentation"]
        if segmentation["mode"] != SEGMENTATION_MODE:
            raise ValueError(f"unexpected segmentation mode: {sample_dir}")
        start = int(segmentation["source_frame_start"])
        end = int(segmentation["source_frame_end_exclusive"])
        if end - start != pair.num_frames:
            raise ValueError(f"segment frame range mismatch: {sample_dir}")
        source_sha256 = metadata["optional"]["source_binding"]["sha256"]
        source_frame_count = int(
            metadata["optional"]["source_binding"]["actual_decoded_frames"]
        )
        previous_count = source_frame_counts.setdefault(
            source_sha256, source_frame_count
        )
        if previous_count != source_frame_count:
            raise ValueError(f"inconsistent source frame count: {source_sha256}")
        tail_merged = bool(segmentation["tail_merged_into_previous"])
        coverage.setdefault(source_sha256, []).append(
            (start, end, tail_merged, sample_dir.name)
        )
        records.append(
            {
                "sample_id": sample_dir.name,
                "crf": crf,
                "psnr_db": round(pair.psnr_db, 6),
                "ssim": round(pair.ssim, 6),
                "frames": pair.num_frames,
                "width": pair.width,
                "height": pair.height,
                "fps": pair.fps,
                "source_sha256": source_sha256,
                "source_frame_start": start,
                "source_frame_end_exclusive": end,
                "tail_merged_into_previous": tail_merged,
            }
        )
    if not records:
        raise ValueError("no samples found")
    for source_sha256, ranges in coverage.items():
        ranges.sort()
        expected = [
            (segment.start_frame, segment.end_frame, segment.tail_merged)
            for segment in plan_b(source_frame_counts[source_sha256])
        ]
        observed = [(start, end, tail_merged) for start, end, tail_merged, _ in ranges]
        if observed != expected:
            raise ValueError(
                f"source does not exactly match Mode B plan: {source_sha256}"
            )
    report = {
        "schema_version": "task378-output-audit/2",
        "source_count": len(coverage),
        "sample_count": len(records),
        "status": "PASS",
        "samples": records,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
