#!/usr/bin/env python3
"""Independently audit Task 402 four-file outputs against the frozen inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import validate_metadata_set  # noqa: E402
from src.pipeline import CoinVEPipeline, GenerationConfig  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    probe_video,
    validate_input_transcode,
    validate_inventory_facts,
    validate_pair,
    validate_sample,
    video_facts_from_record,
    video_facts_record,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=PIPELINE_ROOT / "verification/source_inventory.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pipeline = CoinVEPipeline(
        GenerationConfig(
            repository_root=PIPELINE_ROOT.parents[2],
            inventory_path=args.inventory.resolve(),
            output_root=args.output_root.resolve(),
            expected_commit=args.expected_commit,
        )
    )
    by_id = {item.sample_id: item for item in pipeline.candidates}
    directories = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if not directories:
        raise ValueError("Task 402 audit found no sample directories")
    records = []
    for directory in directories:
        candidate = by_id.get(directory.name)
        if candidate is None:
            raise ValueError(f"unexpected Task 402 sample directory: {directory.name}")
        record = candidate.record
        raw_input_facts = video_facts_from_record(record["input"]["media"])
        input_preflight = probe_video(directory / "input_video.mp4", full_decode=False)
        target_preflight = probe_video(directory / "target_video.mp4", full_decode=False)
        validate_inventory_facts(target_preflight, record["target"]["media"], role="Target")
        validate_pair(raw_input_facts, target_preflight)
        validate_input_transcode(raw_input_facts, input_preflight)
        validate_pair(input_preflight, target_preflight)
        expected = pipeline._metadata(
            candidate, raw_input_facts, input_preflight, target_preflight
        )
        input_facts, target_facts = validate_sample(
            directory,
            expected_prompt=candidate.prompt,
            expected_metadata=expected,
            expected_commit=args.expected_commit,
            expected_input=video_facts_record(input_preflight),
            expected_target=record["target"]["media"],
        )
        records.append(
            {
                "sample_id": candidate.sample_id,
                "candidate_index": candidate.index,
                "metadata_line_number": candidate.line_number,
                "instruction_count": len(candidate.instructions),
                "input_sha256": input_facts.sha256,
                "target_sha256": target_facts.sha256,
                "num_frames": input_facts.num_frames,
                "timeline_sha256": input_facts.timeline_sha256,
                "full_decode": "PASS",
                "same_metadata_row": True,
                "native_source_member_bound": True,
                "input_browser_compatibility_transcode": True,
                "target_publisher_bytes_preserved": True,
                "no_reference": True,
                "editing_model_run": False,
            }
        )
    metadata_audit = validate_metadata_set(
        [directory / "metadata.json" for directory in directories],
        expected_commit=args.expected_commit,
    )
    result = {
        "schema_version": "task402-output-audit/1",
        "status": "PASS",
        "sample_count": len(records),
        "sample_ids": [item["sample_id"] for item in records],
        "instruction_count_coverage": sorted(item["instruction_count"] for item in records),
        "metadata_audit": metadata_audit,
        "checks": {
            "exact_four_files": True,
            "metadata_1_2": True,
            "producing_commit": True,
            "ordered_publisher_prompts": True,
            "strict_same_row_pairing": True,
            "exact_raw_version_and_sha": True,
            "publisher_native_minimum_81_frames": True,
            "equal_frame_count_and_timeline": True,
            "full_decode": True,
            "no_reference": True,
            "input_h264_yuv420p_faststart": True,
            "input_no_interpolation_or_padding": True,
            "target_no_transcode": True,
            "publisher_target_no_editing_model": True,
        },
        "samples": records,
    }
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite audit: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
