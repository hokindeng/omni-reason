#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline.config import (
    FPS, FRAME_COUNT, PIPELINE_VERSION, PROMPT_TEMPLATE, TASK_ID, TASK_NAME,
)
from src.pipeline.pipeline import format_sample_id
from src.pipeline.render import (
    READABILITY_MARGINS,
    SOURCE_AXIS_FONT_SIZE,
    SOURCE_LEGEND_FONT_SIZE,
    SOURCE_TICK_FONT_SIZE,
    SOURCE_TITLE_FONT_SIZE,
)


def decoded_difference(sample_dir: Path) -> dict[str, float | int]:
    import imageio_ffmpeg

    input_reader = imageio_ffmpeg.read_frames(str(sample_dir / "input_video.mp4"), pix_fmt="rgb24")
    target_reader = imageio_ffmpeg.read_frames(str(sample_dir / "target_video.mp4"), pix_fmt="rgb24")
    input_meta = next(input_reader)
    target_meta = next(target_reader)
    if input_meta["size"] != target_meta["size"]:
        raise ValueError("Input/Target decoded geometry differs")
    size = tuple(input_meta["size"])
    clean_max_mean = 0.0
    post_max_mean = 0.0
    frames = 0
    for frames, (input_bytes, target_bytes) in enumerate(zip(input_reader, target_reader), start=1):
        input_frame = Image.frombytes("RGB", size, input_bytes)
        target_frame = Image.frombytes("RGB", size, target_bytes)
        difference = ImageChops.difference(input_frame, target_frame)
        mean = sum(ImageStat.Stat(difference).mean) / 3.0
        if frames <= FPS:
            clean_max_mean = max(clean_max_mean, mean)
        else:
            post_max_mean = max(post_max_mean, mean)
    input_reader.close()
    target_reader.close()
    if frames != FRAME_COUNT:
        raise ValueError(f"decoded frame count differs: {frames}")
    if clean_max_mean > 1.0:
        raise ValueError(f"clean opening differs materially: mean={clean_max_mean}")
    if post_max_mean < 0.25:
        raise ValueError(f"reasoning overlay is not visibly present: mean={post_max_mean}")
    return {
        "decoded_frames": frames,
        "clean_opening_max_mean_abs_rgb": clean_max_mean,
        "post_opening_max_mean_abs_rgb": post_max_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    samples = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if not samples:
        raise SystemExit("no sample directories found")
    results = []
    fingerprints: set[str] = set()
    plot_ids: set[tuple[str, int]] = set()
    for output_ordinal, sample_dir in enumerate(samples):
        metadata = validate_sample(sample_dir, args.expected_commit)
        expected_sample_id = format_sample_id(output_ordinal)
        if sample_dir.name != expected_sample_id or metadata["sample_id"] != expected_sample_id:
            raise ValueError(
                f"non-standard or non-sequential sample ID: {metadata['sample_id']}"
            )
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
            raise ValueError("task identity differs")
        if metadata["pipeline"]["version"] != PIPELINE_VERSION:
            raise ValueError("pipeline version differs")
        optional = metadata["optional"]
        if int(optional["output_ordinal"]) != output_ordinal:
            raise ValueError("output ordinal differs from standard sample ID")
        expected_prompt = PROMPT_TEMPLATE.format(question=str(optional["question"]).strip()) + "\n"
        if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError("Prompt does not match frozen question template")
        pair = (metadata["source"]["split"], int(optional["plot_image_index"]))
        if pair in plot_ids:
            raise ValueError(f"duplicate plot identity in output: {pair}")
        plot_ids.add(pair)
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        fingerprints.add(fingerprint)
        if not optional["reasoning_trace"]["operands"]:
            raise ValueError("reasoning trace has no operands")
        transform = optional.get("readability_transform", {})
        left, top, _, _ = READABILITY_MARGINS
        if transform.get("kind") != "annotation-guided-source-typography-enlargement":
            raise ValueError("readability transform kind differs")
        if transform.get("canvas_offset") != {"x": left, "y": top}:
            raise ValueError("readability canvas offset differs")
        if transform.get("font_sizes") != {
            "title": SOURCE_TITLE_FONT_SIZE,
            "axis_title": SOURCE_AXIS_FONT_SIZE,
            "tick_label": SOURCE_TICK_FONT_SIZE,
            "legend": SOURCE_LEGEND_FONT_SIZE,
        }:
            raise ValueError("readability font sizes differ")
        if transform.get("preserves") != ["data-mark-pixels", "values", "relationships"]:
            raise ValueError("readability preservation contract differs")
        rendered_canvas = transform.get("rendered_canvas")
        input_media = metadata["media"]["input"]
        if rendered_canvas != {"width": input_media["width"], "height": input_media["height"]}:
            raise ValueError("readability rendered canvas differs from media")
        source_trace = optional["reasoning_trace"]
        rendered_trace = optional.get("rendered_reasoning_trace", {})
        if (
            rendered_trace.get("operation") != source_trace["operation"]
            or rendered_trace.get("answer") != source_trace["answer"]
            or rendered_trace.get("expression") != source_trace["expression"]
        ):
            raise ValueError("rendered reasoning semantics differ from source")
        source_operands = source_trace["operands"]
        rendered_operands = rendered_trace.get("operands", [])
        if len(source_operands) != len(rendered_operands):
            raise ValueError("rendered operand count differs")
        for source_operand, rendered_operand in zip(source_operands, rendered_operands):
            for key in ("model", "category", "value"):
                if rendered_operand.get(key) != source_operand[key]:
                    raise ValueError(f"rendered operand {key} differs")
            source_bbox = source_operand["bbox"]
            rendered_bbox = rendered_operand["bbox"]
            expected_bbox = {
                "x": source_bbox["x"] + left,
                "y": source_bbox["y"] + top,
                "w": source_bbox["w"],
                "h": source_bbox["h"],
            }
            if rendered_bbox != expected_bbox:
                raise ValueError("rendered data-mark bbox is not an exact translation")
        results.append(
            {
                "sample_id": metadata["sample_id"],
                "pair": [pair[0], pair[1], int(optional["question_id"])],
                "operation": optional["reasoning_trace"]["operation"],
                **decoded_difference(sample_dir),
            }
        )
    report = {
        "schema": "task240-validation-audit/2",
        "valid": True,
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "samples": results,
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
