#!/usr/bin/env python3
"""Independent local audit for a Task_499 Validation/output directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import zip_longest
from pathlib import Path

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.base import validate_sample  # noqa: E402
from src.pipeline import config  # noqa: E402
from src.pipeline.sources import infer_location  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_relationship(sample: Path) -> dict[str, float]:
    readers = [
        imageio_ffmpeg.read_frames(str(sample / name), pix_fmt="rgb24")
        for name in ("input_video.mp4", "target_video.mp4")
    ]
    streams = [next(reader) for reader in readers]
    if streams[0]["size"] != streams[1]["size"]:
        raise ValueError(f"Input/Target geometry differs: {sample.name}")
    width, height = streams[0]["size"]
    top_sum = 0
    top_values = 0
    bottom_sum = 0
    bottom_values = 0
    frame_count = 0
    try:
        for input_bytes, target_bytes in zip_longest(*readers):
            if input_bytes is None or target_bytes is None:
                raise ValueError(f"Input/Target decoded frame counts differ: {sample.name}")
            input_frame = np.frombuffer(input_bytes, dtype=np.uint8).reshape(height, width, 3).astype(np.int16)
            target_frame = np.frombuffer(target_bytes, dtype=np.uint8).reshape(height, width, 3).astype(np.int16)
            difference = np.abs(input_frame - target_frame)
            top = difference[: height - config.BAR_HEIGHT]
            bottom = difference[height - config.BAR_HEIGHT :]
            top_sum += int(top.sum())
            top_values += int(top.size)
            bottom_sum += int(bottom.sum())
            bottom_values += int(bottom.size)
            frame_count += 1
    finally:
        for reader in readers:
            reader.close()
    top_mean = top_sum / top_values
    bottom_mean = bottom_sum / bottom_values
    if frame_count != config.OUTPUT_FRAMES:
        raise ValueError(f"decoded frame count differs from {config.OUTPUT_FRAMES}: {sample.name}")
    if top_mean > 15.0:
        raise ValueError(f"Target changes source content outside the bar: {sample.name} ({top_mean:.6f})")
    if bottom_mean < 5.0:
        raise ValueError(f"Target bar is not visibly distinct: {sample.name} ({bottom_mean:.6f})")
    if top_mean >= bottom_mean / 2:
        raise ValueError(f"Target change is not localized to the bar: {sample.name}")
    return {"top_mean_absolute_difference": top_mean, "bar_mean_absolute_difference": bottom_mean}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()
    samples = sorted(path for path in args.output_dir.iterdir() if path.is_dir())
    if not samples:
        raise ValueError("Validation output contains no samples")
    records = []
    sample_ids: set[str] = set()
    source_ids: set[str] = set()
    source_views: set[tuple[str, str]] = set()
    fingerprints: set[str] = set()
    for sample in samples:
        metadata = validate_sample(sample, args.pipeline_commit, sample.name)
        prefix = f"{config.TASK_ID}_{config.TASK_NAME}_"
        ordinal_text = sample.name.removeprefix(prefix)
        if (
            not sample.name.startswith(prefix)
            or len(ordinal_text) != 9
            or not ordinal_text.isdigit()
            or int(ordinal_text) >= config.EXPECTED_DATA_UNITS
        ):
            raise ValueError(f"noncanonical sample ID: {sample.name}")
        if metadata["task"] != {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"}:
            raise ValueError(f"task identity differs: {sample.name}")
        if metadata["pipeline"]["name"] != config.TASK_NAME or metadata["pipeline"]["version"] != config.PIPELINE_VERSION:
            raise ValueError(f"pipeline identity differs: {sample.name}")
        for role in ("input", "target"):
            media = metadata["media"][role]
            if (media["width"], media["height"], media["num_frames"]) != (
                config.OUTPUT_WIDTH,
                config.OUTPUT_HEIGHT,
                config.OUTPUT_FRAMES,
            ):
                raise ValueError(f"{role} output geometry/frame count differs: {sample.name}")
            if abs(float(media["fps"]) - config.OUTPUT_FPS) > 1e-9:
                raise ValueError(f"{role} output FPS differs: {sample.name}")
        source = metadata["source"]
        if source["dataset"] != config.SOURCE_DATASET or source["split"] != "all-annotated-videos":
            raise ValueError(f"source dataset/split differs: {sample.name}")
        if not source["uri"].startswith(f"{config.RAW_S3_URI}source/hyper-kvasir-videos.zip#"):
            raise ValueError(f"source URI differs: {sample.name}")
        if Path(source["uri"].split("#", 1)[1]).stem != source["sample_id"]:
            raise ValueError(f"source sample/member identity differs: {sample.name}")
        optional = metadata["optional"]
        expected_optional = {
            "finding",
            "anatomy_location",
            "temporal_view",
            "source_catalog_ordinal",
            "selected_source_interval_seconds",
            "original_complete_interval_seconds",
            "source_frame_count",
            "source_fps",
            "selected_frame_indices",
        }
        if set(optional) != expected_optional:
            raise ValueError(f"optional field set differs: {sample.name}")
        if optional["anatomy_location"] != infer_location(optional["finding"]):
            raise ValueError(f"anatomy location is not source-lexical: {sample.name}")
        source_frames = int(optional["source_frame_count"])
        source_fps = float(optional["source_fps"])
        if source_frames <= 0 or source_fps <= 0:
            raise ValueError(f"invalid source timing: {sample.name}")
        data_unit_ordinal = int(ordinal_text)
        expected_source_ordinal, view_index = divmod(
            data_unit_ordinal, len(config.TEMPORAL_VIEWS)
        )
        expected_view = config.TEMPORAL_VIEWS[view_index]
        if optional["source_catalog_ordinal"] != expected_source_ordinal:
            raise ValueError(f"source catalog ordinal differs: {sample.name}")
        if optional["temporal_view"] != expected_view:
            raise ValueError(f"temporal view differs from data-unit ordinal: {sample.name}")
        start_frame, end_frame = config.frame_bounds(source_frames, expected_view)
        expected_indices = [
            int(value)
            for value in np.rint(np.linspace(start_frame, end_frame, config.OUTPUT_FRAMES)).astype(int)
        ]
        if optional["selected_frame_indices"] != expected_indices:
            raise ValueError(f"selected frame indices differ: {sample.name}")
        expected_selected_interval = [
            round(start_frame / source_fps, 6),
            round(end_frame / source_fps, 6),
        ]
        expected_complete_end = (
            0.0 if source_frames <= 1 else round((source_frames - 1) / source_fps, 6)
        )
        if optional["selected_source_interval_seconds"] != expected_selected_interval:
            raise ValueError(f"selected source interval differs: {sample.name}")
        if optional["original_complete_interval_seconds"] != [0.0, expected_complete_end]:
            raise ValueError(f"complete source interval differs: {sample.name}")
        expected_prompt = config.prompt_for(
            optional["finding"],
            optional["anatomy_location"],
            expected_view,
            expected_selected_interval[0],
            expected_selected_interval[1],
            expected_complete_end,
        )
        if (sample / "prompt.txt").read_text(encoding="utf-8") != expected_prompt + "\n":
            raise ValueError(f"Prompt bytes differ: {sample.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        for value, seen, label in (
            (sample.name, sample_ids, "sample ID"),
            ((source["sample_id"], expected_view), source_views, "source/view identity"),
            (fingerprint, fingerprints, "fingerprint"),
        ):
            if value in seen:
                raise ValueError(f"duplicate {label}: {value}")
            seen.add(value)
        source_ids.add(source["sample_id"])
        relationship = decoded_relationship(sample)
        files = {name: {"bytes": (sample / name).stat().st_size, "sha256": sha256(sample / name)} for name in sorted(("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"))}
        records.append({"sample_id": sample.name, "metadata": metadata, "files": files, "relationship": relationship})
    result = {
        "schema_version": "task499-validation-audit/1",
        "valid": True,
        "sample_count": len(records),
        "unique_source_count": len(source_ids),
        "unique_source_view_count": len(source_views),
        "unique_fingerprint_count": len(fingerprints),
        "samples": records,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(records), "summary": str(args.summary_json)}, indent=2))


if __name__ == "__main__":
    main()
