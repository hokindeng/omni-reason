#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline.config import PALETTE
from src.pipeline.pipeline import colorize, eligibility, encode_video, identity_order
from src.pipeline.source import SourceRecord, decode_record, iter_tfrecord, shard_index, train_shards


def decode_video(path: Path) -> np.ndarray:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
        width, height = metadata["size"]
        frames = [
            np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3).copy()
            for frame in reader
        ]
    finally:
        reader.close()
    return np.stack(frames)


def psnr(observed: np.ndarray, expected: np.ndarray) -> float:
    mse = float(np.mean((observed.astype(np.float64) - expected.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_source(raw_root: Path, metadata: dict) -> dict:
    wanted_shard = metadata["optional"]["source_shard"]
    wanted_record = metadata["optional"]["source_record_index"]
    paths = [path for path in train_shards(raw_root) if path.name == wanted_shard]
    if len(paths) != 1:
        raise ValueError(f"expected exactly one source shard {wanted_shard}")
    path = paths[0]
    for index, payload in iter_tfrecord(path):
        if index == wanted_record:
            return decode_record(SourceRecord(path, shard_index(path), index, payload))
    raise ValueError("source record not found")


def load_sources(raw_root: Path, metadata_items: list[dict]) -> dict[tuple[str, int], dict]:
    needed: dict[str, set[int]] = {}
    for metadata in metadata_items:
        optional = metadata["optional"]
        needed.setdefault(optional["source_shard"], set()).add(
            optional["source_record_index"]
        )
    available = {path.name: path for path in train_shards(raw_root)}
    result = {}
    for name, record_indexes in needed.items():
        if name not in available:
            raise ValueError(f"missing source shard: {name}")
        path = available[name]
        for index, payload in iter_tfrecord(path):
            if index in record_indexes:
                result[(name, index)] = decode_record(
                    SourceRecord(path, shard_index(path), index, payload)
                )
            if index >= max(record_indexes):
                break
    missing = {
        (name, index)
        for name, indexes in needed.items()
        for index in indexes
        if (name, index) not in result
    }
    if missing:
        raise ValueError(f"source records not found: {sorted(missing)}")
    return result


def palette_metrics(observed: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    palette = np.asarray(((0, 0, 0), *PALETTE), dtype=np.int16)
    observed_i = observed.astype(np.int16)
    expected_i = expected.astype(np.int16)
    observed_index = np.argmin(
        np.sum((observed_i[..., None, :] - palette) ** 2, axis=-1), axis=-1
    )
    expected_index = np.argmin(
        np.sum((expected_i[..., None, :] - palette) ** 2, axis=-1), axis=-1
    )
    matches = observed_index == expected_index
    interior = np.ones(expected_index.shape, dtype=bool)
    interior[:, 1:, :] &= expected_index[:, 1:, :] == expected_index[:, :-1, :]
    interior[:, :-1, :] &= expected_index[:, :-1, :] == expected_index[:, 1:, :]
    interior[:, :, 1:] &= expected_index[:, :, 1:] == expected_index[:, :, :-1]
    interior[:, :, :-1] &= expected_index[:, :, :-1] == expected_index[:, :, 1:]
    expected_foreground = expected_index != 0
    observed_foreground = observed_index != 0
    intersection = np.count_nonzero(expected_foreground & observed_foreground)
    union = np.count_nonzero(expected_foreground | observed_foreground)
    return {
        "all_pixel_accuracy": float(np.mean(matches)),
        "non_boundary_pixel_accuracy": float(np.mean(matches[interior])),
        "foreground_iou": float(intersection / union),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directories = sorted(path for path in args.sample_root.iterdir() if path.is_dir())
    metadata_items = [validate_sample(directory, args.expected_commit) for directory in directories]
    samples = []
    grouped: dict[str, list[tuple[Path, dict]]] = defaultdict(list)
    for directory, metadata in zip(directories, metadata_items, strict=True):
        grouped[metadata["optional"]["source_shard"]].append((directory, metadata))
    for shard_name in sorted(grouped):
        batch = grouped[shard_name]
        sources = load_sources(args.raw_root, [metadata for _, metadata in batch])
        for directory, metadata in batch:
            optional = metadata["optional"]
            source = sources[(optional["source_shard"], optional["source_record_index"])]
            accepted, diagnostics = eligibility(source)
            if not accepted:
                raise ValueError(f"generated source is no longer eligible: {directory.name}")
            order = identity_order(source["segmentations"], diagnostics)
            expected_target = colorize(source["segmentations"], order)
            observed_input = decode_video(directory / "input_video.mp4")
            observed_target = decode_video(directory / "target_video.mp4")
            palette = palette_metrics(observed_target, expected_target)
            with tempfile.TemporaryDirectory(prefix="task491-audit-") as temporary_name:
                temporary = Path(temporary_name)
                reference_input = temporary / "input_video.mp4"
                reference_target = temporary / "target_video.mp4"
                encode_video(source["video"], reference_input)
                encode_video(expected_target, reference_target)
                reference_input_sha256 = sha256_file(reference_input)
                reference_target_sha256 = sha256_file(reference_target)
            item = {
                "sample_id": directory.name,
                "input_sha256": sha256_file(directory / "input_video.mp4"),
                "target_sha256": sha256_file(directory / "target_video.mp4"),
                "reference_input_sha256": reference_input_sha256,
                "reference_target_sha256": reference_target_sha256,
                "input_rgb_psnr_db": psnr(observed_input, source["video"]),
                "target_rgb_psnr_db": psnr(observed_target, expected_target),
                "target_nearest_palette_all_pixel_accuracy": palette["all_pixel_accuracy"],
                "target_nearest_palette_non_boundary_accuracy": palette[
                    "non_boundary_pixel_accuracy"
                ],
                "target_foreground_iou": palette["foreground_iou"],
                "frame_count": int(observed_input.shape[0]),
                "shape": list(observed_input.shape[1:]),
            }
            item["pass"] = (
                item["input_sha256"] == item["reference_input_sha256"]
                and item["target_sha256"] == item["reference_target_sha256"]
                and item["frame_count"] == 24
                and item["shape"] == [256, 256, 3]
            )
            samples.append(item)
    samples.sort(key=lambda item: item["sample_id"])
    result = {
        "schema_version": "task491-validation-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(samples),
        "all_pass": bool(samples) and all(item["pass"] for item in samples),
        "acceptance": {
            "input": "byte-identical to deterministic H.264/yuv420p reference encoding",
            "target": "byte-identical to deterministic H.264/yuv420p reference encoding",
            "informational_metrics": [
                "input_rgb_psnr_db",
                "target_rgb_psnr_db",
                "target_nearest_palette_all_pixel_accuracy",
                "target_nearest_palette_non_boundary_accuracy",
                "target_foreground_iou",
            ],
        },
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
