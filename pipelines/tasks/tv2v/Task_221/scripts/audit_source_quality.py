#!/usr/bin/env python3
"""Full-source RGB quality census for Task 221 candidate filtering."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(
    os.environ.get("TASK221_TASK_ROOT", Path(__file__).resolve().parents[1])
).resolve()
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    FRAME_COUNT,
    SOURCE_SIZE,
    SPLIT_COUNTS,
    SPLIT_ORDER,
    VARIANTS,
)
from src.pipeline.pipeline import source_inventory  # noqa: E402


SCHEMA_VERSION = "task221-source-quality-census/1"
NEAR_BLACK_LEVELS = (1, 4, 8, 16)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar_value(value: Any) -> Any:
    array = np.asarray(value)
    if array.shape == ():
        result = array.item()
        return result.decode("utf-8") if isinstance(result, bytes) else result
    return array.tolist()


def audit_sample(
    sample: dict[str, Any],
    *,
    ordinal: int,
    variant: str,
    split: str,
    split_index: int,
) -> dict[str, Any]:
    video = np.asarray(sample["video"])
    expected_shape = (FRAME_COUNT, SOURCE_SIZE, SOURCE_SIZE, 3)
    if video.shape != expected_shape or video.dtype != np.uint8:
        raise ValueError(
            f"unexpected official RGB tensor: shape={video.shape} dtype={video.dtype}"
        )
    per_frame_max = video.max(axis=(1, 2, 3))
    per_frame_mean = video.mean(axis=(1, 2, 3))
    per_frame_std = video.std(axis=(1, 2, 3))
    return {
        "ordinal": ordinal,
        "variant": variant,
        "split": split,
        "split_index": split_index,
        "official_video_name": str(scalar_value(sample["metadata"]["video_name"])),
        "rgb_min": int(video.min()),
        "rgb_max": int(video.max()),
        "rgb_mean": float(video.mean()),
        "rgb_std": float(video.std()),
        "per_frame_max_min": int(per_frame_max.min()),
        "per_frame_max_max": int(per_frame_max.max()),
        "per_frame_mean_min": float(per_frame_mean.min()),
        "per_frame_mean_max": float(per_frame_mean.max()),
        "per_frame_std_max": float(per_frame_std.max()),
        "near_black_fraction": {
            str(level): float(np.mean(video <= level))
            for level in NEAR_BLACK_LEVELS
        },
    }


def empty_summary(variant: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "variant": variant,
        "sample_count": 0,
        "near_black_levels": list(NEAR_BLACK_LEVELS),
        "all_pixels_at_or_below": {str(level): 0 for level in NEAR_BLACK_LEVELS},
        "rgb_max_histogram": {},
        "minimum_rgb_max": 255,
        "lowest_rgb_max_samples": [],
    }


def update_summary(summary: dict[str, Any], record: dict[str, Any]) -> None:
    summary["sample_count"] += 1
    rgb_max = int(record["rgb_max"])
    key = str(rgb_max)
    summary["rgb_max_histogram"][key] = summary["rgb_max_histogram"].get(key, 0) + 1
    summary["minimum_rgb_max"] = min(summary["minimum_rgb_max"], rgb_max)
    for level in NEAR_BLACK_LEVELS:
        if rgb_max <= level:
            summary["all_pixels_at_or_below"][str(level)] += 1
    lowest = summary["lowest_rgb_max_samples"]
    lowest.append(
        {
            field: record[field]
            for field in (
                "ordinal", "variant", "split", "split_index",
                "official_video_name", "rgb_max", "rgb_mean", "rgb_std",
            )
        }
    )
    lowest.sort(key=lambda item: (item["rgb_max"], item["rgb_mean"], item["ordinal"]))
    del lowest[50:]


def write_summary(summary: dict[str, Any], ledger: Path, output: Path) -> None:
    summary["rgb_max_histogram"] = dict(
        sorted(summary["rgb_max_histogram"].items(), key=lambda item: int(item[0]))
    )
    summary["ledger_sha256"] = sha256_file(ledger)
    summary["ledger_bytes"] = ledger.stat().st_size
    summary["summary_digest"] = hashlib.sha256(canonical_json(summary)).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def scan_variant(args: argparse.Namespace) -> None:
    import tensorflow_datasets as tfds

    inventory = source_inventory()
    refs = {
        (item.split, item.split_index): item
        for item in inventory
        if item.variant == args.variant
    }
    expected = sum(SPLIT_COUNTS[args.variant].values())
    if len(refs) != expected:
        raise ValueError("variant candidate mapping does not match frozen split counts")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary = empty_summary(args.variant)
    scanned = 0
    with args.output_jsonl.open("w", encoding="utf-8") as ledger:
        for split in SPLIT_ORDER:
            split_expected = SPLIT_COUNTS[args.variant].get(split, 0)
            if not split_expected:
                continue
            dataset = tfds.load(
                f"{args.variant}/128x128",
                data_dir=str(args.data_dir),
                split=split,
                shuffle_files=False,
                download=False,
            )
            observed = 0
            for split_index, sample in enumerate(tfds.as_numpy(dataset)):
                ref = refs[(split, split_index)]
                record = audit_sample(
                    sample,
                    ordinal=ref.ordinal,
                    variant=args.variant,
                    split=split,
                    split_index=split_index,
                )
                ledger.write(json.dumps(record, sort_keys=True) + "\n")
                update_summary(summary, record)
                observed += 1
                scanned += 1
                if observed % 250 == 0:
                    print(f"{args.variant}/{split}: {observed}/{split_expected}", flush=True)
                if args.max_samples is not None and scanned >= args.max_samples:
                    break
            if args.max_samples is None and observed != split_expected:
                raise ValueError(
                    f"{args.variant}/{split} count mismatch: {observed} != {split_expected}"
                )
            if args.max_samples is not None and scanned >= args.max_samples:
                break
    write_summary(summary, args.output_jsonl, args.output_summary)


def merge_summaries(args: argparse.Namespace) -> None:
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    variants = [item["variant"] for item in summaries]
    if sorted(variants) != sorted(VARIANTS):
        raise ValueError(f"expected one summary for every MOVi variant, got {variants}")
    merged = empty_summary("all")
    merged["variant_summaries"] = []
    for item in summaries:
        merged["sample_count"] += int(item["sample_count"])
        merged["minimum_rgb_max"] = min(
            merged["minimum_rgb_max"], int(item["minimum_rgb_max"])
        )
        merged["variant_summaries"].append(
            {
                "variant": item["variant"],
                "sample_count": item["sample_count"],
                "ledger_sha256": item["ledger_sha256"],
                "ledger_bytes": item["ledger_bytes"],
                "summary_digest": item["summary_digest"],
            }
        )
        for key, value in item["all_pixels_at_or_below"].items():
            merged["all_pixels_at_or_below"][key] += int(value)
        for key, value in item["rgb_max_histogram"].items():
            merged["rgb_max_histogram"][key] = (
                merged["rgb_max_histogram"].get(key, 0) + int(value)
            )
        merged["lowest_rgb_max_samples"].extend(item["lowest_rgb_max_samples"])
    merged["lowest_rgb_max_samples"].sort(
        key=lambda item: (item["rgb_max"], item["rgb_mean"], item["ordinal"])
    )
    del merged["lowest_rgb_max_samples"][50:]
    merged["variant_summaries"].sort(key=lambda item: item["variant"])
    merged["rgb_max_histogram"] = dict(
        sorted(merged["rgb_max_histogram"].items(), key=lambda item: int(item[0]))
    )
    merged["summary_digest"] = hashlib.sha256(canonical_json(merged)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(merged, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    scan = subparsers.add_parser("scan")
    scan.add_argument("--data-dir", type=Path, required=True)
    scan.add_argument("--variant", choices=VARIANTS, required=True)
    scan.add_argument("--output-jsonl", type=Path, required=True)
    scan.add_argument("--output-summary", type=Path, required=True)
    scan.add_argument("--max-samples", type=int)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--inputs", type=Path, nargs="+", required=True)
    merge.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "scan":
        scan_variant(args)
    else:
        merge_summaries(args)


if __name__ == "__main__":
    main()
