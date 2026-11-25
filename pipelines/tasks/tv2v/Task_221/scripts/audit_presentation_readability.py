#!/usr/bin/env python3
"""Full-source census for Task 221 overlay readability policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(
    os.environ.get("TASK221_TASK_ROOT", Path(__file__).resolve().parents[1])
).resolve()
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    DISPLAY_SIZE,
    SOURCE_SIZE,
    SPLIT_COUNTS,
    SPLIT_ORDER,
    VARIANTS,
    VISIBILITY_THRESHOLD,
)
from src.pipeline.pipeline import (  # noqa: E402
    CENTER_FALLBACK_THRESHOLD,
    source_inventory,
    resolve_image_position_order,
    segmentation_centers,
)


SCHEMA_VERSION = "task221-presentation-readability-census/1"
VISIBILITY_THRESHOLDS = (20, 32, 48, 64, 96, 128)
EDGE_MARGINS_SOURCE_PIXELS = (0, 1, 2)
MARKER_RADIUS_OUTPUT_PIXELS = 4.0
TINY_FIRST_APPEARANCE_PIXELS = 64
NARROW_FIRST_APPEARANCE_PIXELS = 4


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


def policy_name(visibility_threshold: int, edge_margin: int) -> str:
    return f"visibility_{visibility_threshold}_edge_{edge_margin}"


def frame_geometry(
    segmentation: np.ndarray,
    current_centers_xy: np.ndarray,
    prompt_centers_xy: np.ndarray,
    instance_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = segmentation.shape[0]
    visible_pixels = np.zeros(frames, dtype=np.int64)
    bbox_width = np.zeros(frames, dtype=np.int64)
    bbox_height = np.zeros(frames, dtype=np.int64)
    current_edge_distance = np.full(frames, np.nan, dtype=np.float64)
    prompt_edge_distance = np.full(frames, np.nan, dtype=np.float64)
    for frame_index in range(frames):
        ys, xs = np.where(segmentation[frame_index] == instance_index + 1)
        if not len(xs):
            continue
        visible_pixels[frame_index] = len(xs)
        bbox_width[frame_index] = int(xs.max() - xs.min() + 1)
        bbox_height[frame_index] = int(ys.max() - ys.min() + 1)
        current_center = current_centers_xy[instance_index, frame_index]
        prompt_center = prompt_centers_xy[instance_index, frame_index]
        if np.all(np.isfinite(current_center)):
            x_source = float(current_center[0]) * SOURCE_SIZE
            y_source = float(current_center[1]) * SOURCE_SIZE
            current_edge_distance[frame_index] = min(
                x_source,
                SOURCE_SIZE - x_source,
                y_source,
                SOURCE_SIZE - y_source,
            )
        if np.all(np.isfinite(prompt_center)):
            x_source = float(prompt_center[0]) * SOURCE_SIZE
            y_source = float(prompt_center[1]) * SOURCE_SIZE
            prompt_edge_distance[frame_index] = min(
                x_source,
                SOURCE_SIZE - x_source,
                y_source,
                SOURCE_SIZE - y_source,
            )
    return (
        visible_pixels,
        bbox_width,
        bbox_height,
        current_edge_distance,
        prompt_edge_distance,
    )


def resolve_audit_centers(
    sample: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Resolve both current-renderer and Prompt-visible center policies."""
    official, order, order_error = resolve_image_position_order(sample)
    segmentation = np.asarray(sample["segmentations"])[..., 0]
    visible = segmentation_centers(segmentation, official.shape[0])
    visibility = np.asarray(sample["instances"]["visibility"], dtype=np.float64)
    current = np.full_like(official, np.nan, dtype=np.float64)
    prompt = np.full_like(official, np.nan, dtype=np.float64)
    current_official = current_fallback = current_unresolved = 0
    prompt_official = prompt_fallback = 0
    for instance_index in range(official.shape[0]):
        for frame_index in range(official.shape[1]):
            official_center = official[instance_index, frame_index]
            visible_center = visible[instance_index, frame_index]
            official_finite = bool(np.all(np.isfinite(official_center)))
            official_on_screen = bool(
                official_finite
                and np.all((official_center >= 0.0) & (official_center <= 1.0))
            )
            visible_finite = bool(np.all(np.isfinite(visible_center)))
            distance = (
                float(np.linalg.norm(official_center - visible_center))
                if official_finite and visible_finite
                else float("inf")
            )
            official_consistent = bool(
                official_on_screen
                and visible_finite
                and distance <= CENTER_FALLBACK_THRESHOLD
            )
            if official_consistent:
                current[instance_index, frame_index] = official_center
                current_official += 1
            elif visible_finite:
                current[instance_index, frame_index] = visible_center
                current_fallback += 1
            elif official_on_screen:
                current[instance_index, frame_index] = official_center
                current_official += 1
            elif visibility[instance_index, frame_index] >= VISIBILITY_THRESHOLD:
                current_unresolved += 1
            if not visible_finite:
                continue
            if official_consistent:
                prompt[instance_index, frame_index] = official_center
                prompt_official += 1
            else:
                prompt[instance_index, frame_index] = visible_center
                prompt_fallback += 1
    return current, prompt, {
        "image_position_order": order,
        "median_image_position_vs_segmentation_error_normalized": order_error,
        "current_official_frames": current_official,
        "current_fallback_frames": current_fallback,
        "current_unresolved_qualified_frames": current_unresolved,
        "prompt_official_frames": prompt_official,
        "prompt_fallback_frames": prompt_fallback,
    }


def audit_sample(
    sample: dict[str, Any],
    *,
    ordinal: int,
    variant: str,
    split: str,
    split_index: int,
) -> dict[str, Any]:
    segmentation = np.asarray(sample["segmentations"])[..., 0]
    current_centers_xy, prompt_centers_xy, center_diagnostics = (
        resolve_audit_centers(sample)
    )
    instance_count = prompt_centers_xy.shape[0]
    policies: dict[str, dict[str, Any]] = {
        policy_name(threshold, margin): {
            "eligible_tracks": 0,
            "eligible_frames": 0,
            "first_frame_delay_sum": 0,
            "first_frame_delay_max": 0,
        }
        for threshold in VISIBILITY_THRESHOLDS
        for margin in EDGE_MARGINS_SOURCE_PIXELS
    }
    official_visibility = np.asarray(
        sample["instances"]["visibility"], dtype=np.float64
    )
    current_eligible_tracks = 0
    current_qualified_tracks = 0
    current_qualified_frames = 0
    current_eligible_frames = 0
    current_only_frames = 0
    segmentation_only_frames = 0
    current_marker_clipped_frames = 0
    current_unresolved_frames = 0
    current_risky_first_assignments: list[dict[str, Any]] = []
    baseline_eligible_tracks = 0
    baseline_eligible_frames = 0
    baseline_marker_clipped_frames = 0
    baseline_near_edge_frames = 0
    baseline_tiny_frames = 0
    risky_first_assignments: list[dict[str, Any]] = []
    for instance_index in range(instance_count):
        (
            visible_pixels,
            bbox_width,
            bbox_height,
            current_edge_distance,
            prompt_edge_distance,
        ) = frame_geometry(
            segmentation,
            current_centers_xy,
            prompt_centers_xy,
            instance_index,
        )
        current_finite_center = np.all(
            np.isfinite(current_centers_xy[instance_index]), axis=-1
        )
        prompt_finite_center = np.all(
            np.isfinite(prompt_centers_xy[instance_index]), axis=-1
        )
        current_qualified_mask = (
            official_visibility[instance_index] >= VISIBILITY_THRESHOLD
        )
        current_mask = current_qualified_mask & current_finite_center
        baseline_mask = (
            (visible_pixels >= VISIBILITY_THRESHOLD) & prompt_finite_center
        )
        if np.any(current_qualified_mask):
            current_qualified_tracks += 1
            current_qualified_frames += int(current_qualified_mask.sum())
        current_unresolved_frames += int(
            np.count_nonzero(current_qualified_mask & ~current_finite_center)
        )
        current_only_frames += int(
            np.count_nonzero(current_qualified_mask & ~baseline_mask)
        )
        segmentation_only_frames += int(
            np.count_nonzero(baseline_mask & ~current_qualified_mask)
        )
        current_frames = np.flatnonzero(current_mask)
        if len(current_frames):
            current_eligible_tracks += 1
            current_eligible_frames += int(current_mask.sum())
            current_marker_clipped_frames += int(
                np.count_nonzero(
                    current_mask
                    & np.isfinite(current_edge_distance)
                    & (
                        current_edge_distance
                        < MARKER_RADIUS_OUTPUT_PIXELS * SOURCE_SIZE / DISPLAY_SIZE
                    )
                )
            )
            current_first = int(current_frames[0])
            current_first_pixels = int(visible_pixels[current_first])
            current_first_edge = float(current_edge_distance[current_first])
            current_first_width = int(bbox_width[current_first])
            current_first_height = int(bbox_height[current_first])
            current_risks = []
            if current_first_pixels < VISIBILITY_THRESHOLD:
                current_risks.append("below-prompt-pixel-threshold")
            if (
                math.isfinite(current_first_edge)
                and current_first_edge
                < MARKER_RADIUS_OUTPUT_PIXELS * SOURCE_SIZE / DISPLAY_SIZE
            ):
                current_risks.append("marker-clipped")
            if current_first_pixels < TINY_FIRST_APPEARANCE_PIXELS:
                current_risks.append("tiny-first-appearance")
            if (
                min(current_first_width, current_first_height)
                < NARROW_FIRST_APPEARANCE_PIXELS
            ):
                current_risks.append("narrow-first-appearance")
            if current_risks:
                current_risky_first_assignments.append(
                    {
                        "source_instance_index": instance_index,
                        "first_frame": current_first,
                        "official_visibility": float(
                            official_visibility[instance_index, current_first]
                        ),
                        "visible_segmentation_pixels": current_first_pixels,
                        "bbox_width": current_first_width,
                        "bbox_height": current_first_height,
                        "center_xy": current_centers_xy[
                            instance_index, current_first
                        ].tolist(),
                        "edge_distance_source_pixels": current_first_edge,
                        "risks": current_risks,
                    }
                )
        baseline_frames = np.flatnonzero(baseline_mask)
        if len(baseline_frames):
            baseline_eligible_tracks += 1
            baseline_eligible_frames += int(baseline_mask.sum())
            baseline_marker_clipped_frames += int(
                np.count_nonzero(
                    baseline_mask
                    & np.isfinite(prompt_edge_distance)
                    & (
                        prompt_edge_distance
                        < MARKER_RADIUS_OUTPUT_PIXELS * SOURCE_SIZE / DISPLAY_SIZE
                    )
                )
            )
            baseline_near_edge_frames += int(
                np.count_nonzero(
                    baseline_mask
                    & np.isfinite(prompt_edge_distance)
                    & (prompt_edge_distance < 2.0)
                )
            )
            baseline_tiny_frames += int(
                np.count_nonzero(
                    baseline_mask & (visible_pixels < TINY_FIRST_APPEARANCE_PIXELS)
                )
            )
            first_frame = int(baseline_frames[0])
            first_pixels = int(visible_pixels[first_frame])
            first_edge = float(prompt_edge_distance[first_frame])
            first_width = int(bbox_width[first_frame])
            first_height = int(bbox_height[first_frame])
            risks = []
            if (
                math.isfinite(first_edge)
                and first_edge
                < MARKER_RADIUS_OUTPUT_PIXELS * SOURCE_SIZE / DISPLAY_SIZE
            ):
                risks.append("marker-clipped")
            if first_pixels < TINY_FIRST_APPEARANCE_PIXELS:
                risks.append("tiny-first-appearance")
            if min(first_width, first_height) < NARROW_FIRST_APPEARANCE_PIXELS:
                risks.append("narrow-first-appearance")
            if risks:
                risky_first_assignments.append(
                    {
                        "source_instance_index": instance_index,
                        "first_frame": first_frame,
                        "visible_pixels": first_pixels,
                        "bbox_width": first_width,
                        "bbox_height": first_height,
                        "center_xy": prompt_centers_xy[
                            instance_index, first_frame
                        ].tolist(),
                        "edge_distance_source_pixels": first_edge,
                        "risks": risks,
                    }
                )
        baseline_first = int(baseline_frames[0]) if len(baseline_frames) else None
        for threshold in VISIBILITY_THRESHOLDS:
            for margin in EDGE_MARGINS_SOURCE_PIXELS:
                name = policy_name(threshold, margin)
                mask = (
                    (visible_pixels >= threshold)
                    & np.isfinite(prompt_edge_distance)
                    & (prompt_edge_distance >= margin)
                )
                eligible_frames = np.flatnonzero(mask)
                if not len(eligible_frames):
                    continue
                policies[name]["eligible_tracks"] += 1
                policies[name]["eligible_frames"] += int(mask.sum())
                if baseline_first is not None:
                    delay = int(eligible_frames[0]) - baseline_first
                    policies[name]["first_frame_delay_sum"] += delay
                    policies[name]["first_frame_delay_max"] = max(
                        policies[name]["first_frame_delay_max"], delay
                    )
    return {
        "ordinal": ordinal,
        "variant": variant,
        "split": split,
        "split_index": split_index,
        "official_video_name": str(scalar_value(sample["metadata"]["video_name"])),
        "instance_count": instance_count,
        "center_diagnostics": center_diagnostics,
        "current_renderer": {
            "eligibility_source": "instances.visibility",
            "qualified_tracks": current_qualified_tracks,
            "qualified_frames": current_qualified_frames,
            "eligible_tracks": current_eligible_tracks,
            "eligible_frames": current_eligible_frames,
            "unresolved_qualified_frames": current_unresolved_frames,
            "current_only_frames": current_only_frames,
            "segmentation_only_frames": segmentation_only_frames,
            "marker_clipped_frames": current_marker_clipped_frames,
            "risky_first_assignment_count": len(
                current_risky_first_assignments
            ),
            "risky_first_assignments": current_risky_first_assignments,
        },
        "baseline": {
            "eligibility_source": "visible_segmentation_pixel_count",
            "eligible_tracks": baseline_eligible_tracks,
            "eligible_frames": baseline_eligible_frames,
            "marker_clipped_frames": baseline_marker_clipped_frames,
            "near_edge_frames": baseline_near_edge_frames,
            "tiny_frames": baseline_tiny_frames,
            "risky_first_assignment_count": len(risky_first_assignments),
            "risky_first_assignments": risky_first_assignments,
        },
        "policies": policies,
    }


def update_summary(summary: dict[str, Any], record: dict[str, Any]) -> None:
    summary["sample_count"] += 1
    current = record["current_renderer"]
    if current["eligible_tracks"] == 0:
        summary["current_renderer"]["zero_eligible_samples"] += 1
    if current["risky_first_assignment_count"]:
        summary["current_renderer"][
            "samples_with_risky_first_assignment"
        ] += 1
    for key in (
        "eligible_tracks",
        "qualified_tracks",
        "eligible_frames",
        "qualified_frames",
        "unresolved_qualified_frames",
        "current_only_frames",
        "segmentation_only_frames",
        "marker_clipped_frames",
        "risky_first_assignment_count",
    ):
        summary["current_renderer"][key] += int(current[key])
    for assignment in current["risky_first_assignments"]:
        summary["current_renderer"]["risk_reasons"].update(
            assignment["risks"]
        )
    baseline = record["baseline"]
    if baseline["eligible_tracks"] == 0:
        summary["baseline"]["zero_eligible_samples"] += 1
    if baseline["risky_first_assignment_count"]:
        summary["baseline"]["samples_with_risky_first_assignment"] += 1
    for key in (
        "eligible_tracks",
        "eligible_frames",
        "marker_clipped_frames",
        "near_edge_frames",
        "tiny_frames",
        "risky_first_assignment_count",
    ):
        summary["baseline"][key] += int(baseline[key])
    for assignment in baseline["risky_first_assignments"]:
        summary["baseline"]["risk_reasons"].update(assignment["risks"])
    for name, policy in record["policies"].items():
        target = summary["policies"][name]
        for key, value in policy.items():
            if key == "first_frame_delay_max":
                target[key] = max(target[key], int(value))
            else:
                target[key] += int(value)
        if policy["eligible_tracks"] == 0:
            target["zero_eligible_samples"] += 1


def empty_summary(variant: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "variant": variant,
        "sample_count": 0,
        "visibility_thresholds": list(VISIBILITY_THRESHOLDS),
        "edge_margins_source_pixels": list(EDGE_MARGINS_SOURCE_PIXELS),
        "current_renderer": {
            "eligibility_source": "instances.visibility",
            "visibility_threshold": VISIBILITY_THRESHOLD,
            "zero_eligible_samples": 0,
            "samples_with_risky_first_assignment": 0,
            "qualified_tracks": 0,
            "qualified_frames": 0,
            "eligible_tracks": 0,
            "eligible_frames": 0,
            "unresolved_qualified_frames": 0,
            "current_only_frames": 0,
            "segmentation_only_frames": 0,
            "marker_clipped_frames": 0,
            "risky_first_assignment_count": 0,
            "risk_reasons": Counter(),
        },
        "baseline": {
            "eligibility_source": "visible_segmentation_pixel_count",
            "visibility_threshold": VISIBILITY_THRESHOLD,
            "zero_eligible_samples": 0,
            "samples_with_risky_first_assignment": 0,
            "eligible_tracks": 0,
            "eligible_frames": 0,
            "marker_clipped_frames": 0,
            "near_edge_frames": 0,
            "tiny_frames": 0,
            "risky_first_assignment_count": 0,
            "risk_reasons": Counter(),
        },
        "policies": {
            policy_name(threshold, margin): {
                "eligible_tracks": 0,
                "eligible_frames": 0,
                "zero_eligible_samples": 0,
                "first_frame_delay_sum": 0,
                "first_frame_delay_max": 0,
            }
            for threshold in VISIBILITY_THRESHOLDS
            for margin in EDGE_MARGINS_SOURCE_PIXELS
        },
    }


def write_summary(
    summary: dict[str, Any], ledger_path: Path, output_summary: Path
) -> None:
    summary["baseline"]["risk_reasons"] = dict(
        summary["baseline"]["risk_reasons"]
    )
    summary["current_renderer"]["risk_reasons"] = dict(
        summary["current_renderer"]["risk_reasons"]
    )
    summary["ledger_sha256"] = sha256_file(ledger_path)
    summary["ledger_bytes"] = ledger_path.stat().st_size
    summary["summary_digest"] = hashlib.sha256(canonical_json(summary)).hexdigest()
    output_summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def scan_variant(args: argparse.Namespace) -> None:
    import tensorflow_datasets as tfds

    # This census intentionally covers all official sources, including sources
    # later excluded by the separate frozen RGB-quality policy.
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
                    print(
                        f"{args.variant}/{split}: {observed}/{split_expected}",
                        flush=True,
                    )
                if args.max_samples is not None and scanned >= args.max_samples:
                    break
            if args.max_samples is None and observed != split_expected:
                raise ValueError(
                    f"{args.variant}/{split} count mismatch: "
                    f"{observed} != {split_expected}"
                )
            if args.max_samples is not None and scanned >= args.max_samples:
                break
    write_summary(summary, args.output_jsonl, args.output_summary)


def summarize_ledger(args: argparse.Namespace) -> None:
    summary = empty_summary(args.variant)
    with args.input_jsonl.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSONL record at line {line_number}"
                ) from error
            if record.get("variant") != args.variant:
                raise ValueError(
                    f"line {line_number} variant differs from {args.variant}"
                )
            update_summary(summary, record)
    expected = sum(SPLIT_COUNTS[args.variant].values())
    if summary["sample_count"] != expected:
        raise ValueError(
            f"{args.variant} ledger count mismatch: "
            f"{summary['sample_count']} != {expected}"
        )
    write_summary(summary, args.input_jsonl, args.output_summary)


def merge_summaries(args: argparse.Namespace) -> None:
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    variants = [item["variant"] for item in summaries]
    if sorted(variants) != sorted(VARIANTS):
        raise ValueError(f"expected one summary for every MOVi variant, got {variants}")
    merged = empty_summary("all")
    merged["variant_summaries"] = []
    merged["baseline"]["risk_reasons"] = Counter()
    merged["current_renderer"]["risk_reasons"] = Counter()
    for item in summaries:
        merged["sample_count"] += item["sample_count"]
        merged["variant_summaries"].append(
            {
                "variant": item["variant"],
                "sample_count": item["sample_count"],
                "ledger_sha256": item["ledger_sha256"],
                "ledger_bytes": item["ledger_bytes"],
                "summary_digest": item["summary_digest"],
            }
        )
        for key in (
            "zero_eligible_samples",
            "samples_with_risky_first_assignment",
            "eligible_tracks",
            "eligible_frames",
            "marker_clipped_frames",
            "near_edge_frames",
            "tiny_frames",
            "risky_first_assignment_count",
        ):
            merged["baseline"][key] += int(item["baseline"][key])
        for key in (
            "zero_eligible_samples",
            "samples_with_risky_first_assignment",
            "qualified_tracks",
            "qualified_frames",
            "eligible_tracks",
            "eligible_frames",
            "unresolved_qualified_frames",
            "current_only_frames",
            "segmentation_only_frames",
            "marker_clipped_frames",
            "risky_first_assignment_count",
        ):
            merged["current_renderer"][key] += int(
                item["current_renderer"][key]
            )
        merged["baseline"]["risk_reasons"].update(
            item["baseline"]["risk_reasons"]
        )
        merged["current_renderer"]["risk_reasons"].update(
            item["current_renderer"]["risk_reasons"]
        )
        for name, policy in item["policies"].items():
            for key, value in policy.items():
                if key == "first_frame_delay_max":
                    merged["policies"][name][key] = max(
                        merged["policies"][name][key], int(value)
                    )
                else:
                    merged["policies"][name][key] += int(value)
    merged["baseline"]["risk_reasons"] = dict(
        merged["baseline"]["risk_reasons"]
    )
    merged["current_renderer"]["risk_reasons"] = dict(
        merged["current_renderer"]["risk_reasons"]
    )
    merged["variant_summaries"].sort(key=lambda item: item["variant"])
    merged["summary_digest"] = hashlib.sha256(canonical_json(merged)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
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
    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--variant", choices=VARIANTS, required=True)
    summarize.add_argument("--input-jsonl", type=Path, required=True)
    summarize.add_argument("--output-summary", type=Path, required=True)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--inputs", type=Path, nargs="+", required=True)
    merge.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "scan":
        scan_variant(args)
    elif args.command == "summarize":
        summarize_ledger(args)
    else:
        merge_summaries(args)


if __name__ == "__main__":
    main()
