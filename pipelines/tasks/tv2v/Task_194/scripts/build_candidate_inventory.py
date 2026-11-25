#!/usr/bin/env python3
"""Build the deterministic Task 194 candidate and use-all-data census."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.corruption import build_corruption_plan  # noqa: E402
from src.pipeline.render import output_geometry  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    CANDIDATE_INVENTORY_SCHEMA,
    canonical_json_bytes,
    inventory_digest,
    parse_annotation_bytes,
    parse_s3_uri,
    s3_client,
)


RAW_PREFIX = "raw/taxonomy/Task_194_tracking_error_correction_data-pipeline/"
EXPECTED_SEQUENCES = 7533


def box_intersects_frame(box: Any, width: int, height: int) -> bool:
    return (
        box.x + box.width > 0
        and box.y + box.height > 0
        and box.x < width
        and box.y < height
    )


def candidate_strata_metrics(
    boxes: list[Any], frame_width: int, frame_height: int
) -> dict[str, Any]:
    frame_area = frame_width * frame_height
    area_ratios = [box.width * box.height / frame_area for box in boxes]
    step_motion = [
        math.hypot(
            current.center_x - previous.center_x, current.center_y - previous.center_y
        )
        / previous.diagonal
        for previous, current in zip(boxes, boxes[1:])
    ]
    return {
        "min_area_ratio": min(area_ratios),
        "mean_area_ratio": statistics.fmean(area_ratios),
        "max_area_ratio": max(area_ratios),
        "mean_step_motion_diagonal_ratio": statistics.fmean(step_motion),
        "max_step_motion_diagonal_ratio": max(step_motion),
        "edge_clipped_frame_count": sum(
            box.x < 0
            or box.y < 0
            or box.x + box.width > frame_width
            or box.y + box.height > frame_height
            for box in boxes
        ),
        "visible_gt_frame_count": sum(
            box_intersects_frame(box, frame_width, frame_height) for box in boxes
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--raw-prefix", default=RAW_PREFIX)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-incomplete-raw", action="store_true")
    parser.add_argument("--workers", type=int, default=32)
    return parser.parse_args()


def read_json(client: Any, bucket: str, key: str) -> dict[str, Any]:
    return json.loads(client.get_object(Bucket=bucket, Key=key)["Body"].read())


def list_descriptors(client: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    objects: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = str(item["Key"])
            if "/sequences/" in key and key.endswith("/source.json"):
                objects.append(
                    {
                        "key": key,
                        "bytes": int(item["Size"]),
                        "etag": str(item["ETag"]).strip('"'),
                    }
                )
    objects.sort(key=lambda item: item["key"])
    return objects


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.workers > 64:
        raise SystemExit("--workers must be in [1,64]")
    config = DEFAULT_CONFIG
    config.validate()
    client = s3_client(args.profile, args.region)
    descriptor_objects = list_descriptors(client, args.bucket, args.raw_prefix)
    if not args.allow_incomplete_raw and len(descriptor_objects) != EXPECTED_SEQUENCES:
        raise SystemExit(
            f"formal inventory requires {EXPECTED_SEQUENCES} descriptors, observed "
            f"{len(descriptor_objects)}"
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        descriptors = list(
            executor.map(
                lambda item: read_json(client, args.bucket, item["key"]),
                descriptor_objects,
            )
        )
    identities = [(item["chunk"], item["sequence_id"]) for item in descriptors]
    if len(identities) != len(set(identities)):
        raise SystemExit("duplicate (chunk, sequence_id) descriptor identity")
    sequence_ids = [item["sequence_id"] for item in descriptors]
    if len(sequence_ids) != len(set(sequence_ids)):
        raise SystemExit("sequence_id is not globally unique across scoped chunks")
    annotation_locations = [
        parse_s3_uri(item["artifacts"]["annotation"]["uri"]) for item in descriptors
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        annotation_payloads = list(
            executor.map(
                lambda location: client.get_object(Bucket=location[0], Key=location[1])[
                    "Body"
                ].read(),
                annotation_locations,
            )
        )
    annotation_bytes_by_identity = {
        identity: payload
        for identity, payload in zip(identities, annotation_payloads, strict=True)
    }
    descriptor_bytes_by_identity = {
        identity: int(item["bytes"])
        for identity, item in zip(identities, descriptor_objects, strict=True)
    }

    raw_candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    chunk_counts: collections.Counter[str] = collections.Counter()
    raw_status_counts: collections.Counter[str] = collections.Counter()
    sequence_window_counts: collections.Counter[int] = collections.Counter()
    exclusion_counts: collections.Counter[str] = collections.Counter()
    episode_type_counts: collections.Counter[str] = collections.Counter()
    episode_count_counts: collections.Counter[int] = collections.Counter()
    scale_branch_counts: collections.Counter[str] = collections.Counter()
    lag_submode_counts: collections.Counter[str] = collections.Counter()
    ratio_counts: collections.Counter[str] = collections.Counter()
    recovery_gap_counts: collections.Counter[int] = collections.Counter()
    total_frames = 0
    incomplete_tail_frames = 0
    cap_unused_frames = 0
    cap_unused_spans = 0
    exclusion_unused_frames = 0
    exclusion_unused_spans = 0
    frames_archive_bytes = 0
    total_annotation_bytes = 0
    descriptor_bytes = 0
    by_chunk: dict[str, dict[str, Any]] = {
        chunk: {
            "observed_sequence_count": 0,
            "raw_status_counts": collections.Counter(),
            "total_source_frames": 0,
            "total_box_count": 0,
            "frames_archive_bytes": 0,
            "annotation_bytes": 0,
            "descriptor_bytes": 0,
            "nonpositive_box_count": 0,
            "negative_origin_box_count": 0,
            "planned_window_counts": collections.Counter(),
            "admitted_window_counts": collections.Counter(),
            "admitted_window_count": 0,
            "excluded_window_or_sequence_count": 0,
            "exclusion_reason_counts": collections.Counter(),
            "admitted_source_window_frames": 0,
            "unused_incomplete_tail_frames": 0,
            "complete_spans_unused_due_to_two_window_cap": 0,
            "frames_unused_due_to_two_window_cap": 0,
            "complete_spans_unused_due_to_exclusion": 0,
            "frames_unused_due_to_exclusion": 0,
            "episode_count_counts": collections.Counter(),
            "episode_type_counts": collections.Counter(),
            "scale_branch_counts": collections.Counter(),
            "lag_submode_counts": collections.Counter(),
            "corrupted_ratio_counts": collections.Counter(),
            "recovery_gap_counts": collections.Counter(),
        }
        for chunk in ("TRAIN_0", "TRAIN_1", "TRAIN_2")
    }

    descriptor_by_identity = {
        (item["chunk"], item["sequence_id"]): item for item in descriptors
    }
    for chunk, sequence_id in sorted(
        descriptor_by_identity, key=lambda value: value[1]
    ):
        descriptor = descriptor_by_identity[(chunk, sequence_id)]
        chunk_counts[chunk] += 1
        chunk_summary = by_chunk[chunk]
        chunk_summary["observed_sequence_count"] += 1
        audit = descriptor["audit"]
        raw_status = str(audit["status"])
        raw_status_counts[raw_status] += 1
        chunk_summary["raw_status_counts"][raw_status] += 1
        frame_count = int(audit["frame_count"])
        box_count = int(audit["box_count"])
        total_frames += frame_count
        sequence_frames_bytes = int(descriptor["artifacts"]["frames_zip"]["bytes"])
        sequence_annotation_bytes = int(descriptor["artifacts"]["annotation"]["bytes"])
        sequence_descriptor_bytes = descriptor_bytes_by_identity[(chunk, sequence_id)]
        frames_archive_bytes += sequence_frames_bytes
        total_annotation_bytes += sequence_annotation_bytes
        descriptor_bytes += sequence_descriptor_bytes
        chunk_summary["total_source_frames"] += frame_count
        chunk_summary["total_box_count"] += box_count
        chunk_summary["frames_archive_bytes"] += sequence_frames_bytes
        chunk_summary["annotation_bytes"] += sequence_annotation_bytes
        chunk_summary["descriptor_bytes"] += sequence_descriptor_bytes
        chunk_summary["nonpositive_box_count"] += int(audit["nonpositive_box_count"])
        chunk_summary["negative_origin_box_count"] += int(
            audit["negative_origin_box_count"]
        )
        incomplete_tail_frames += int(audit["unused_incomplete_tail_frames"])
        chunk_summary["unused_incomplete_tail_frames"] += int(
            audit["unused_incomplete_tail_frames"]
        )
        complete_span_count = frame_count // config.source_frames_per_window
        planned_windows = min(config.max_windows_per_sequence, complete_span_count)
        chunk_summary["planned_window_counts"][planned_windows] += 1
        if raw_status != "pass":
            exclusion_unused_spans += complete_span_count
            exclusion_unused_frames += (
                complete_span_count * config.source_frames_per_window
            )
            chunk_summary["complete_spans_unused_due_to_exclusion"] += (
                complete_span_count
            )
            chunk_summary["frames_unused_due_to_exclusion"] += (
                complete_span_count * config.source_frames_per_window
            )
            sequence_window_counts[0] += 1
            reason = f"raw_{raw_status}"
            exclusion_counts[reason] += 1
            chunk_summary["admitted_window_counts"][0] += 1
            chunk_summary["excluded_window_or_sequence_count"] += 1
            chunk_summary["exclusion_reason_counts"][reason] += 1
            exclusions.append(
                {
                    "chunk": chunk,
                    "sequence_id": sequence_id,
                    "window_start": None,
                    "reason": reason,
                }
            )
            continue
        annotation_payload = annotation_bytes_by_identity[(chunk, sequence_id)]
        boxes = parse_annotation_bytes(annotation_payload)
        dimensions = {tuple(value) for value in audit["sampled_dimensions"]}
        if len(dimensions) != 1:
            exclusion_unused_spans += complete_span_count
            exclusion_unused_frames += (
                complete_span_count * config.source_frames_per_window
            )
            chunk_summary["complete_spans_unused_due_to_exclusion"] += (
                complete_span_count
            )
            chunk_summary["frames_unused_due_to_exclusion"] += (
                complete_span_count * config.source_frames_per_window
            )
            sequence_window_counts[0] += 1
            reason = "inconsistent_sampled_frame_dimensions"
            exclusion_counts[reason] += complete_span_count
            chunk_summary["admitted_window_counts"][0] += 1
            chunk_summary["excluded_window_or_sequence_count"] += complete_span_count
            chunk_summary["exclusion_reason_counts"][reason] += complete_span_count
            for window_number in range(complete_span_count):
                exclusions.append(
                    {
                        "chunk": chunk,
                        "sequence_id": sequence_id,
                        "window_start": window_number * config.source_frames_per_window,
                        "reason": reason,
                    }
                )
            continue
        source_width, source_height = next(iter(dimensions))
        output_width, output_height = output_geometry(source_width, source_height)
        admitted_for_sequence = 0
        for window_number in range(complete_span_count):
            if admitted_for_sequence == config.max_windows_per_sequence:
                sequence_cap_unused_spans = complete_span_count - window_number
                sequence_cap_unused_frames = (
                    sequence_cap_unused_spans * config.source_frames_per_window
                )
                cap_unused_spans += sequence_cap_unused_spans
                cap_unused_frames += sequence_cap_unused_frames
                chunk_summary["complete_spans_unused_due_to_two_window_cap"] += (
                    sequence_cap_unused_spans
                )
                chunk_summary["frames_unused_due_to_two_window_cap"] += (
                    sequence_cap_unused_frames
                )
                break
            window_start = window_number * config.source_frames_per_window
            source_indices = [
                window_start + config.source_frame_step * index
                for index in range(config.output_frames)
            ]
            if max(source_indices) >= len(boxes):
                exclusion_unused_spans += 1
                exclusion_unused_frames += config.source_frames_per_window
                chunk_summary["complete_spans_unused_due_to_exclusion"] += 1
                chunk_summary["frames_unused_due_to_exclusion"] += (
                    config.source_frames_per_window
                )
                reason = "window_exceeds_annotation_count"
                exclusion_counts[reason] += 1
                chunk_summary["excluded_window_or_sequence_count"] += 1
                chunk_summary["exclusion_reason_counts"][reason] += 1
                exclusions.append(
                    {
                        "chunk": chunk,
                        "sequence_id": sequence_id,
                        "window_start": window_start,
                        "reason": reason,
                    }
                )
                continue
            gt_boxes = [boxes[index] for index in source_indices]
            try:
                for box in gt_boxes:
                    box.validate()
                plan = build_corruption_plan(
                    sequence_id,
                    window_start,
                    gt_boxes,
                    source_width,
                    source_height,
                )
            except ValueError as exc:
                exclusion_unused_spans += 1
                exclusion_unused_frames += config.source_frames_per_window
                chunk_summary["complete_spans_unused_due_to_exclusion"] += 1
                chunk_summary["frames_unused_due_to_exclusion"] += (
                    config.source_frames_per_window
                )
                reason = str(exc)
                if not reason or " " in reason:
                    reason = f"invalid_gt_or_corruption:{type(exc).__name__}"
                exclusion_counts[reason] += 1
                chunk_summary["excluded_window_or_sequence_count"] += 1
                chunk_summary["exclusion_reason_counts"][reason] += 1
                exclusions.append(
                    {
                        "chunk": chunk,
                        "sequence_id": sequence_id,
                        "window_start": window_start,
                        "reason": reason,
                    }
                )
                continue
            admitted_for_sequence += 1
            episode_count_counts[len(plan.episodes)] += 1
            chunk_summary["episode_count_counts"][len(plan.episodes)] += 1
            ratio_key = f"{plan.corrupted_frame_ratio:.6f}"
            ratio_counts[ratio_key] += 1
            chunk_summary["corrupted_ratio_counts"][ratio_key] += 1
            if len(plan.episodes) == 2:
                recovery_gap = (
                    plan.episodes[1].frame_start - plan.episodes[0].frame_end
                )
                recovery_gap_counts[recovery_gap] += 1
                chunk_summary["recovery_gap_counts"][recovery_gap] += 1
            for episode in plan.episodes:
                episode_type_counts[episode.type] += 1
                chunk_summary["episode_type_counts"][episode.type] += 1
                if episode.type == "scale_distortion":
                    scale_branch_counts[str(episode.params["branch"])] += 1
                    chunk_summary["scale_branch_counts"][
                        str(episode.params["branch"])
                    ] += 1
                if episode.type == "lag_or_freeze":
                    lag_submode_counts[str(episode.params["submode"])] += 1
                    chunk_summary["lag_submode_counts"][
                        str(episode.params["submode"])
                    ] += 1
            raw_candidates.append(
                {
                    "sequence_id": sequence_id,
                    "chunk": chunk,
                    "source_uri": descriptor["source_uri"],
                    "frames_zip_uri": descriptor["artifacts"]["frames_zip"]["uri"],
                    "annotation_uri": descriptor["artifacts"]["annotation"]["uri"],
                    "window_start": window_start,
                    "num_source_frames": config.source_frames_per_window,
                    "source_frame_indices": source_indices,
                    "source_width": source_width,
                    "source_height": source_height,
                    "output_width": output_width,
                    "output_height": output_height,
                    "corruption": plan.to_metadata(),
                    "strata_metrics": candidate_strata_metrics(
                        gt_boxes, source_width, source_height
                    ),
                }
            )
        sequence_window_counts[admitted_for_sequence] += 1
        chunk_summary["admitted_window_counts"][admitted_for_sequence] += 1
        chunk_summary["admitted_window_count"] += admitted_for_sequence
        chunk_summary["admitted_source_window_frames"] += (
            admitted_for_sequence * config.source_frames_per_window
        )

    raw_candidates.sort(key=lambda item: (item["sequence_id"], item["window_start"]))
    candidates: list[dict[str, Any]] = []
    for index, item in enumerate(raw_candidates):
        candidates.append(
            {
                "index": index,
                "sample_id": f"{config.task_id}_{config.task_name}_{index:09d}",
                **item,
            }
        )
    descriptor_identity = [
        {
            "key": item["key"],
            "bytes": item["bytes"],
            "etag": item["etag"],
        }
        for item in descriptor_objects
    ]
    source_inventory_digest = hashlib.sha256(
        canonical_json_bytes(descriptor_identity)
    ).hexdigest()
    serializable_by_chunk: dict[str, dict[str, Any]] = {}
    for chunk, chunk_summary in by_chunk.items():
        serializable_by_chunk[chunk] = {
            key: (
                {str(k): v for k, v in sorted(value.items())}
                if isinstance(value, collections.Counter)
                else value
            )
            for key, value in chunk_summary.items()
        }
    value: dict[str, Any] = {
        "schema_version": CANDIDATE_INVENTORY_SCHEMA,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.source_dataset,
            "split": config.source_split,
            "raw_prefix": f"s3://{args.bucket}/{args.raw_prefix}",
            "upstream_repository": "SilvioGiancola/TrackingNet",
            "upstream_revision": "73fab8edc3a84ef7c35b3c4e68dca58e50627935",
            "descriptor_inventory_digest": source_inventory_digest,
        },
        "config": config.manifest_dict(),
        "summary": {
            "expected_sequence_count": EXPECTED_SEQUENCES,
            "observed_sequence_count": len(descriptors),
            "complete_raw": len(descriptors) == EXPECTED_SEQUENCES,
            "chunk_sequence_counts": dict(sorted(chunk_counts.items())),
            "by_chunk": serializable_by_chunk,
            "raw_status_counts": dict(sorted(raw_status_counts.items())),
            "sequence_admitted_window_counts": {
                str(key): value for key, value in sorted(sequence_window_counts.items())
            },
            "admitted_window_count": len(candidates),
            "excluded_window_or_sequence_count": len(exclusions),
            "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
            "total_source_frames": total_frames,
            "raw_sequence_artifact_object_count": len(descriptors) * 3,
            "raw_sequence_artifact_bytes": frames_archive_bytes
            + total_annotation_bytes
            + descriptor_bytes,
            "frames_archive_bytes": frames_archive_bytes,
            "annotation_bytes": total_annotation_bytes,
            "descriptor_bytes": descriptor_bytes,
            "admitted_source_window_frames": len(candidates)
            * config.source_frames_per_window,
            "unused_incomplete_tail_frames": incomplete_tail_frames,
            "complete_spans_unused_due_to_two_window_cap": cap_unused_spans,
            "frames_unused_due_to_two_window_cap": cap_unused_frames,
            "complete_spans_unused_due_to_exclusion": exclusion_unused_spans,
            "frames_unused_due_to_exclusion": exclusion_unused_frames,
            "episode_count_counts": {
                str(key): value for key, value in sorted(episode_count_counts.items())
            },
            "episode_type_counts": dict(sorted(episode_type_counts.items())),
            "scale_branch_counts": dict(sorted(scale_branch_counts.items())),
            "lag_submode_counts": dict(sorted(lag_submode_counts.items())),
            "corrupted_ratio_counts": dict(sorted(ratio_counts.items())),
            "recovery_gap_counts": {
                str(key): value for key, value in sorted(recovery_gap_counts.items())
            },
        },
        "exclusions": exclusions,
        "candidates": candidates,
    }
    value["inventory_digest"] = inventory_digest(value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = args.output.with_suffix(args.output.suffix + ".tmp")
    temp_path.write_bytes(canonical_json_bytes(value))
    temp_path.replace(args.output)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output),
                "inventory_digest": value["inventory_digest"],
                **value["summary"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
