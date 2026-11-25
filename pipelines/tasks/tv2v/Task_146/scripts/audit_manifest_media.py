#!/usr/bin/env python3
"""Decode-audit every source in the frozen Task_146 manifest before Full."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit, video_metadata
from src.pipeline.pipeline import (
    Task146Pipeline,
    validate_decoded_interval_bounds,
    validate_frame_count_alignment,
)
from src.pipeline.render import transcode
from src.pipeline.source import (
    extract_video,
    load_annotations,
    load_video_ids,
    video_members,
)


def audit_one(
    index: int | None,
    video_id: str,
    record: dict,
    member: str,
    videos: Path,
    selection_role: str,
) -> dict:
    result = {
        "manifest_index": index,
        "video_id": video_id,
        "selection_role": selection_role,
        "status": "FAIL",
    }
    try:
        segments = Task146Pipeline._validate_intervals(record)
        with tempfile.TemporaryDirectory(prefix="task146-manifest-audit-") as temporary_name:
            temporary = Path(temporary_name)
            source = temporary / "source.mp4"
            transcoded = temporary / "input_video.mp4"
            extract_video(videos, member, source)
            transcode(source, transcoded)
            decoded_total = int(video_metadata(transcoded)["num_frames"])
        annotation_total = int(record["metadata"]["num_frames"])
        max_interval_end = max(int(item["frame_ids"][1]) for item in segments)
        result.update(
            {
                "annotation_declared_frames": annotation_total,
                "decoded_frames": decoded_total,
                "frame_count_delta": annotation_total - decoded_total,
                "max_interval_end": max_interval_end,
            }
        )
        validate_frame_count_alignment(annotation_total, decoded_total)
        validate_decoded_interval_bounds(segments, decoded_total)
        result["status"] = "PASS"
    except Exception as error:
        result["error_type"] = type(error).__name__
        result["error"] = str(error)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / ".cache" / "selected_1000_manifest.json",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / ".cache" / "action_annotations.zip",
    )
    parser.add_argument(
        "--videos", type=Path, default=ROOT / ".cache" / "train_videos.zip"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".cache" / "manifest_media_audit.json"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    required = (args.manifest, args.annotations, args.videos)
    if any(not path.exists() for path in required):
        if not args.download_raw:
            parser.error("Raw assets are missing; pass --download-raw")
        Task146Pipeline.download_raw(*required)

    commit = resolve_clean_commit(ROOT.parents[2])
    manifest_payload = json.loads(args.manifest.read_text())
    ids = load_video_ids(args.manifest)
    annotations = load_annotations(args.annotations)
    members = video_members(args.videos)
    declared_rejected = [
        str(item)
        for item in manifest_payload.get("decode_selection_audit", {}).get(
            "failed_video_ids", []
        )
    ]
    if len(declared_rejected) != len(set(declared_rejected)):
        parser.error("decode_selection_audit contains duplicate failed_video_ids")
    if set(declared_rejected) & set(ids):
        parser.error("selected and decode-rejected video IDs overlap")
    declared_rejected_set = set(declared_rejected)

    def numeric_id(video_id: str) -> int:
        prefix, value = video_id.split("_", 1)
        if prefix != "video" or not value.isdigit():
            raise ValueError(f"invalid video ID: {video_id}")
        return int(value)

    annotation_valid_ids = []
    for video_id in sorted(set(annotations) & set(members), key=numeric_id):
        try:
            Task146Pipeline._validate_intervals(annotations[video_id])
        except ValueError:
            continue
        annotation_valid_ids.append(video_id)
    expected_ids = [
        video_id
        for video_id in annotation_valid_ids
        if video_id not in declared_rejected_set
    ][:1000]
    selection_matches_expected = ids == expected_ids
    declared_rejected_are_candidates = declared_rejected_set <= set(annotation_valid_ids)
    selected_index = {video_id: index for index, video_id in enumerate(ids)}
    audit_ids = sorted(set(ids) | declared_rejected_set, key=numeric_id)

    def run(video_id: str) -> dict:
        index = selected_index.get(video_id)
        selection_role = "selected" if index is not None else "decode-rejected"
        if video_id not in annotations or video_id not in members:
            return {
                "manifest_index": index,
                "video_id": video_id,
                "selection_role": selection_role,
                "status": "FAIL",
                "error_type": "ValueError",
                "error": "missing source pair",
            }
        return audit_one(
            index,
            video_id,
            annotations[video_id],
            members[video_id],
            args.videos,
            selection_role,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_by_id = {executor.submit(run, video_id): video_id for video_id in audit_ids}
        record_by_id = {}
        for completed, future in enumerate(
            concurrent.futures.as_completed(future_by_id), start=1
        ):
            video_id = future_by_id[future]
            record_by_id[video_id] = future.result()
            if completed % 25 == 0 or completed == len(audit_ids):
                print(
                    json.dumps(
                        {"audited": completed, "total": len(audit_ids)}, sort_keys=True
                    ),
                    flush=True,
                )
    records = [record_by_id[video_id] for video_id in audit_ids]
    selected_failures = [
        record
        for record in records
        if record["selection_role"] == "selected" and record["status"] != "PASS"
    ]
    rejected_records = [
        record for record in records if record["selection_role"] == "decode-rejected"
    ]
    declared_rejections_confirmed = all(
        record["status"] == "FAIL" for record in rejected_records
    )
    passed = (
        selection_matches_expected
        and declared_rejected_are_candidates
        and declared_rejections_confirmed
        and not selected_failures
    )
    payload = {
        "schema_version": "task146-manifest-media-audit/1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generation_commit": commit,
        "selected_count": len(ids),
        "selected_passed_count": len(ids) - len(selected_failures),
        "selected_failed_count": len(selected_failures),
        "declared_decode_rejected_count": len(declared_rejected),
        "declared_rejections_confirmed": declared_rejections_confirmed,
        "declared_rejected_are_candidates": declared_rejected_are_candidates,
        "selection_matches_expected_numeric_prefix": selection_matches_expected,
        "status": "PASS" if passed else "FAIL",
        "selected_failures": selected_failures,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    summary_keys = (
        "status",
        "selected_count",
        "selected_passed_count",
        "selected_failed_count",
        "declared_decode_rejected_count",
        "declared_rejections_confirmed",
        "selection_matches_expected_numeric_prefix",
    )
    print(json.dumps({key: payload[key] for key in summary_keys}, sort_keys=True))
    if not passed:
        raise SystemExit("frozen manifest media audit failed")


if __name__ == "__main__":
    main()
