#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    DAVIS,
    DEFAULT_DAVIS_ARCHIVE,
    DEFAULT_RGB_STACKING_ARCHIVE,
    RGB_STACKING,
    canonical_sample_id,
)
from src.pipeline.tapvid import (  # noqa: E402
    TrackCandidate,
    iter_archive_examples,
    iter_candidates,
    visible_pixel_centers,
)


def _visible_interval_count(occluded: np.ndarray) -> int:
    visible = ~occluded
    if not np.any(visible):
        return 0
    starts = visible & np.concatenate(([True], ~visible[:-1]))
    return int(np.sum(starts))


def _candidate_record(candidate: TrackCandidate) -> dict[str, Any]:
    centers = visible_pixel_centers(candidate)
    visible = [center for center in centers if center is not None]
    query = np.asarray(visible[0], dtype=np.float64)
    displacement = max(
        float(np.linalg.norm(np.asarray(center, dtype=np.float64) - query))
        for center in visible
    )
    height, width = candidate.frames.shape[1:3]
    border_distance = min(
        min(center[0], width - 1 - center[0], center[1], height - 1 - center[1])
        for center in visible
    )
    return {
        "ordinal": candidate.ordinal,
        "sample_id": canonical_sample_id(candidate.ordinal),
        "dataset": candidate.example.spec.key,
        "source_video_id": candidate.example.source_video_id,
        "source_video_order": candidate.example.video_order,
        "source_track_index": candidate.track_index,
        "source_query_frame": candidate.source_query_frame,
        "source_num_frames": int(candidate.example.frames.shape[0]),
        "output_num_frames": int(candidate.frames.shape[0]),
        "width": int(width),
        "height": int(height),
        "visible_frames": len(visible),
        "occluded_frames": int(np.sum(candidate.occluded)),
        "visible_intervals": _visible_interval_count(candidate.occluded),
        "max_displacement_px": round(displacement, 6),
        "minimum_border_distance_px": int(border_distance),
    }


def _create_only(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
        return "written"
    except FileExistsError:
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite existing census: {path}")
        return "verified-existing"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-archive", type=Path, default=DEFAULT_DAVIS_ARCHIVE)
    parser.add_argument(
        "--rgb-stacking-archive",
        type=Path,
        default=DEFAULT_RGB_STACKING_ARCHIVE,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    examples = itertools.chain(
        iter_archive_examples(args.davis_archive, DAVIS, verify_identity=True),
        iter_archive_examples(
            args.rgb_stacking_archive,
            RGB_STACKING,
            verify_identity=True,
        ),
    )
    records = [_candidate_record(candidate) for candidate in iter_candidates(examples)]
    if not records:
        raise ValueError("source census found no eligible Task 322 candidates")
    counts = Counter(record["dataset"] for record in records)
    value = {
        "schema": "task322-source-census/1",
        "task_id": "Task_322",
        "task_name": "reference_conditioned_physical_point_tracking",
        "candidate_order": [
            "dataset:davis,rgb_stacking",
            "video:unicode_name_or_publisher_index",
            "track:publisher_index",
        ],
        "archives": [
            {
                "dataset": spec.key,
                "uri": spec.archive_uri,
                "bytes": spec.archive_bytes,
                "sha256": spec.archive_sha256,
                "version_id": spec.archive_version_id,
            }
            for spec in (DAVIS, RGB_STACKING)
        ],
        "candidate_count": len(records),
        "candidate_count_by_dataset": dict(sorted(counts.items())),
        "first_ordinal": records[0]["ordinal"],
        "last_ordinal": records[-1]["ordinal"],
        "candidates": records,
    }
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    value["census_sha256"] = hashlib.sha256(canonical).hexdigest()
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    status = _create_only(args.output, payload)
    print(
        json.dumps(
            {
                "status": status,
                "output": str(args.output),
                "candidate_count": len(records),
                "census_sha256": value["census_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
