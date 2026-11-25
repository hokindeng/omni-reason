#!/usr/bin/env python3
"""Build a privacy-safe, sensor-grounded overflow census for selection."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import CONTAINER_DIMENSIONS_MM, TASK_ID, TASK_NAME
from src.pipeline.pipeline import STATUS_ORDER, select_reference_candidate
from src.pipeline.signals import estimate_overflow
from src.pipeline.sources import discover_candidates, read_timeseries, read_vector


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Task 439 candidate census without decoding video")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()

    archive, candidates = discover_candidates(args.raw_dir)
    rows: list[dict[str, object]] = []
    with ZipFile(archive) as zf:
        for candidate in candidates:
            ps_start, psframe = read_timeseries(zf, candidate.psframe_member, 2)
            force_start, force = read_timeseries(zf, candidate.force_member, 7)
            pose_start, pose = read_timeseries(zf, candidate.pose_member, 15)
            if len({ps_start, force_start, pose_start}) != 1:
                raise ValueError(
                    f"sensor/video start timestamps differ: candidate {candidate.ordinal + 1}"
                )
            indices = psframe[:, 1].astype(np.int64)
            if not np.array_equal(indices, np.arange(len(indices), dtype=np.int64)):
                raise ValueError(
                    f"video indices are not continuous: candidate {candidate.ordinal + 1}"
                )
            state = estimate_overflow(
                psframe[:, 0],
                force,
                pose,
                read_vector(zf, candidate.empty_member),
                read_vector(zf, candidate.initial_member),
                read_vector(zf, candidate.final_member),
                CONTAINER_DIMENSIONS_MM[candidate.container_id],
            )
            maximum_status = max(state.status, key=lambda value: STATUS_ORDER[value])
            rows.append({
                "candidate_index": candidate.ordinal + 1,
                "sample_id": f"{TASK_ID}_{TASK_NAME}_{candidate.ordinal:09d}",
                "public_source_id": candidate.public_source_id,
                "cup_id": candidate.cup_id,
                "receiver_id": candidate.container_id,
                "trial_number": candidate.trial_number,
                "frame_count": len(psframe),
                "duration_seconds": round(float((psframe[-1, 0] - psframe[0, 0]) / 1000.0), 3),
                "maximum_overflow_status": maximum_status,
                "maximum_receiver_fill_fraction": round(
                    float(state.received_fraction.max()), 6
                ),
            })

    summaries = {
        candidate.ordinal: {
            "maximum_receiver_fill_fraction": rows[candidate.ordinal][
                "maximum_receiver_fill_fraction"
            ]
        }
        for candidate in candidates
    }
    for candidate, row in zip(candidates, rows):
        reference = select_reference_candidate(candidate, candidates, summaries)
        reference_row = rows[reference.ordinal]
        row.update({
            "reference_candidate_index": reference.ordinal + 1,
            "reference_public_source_id": reference.public_source_id,
            "reference_receiver_id": reference.container_id,
            "reference_maximum_overflow_status": reference_row[
                "maximum_overflow_status"
            ],
            "reference_maximum_receiver_fill_fraction": reference_row[
                "maximum_receiver_fill_fraction"
            ],
        })

    result = {
        "schema": "task439-candidate-census/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "candidate_count": len(rows),
        "cup_counts": dict(sorted(Counter(row["cup_id"] for row in rows).items())),
        "receiver_counts": dict(sorted(Counter(row["receiver_id"] for row in rows).items())),
        "overflow_status_counts": dict(
            sorted(Counter(row["maximum_overflow_status"] for row in rows).items())
        ),
        "candidates": rows,
    }
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
