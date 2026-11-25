#!/usr/bin/env python3
"""Inspect compact hand-state features for Task 328 visual calibration fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    for sample in selection["samples"]:
        path = (
            args.source_root
            / sample["source_chunk"]
            / "lerobot/data/chunk-000/file-000.parquet"
        )
        rows = pq.read_table(
            path, columns=["observation.state", "action.absolute"]
        ).to_pylist()
        start = sample["episode_source_start_frame"] + sample["window_start_frame"]
        frames = {
            0, 10, 20, 30, 40, 44, 45, 50, 54, 55, 60, 70, 79,
            *(span["stop"] - 1 for span in sample["answer_spans"][:-1]),
            *(span["stop"] for span in sample["answer_spans"][:-1]),
        }
        print(f"S {sample['candidate_ordinal']} {sample['objects']}")
        for frame in sorted(frames):
            row = rows[start + frame]
            state = row["observation.state"]
            action = row["action.absolute"]
            values = [
                round(mean(state[26:48]), 4),
                round(mean(state[48:70]), 4),
                round(mean(action[7:29]), 4),
                round(mean(action[36:58]), 4),
            ]
            print(frame, values)


if __name__ == "__main__":
    main()
