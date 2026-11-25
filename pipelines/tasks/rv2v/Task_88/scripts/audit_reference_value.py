#!/usr/bin/env python3
"""Gate A diagnostic for Target-frame-0 Reference value; writes no media."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np


FRAME_COUNT = 60
WIDTH = 64
HEIGHT = 64


def decode(path: Path) -> np.ndarray:
    command = [
        "ffmpeg", "-v", "error", "-i", str(path), "-an",
        "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "pipe:1",
    ]
    payload = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    expected = FRAME_COUNT * WIDTH * HEIGHT * 3
    if len(payload) != expected:
        raise ValueError(f"decoded byte count differs for {path}: {len(payload)} != {expected}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(FRAME_COUNT, HEIGHT, WIDTH, 3)


def mae(reference: np.ndarray, frames: np.ndarray) -> float:
    return float(np.mean(np.abs(frames.astype(np.float32) - reference.astype(np.float32))))


def psnr_from_mae_as_mse(reference: np.ndarray, frames: np.ndarray) -> float:
    delta = frames.astype(np.float32) - reference.astype(np.float32)
    mse = float(np.mean(delta * delta))
    return float("inf") if mse == 0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    sample_ids = selection["sample_ids"]
    if len(sample_ids) != 8 or len(set(sample_ids)) != 8:
        raise ValueError("Gate A diagnostic requires exactly eight unique samples")

    decoded: dict[str, np.ndarray] = {}
    alignment_checks = []
    for sample_id in sample_ids:
        sample_root = args.source_root / sample_id
        frames = decode(sample_root / "target_video.mp4")
        metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
        pairs = metadata["optional"]["alignment"]["frame_pairs"]
        passed = (
            metadata["sample_id"] == sample_id
            and len(pairs) == FRAME_COUNT
            and all(pair["frame_index"] == index for index, pair in enumerate(pairs))
            and all(
                pairs[index]["timestamp_utc"] != pairs[index - 1]["timestamp_utc"]
                for index in range(1, FRAME_COUNT)
            )
        )
        if not passed:
            raise ValueError(f"alignment precondition failed: {sample_id}")
        decoded[sample_id] = frames
        alignment_checks.append({"sample_id": sample_id, "status": "PASS"})

    records = []
    matched_wins = 0
    matched_top_two = 0
    for target_id in sample_ids:
        future = decoded[target_id][1:]
        comparisons = []
        for reference_id in sample_ids:
            reference = decoded[reference_id][0]
            comparisons.append(
                {
                    "reference_sample_id": reference_id,
                    "mae": mae(reference, future),
                    "psnr_db": psnr_from_mae_as_mse(reference, future),
                }
            )
        comparisons.sort(key=lambda item: (item["mae"], item["reference_sample_id"]))
        rank = next(
            index + 1
            for index, item in enumerate(comparisons)
            if item["reference_sample_id"] == target_id
        )
        paired = next(item for item in comparisons if item["reference_sample_id"] == target_id)
        best_wrong = next(item for item in comparisons if item["reference_sample_id"] != target_id)
        matched_wins += rank == 1
        matched_top_two += rank <= 2
        frames = decoded[target_id]
        horizons = {}
        for name, start, end in (("early", 1, 11), ("middle", 11, 31), ("late", 31, 60)):
            horizons[name] = {
                "frame_start": start,
                "frame_end_exclusive": end,
                "paired_reference_mae": mae(frames[0], frames[start:end]),
                "paired_reference_psnr_db": psnr_from_mae_as_mse(
                    frames[0], frames[start:end]
                ),
            }
        records.append(
            {
                "sample_id": target_id,
                "correct_reference_rank_of_8": rank,
                "paired_reference_mae": paired["mae"],
                "paired_reference_psnr_db": paired["psnr_db"],
                "best_wrong_reference_mae": best_wrong["mae"],
                "paired_mae_advantage_over_best_wrong": best_wrong["mae"] - paired["mae"],
                "horizons": horizons,
                "comparisons": comparisons,
            }
        )

    advantages = [record["paired_mae_advantage_over_best_wrong"] for record in records]
    report = {
        "schema_version": "task88-rv2v-gate-a-reference-value-audit/1",
        "status": "PASS" if matched_top_two >= 6 and sum(advantages) > 0 else "FAIL",
        "method": {
            "decoded_size": [WIDTH, HEIGHT],
            "target_scored_frames": [1, 60],
            "metric": "RGB mean absolute error and PSNR; correct first frame versus seven mismatched first frames",
            "interpretation": "diagnostic reference-value evidence, not a trained-model result",
        },
        "sample_count": len(sample_ids),
        "alignment_checks": alignment_checks,
        "summary": {
            "correct_reference_rank_1_count": matched_wins,
            "correct_reference_top_2_count": matched_top_two,
            "mean_paired_mae_advantage_over_best_wrong": float(np.mean(advantages)),
            "positive_advantage_count": sum(value > 0 for value in advantages),
        },
        "samples": records,
    }
    report["report_digest"] = canonical_digest(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "summary", "report_digest")}, indent=2))


if __name__ == "__main__":
    main()
