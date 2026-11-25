#!/usr/bin/env python3
"""Build all Task 117 input-only privacy-review clips and a blank reconciliation CSV."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import CAMERA, FPS, OUTPUT_SIZE, STRIDE, WINDOW_SIZE
from src.pipeline.rectify import fit_to_canvas, to_uint8_gray
from src.pipeline.sources import discover_sequences


def write_clip(sequence, frame_names: list[str], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(destination), OUTPUT_SIZE, fps=FPS, codec="libx264", pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart", "-crf", "20"],
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for name in frame_names:
            gray = fit_to_canvas(to_uint8_gray(sequence.read_frame(name)), OUTPUT_SIZE)
            rgb = np.repeat(gray[:, :, None], 3, axis=2)
            writer.send(np.ascontiguousarray(rgb).tobytes())
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    sequences = discover_sequences(args.dataset_root, camera=CAMERA)
    rows = []
    try:
        candidate_index = 0
        for sequence in sequences:
            for start in range(0, len(sequence.frame_names) - WINDOW_SIZE + 1, STRIDE):
                candidate_index += 1
                frame_names = sequence.frame_names[start : start + WINDOW_SIZE]
                candidate_id = f"candidate_{candidate_index:03d}"
                relative_video = Path("media") / f"{candidate_id}_{sequence.name}_{start:06d}.mp4"
                write_clip(sequence, frame_names, args.output_root / relative_video)
                rows.append({
                    "candidate_id": candidate_id,
                    "sequence": sequence.name,
                    "camera": CAMERA,
                    "start_index": start,
                    "first_frame": frame_names[0],
                    "last_frame": frame_names[-1],
                    "video": relative_video.as_posix(),
                    "reviewer": "",
                    "review_date": "",
                    "disposition": "",
                    "reason": "",
                })
                print(f"{candidate_id}: {sequence.name} {start} {frame_names[0]}..{frame_names[-1]}")
    finally:
        for sequence in sequences:
            sequence.close()
    if len(rows) != 120:
        raise ValueError(f"expected 120 candidates, got {len(rows)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with (args.output_root / "privacy_reconciliation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (args.output_root / "manifest.json").write_text(
        json.dumps({"candidate_count": len(rows), "fps": FPS, "frames_per_candidate": WINDOW_SIZE,
                    "resolution": list(OUTPUT_SIZE), "candidates": rows}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
