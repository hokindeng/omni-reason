#!/usr/bin/env python3
"""Render every decoded formal Input frame for accountable privacy inspection."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import file_sha256, validate_sample
from src.pipeline import config


THUMBNAIL = (256, 192)
COLUMNS = 4
ROWS = 4
LABEL_HEIGHT = 34


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Formal Task 100 four-file sample root",
    )
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New versioned output directory; must not already exist",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    sample_dirs = sorted(
        path
        for path in args.input_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    expected_ids = [
        f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"
        for index in range(1, len(sample_dirs) + 1)
    ]
    if [path.name for path in sample_dirs] != expected_ids:
        raise ValueError("input samples are not the canonical contiguous roster")

    sheets = []
    page_records = []
    decoded_input_frame_count = 0
    source_families = Counter()
    source_datasets = Counter()

    def write_sheet(records: list[dict]) -> None:
        first_global_index = decoded_input_frame_count - len(records)
        page_index = len(sheets) + 1
        canvas = Image.new(
            "RGB",
            (
                THUMBNAIL[0] * COLUMNS,
                (THUMBNAIL[1] + LABEL_HEIGHT) * ROWS,
            ),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        for local_index, record in enumerate(records):
            row, column = divmod(local_index, COLUMNS)
            x = column * THUMBNAIL[0]
            y = row * (THUMBNAIL[1] + LABEL_HEIGHT)
            canvas.paste(record["image"].resize(THUMBNAIL), (x, y))
            draw.text(
                (x + 4, y + THUMBNAIL[1] + 3),
                (
                    f"{record['sample_id'].rsplit('_', 1)[1]}  "
                    f"frame {record['frame_index']:02d}"
                ),
                fill="black",
            )
        filename = f"contact-sheet-{page_index:03d}.jpg"
        path = args.output / filename
        canvas.save(path, quality=92, subsampling=0)
        sheets.append(
            {
                "file": filename,
                "first_global_frame_index": first_global_index,
                "last_global_frame_index": decoded_input_frame_count - 1,
                "frame_count": len(records),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )

    for sample_dir in sample_dirs:
        validate_sample(sample_dir, expected_commit=args.expected_commit)
        metadata = json.loads(
            (sample_dir / "metadata.json").read_text(encoding="utf-8")
        )
        source_families[metadata["optional"]["source_family"]] += 1
        source_datasets[metadata["source"]["dataset"]] += 1
        reader = imageio.get_reader(sample_dir / "input_video.mp4")
        try:
            for frame_index in range(metadata["media"]["input"]["num_frames"]):
                page_records.append(
                    {
                        "sample_id": sample_dir.name,
                        "frame_index": frame_index,
                        "image": Image.fromarray(reader.get_data(frame_index)).convert("RGB"),
                    }
                )
                decoded_input_frame_count += 1
                if len(page_records) == COLUMNS * ROWS:
                    write_sheet(page_records)
                    page_records = []
        finally:
            reader.close()
    if page_records:
        write_sheet(page_records)

    report = {
        "schema": "tv2v-task100-privacy-contact-sheet-audit/2",
        "task": config.TASK_ID,
        "expected_commit": args.expected_commit,
        "input_root": str(args.input_root),
        "sample_count": len(sample_dirs),
        "decoded_input_frame_count": decoded_input_frame_count,
        "source_family_counts": dict(sorted(source_families.items())),
        "source_dataset_counts": dict(sorted(source_datasets.items())),
        "coverage": "every decoded frame of every listed formal Input video",
        "sheets": sheets,
        "visual_decision": "pending accountable Agent inspection",
    }
    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
