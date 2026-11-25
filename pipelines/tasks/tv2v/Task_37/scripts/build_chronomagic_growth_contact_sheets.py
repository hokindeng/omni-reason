#!/usr/bin/env python3
"""Render every selected ChronoMagic window for human visible-growth review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


THUMBNAIL_SIZE = (256, 144)
LABEL_HEIGHT = 52
ROW_HEIGHT = THUMBNAIL_SIZE[1] + LABEL_HEIGHT


def _frame(raw_root: Path, video_id: str, ordinal: int) -> Image.Image:
    path = (
        raw_root
        / "chronomagic-cc-by-4-v1"
        / "frames"
        / video_id
        / f"frame_{ordinal:09d}.png"
    )
    with Image.open(path) as image:
        return image.convert("RGB").resize(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmentation", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows-per-page", type=int, default=12)
    args = parser.parse_args()

    payload = json.loads(args.augmentation.read_text())
    sources = payload["sources"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    pages = []
    for page_number, offset in enumerate(range(0, len(sources), args.rows_per_page), 1):
        page_sources = sources[offset : offset + args.rows_per_page]
        sheet = Image.new("RGB", (THUMBNAIL_SIZE[0] * 4, ROW_HEIGHT * len(page_sources)), "white")
        draw = ImageDraw.Draw(sheet)
        rows = []
        for row_number, source in enumerate(page_sources):
            start = int(source["input_frames"][0]["source_frame_index"])
            ordinals = (start, start + 23, start + 24, start + 47)
            for column, ordinal in enumerate(ordinals):
                sheet.paste(
                    _frame(args.raw_root, source["sequence_id"].split(":", 1)[1], ordinal),
                    (column * THUMBNAIL_SIZE[0], row_number * ROW_HEIGHT),
                )
            y = row_number * ROW_HEIGHT + THUMBNAIL_SIZE[1] + 3
            label = f"{offset + row_number:03d}  {source['source_id']}"
            draw.text((4, y), label, fill="black", font=font)
            draw.text((4, y + 22), "INPUT first / INPUT last / TARGET first / TARGET last", fill="black", font=font)
            rows.append({"audit_index": offset + row_number, "source_id": source["source_id"]})
        path = args.output_dir / f"chronomagic-growth-audit-{page_number:02d}.jpg"
        sheet.save(path, quality=92, optimize=True)
        pages.append({"path": path.name, "rows": rows})
    manifest = {
        "schema_version": "task37-chronomagic-growth-contact-sheets/1.0.0",
        "sample_count": len(sources),
        "page_count": len(pages),
        "pages": pages,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"sample_count": len(sources), "page_count": len(pages)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
