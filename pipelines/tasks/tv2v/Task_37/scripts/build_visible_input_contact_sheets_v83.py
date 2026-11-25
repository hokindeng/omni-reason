#!/usr/bin/env python3
"""Build paginated Input-last / Target-last sheets for Task 37 stage review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--endpoint-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-page", type=int, default=10)
    parser.add_argument(
        "--selection",
        choices=("no-visible", "visible-without-input-last", "lowest-visible"),
        default="no-visible",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    classification = json.loads(args.classification.read_text())
    endpoint_audit = json.loads(args.endpoint_audit.read_text())
    endpoint_root = args.endpoint_audit.parent
    endpoint_rows = {
        (row["index"], row["role"]): row for row in endpoint_audit["rows"]
    }
    if args.selection == "no-visible":
        candidates = [
            row
            for row in classification["samples"]
            if row["input_visibility"] == "NO_VISIBLE_PLANT_REQUIRES_STAGE_REVIEW"
        ]
    elif args.selection == "visible-without-input-last":
        candidates = [
            row
            for row in classification["samples"]
            if row["input_visibility"] == "VISIBLE_PLANT_CANDIDATE"
            and not row["endpoints"]["input_last"]["visible_plant_candidate"]
            and not (
                row["annotation_override"]
                and row["annotation_override"]["input_last_germinated_count"] > 0
            )
        ]
    else:
        candidates = sorted(
            (
                row
                for row in classification["samples"]
                if row["input_visibility"] == "VISIBLE_PLANT_CANDIDATE"
            ),
            key=lambda row: (
                row["endpoints"]["input_last"][
                    "qualifying_pixel_count_at_256x144"
                ],
                row["endpoints"]["input_first"][
                    "qualifying_pixel_count_at_256x144"
                ],
            ),
        )
    if args.limit is not None:
        candidates = candidates[: args.limit]
    font = ImageFont.load_default()
    card_width = 1024
    card_height = 190
    for page_index, start in enumerate(range(0, len(candidates), args.per_page), 1):
        page_rows = candidates[start : start + args.per_page]
        sheet = Image.new("RGB", (card_width, card_height * len(page_rows)), "#101820")
        draw = ImageDraw.Draw(sheet)
        for row_index, row in enumerate(page_rows):
            y = row_index * card_height
            input_path = endpoint_root / endpoint_rows[
                row["index"], "input_last"
            ]["thumbnail"]
            target_path = endpoint_root / endpoint_rows[
                row["index"], "target_last"
            ]["thumbnail"]
            with Image.open(input_path) as opened:
                input_image = opened.convert("RGB")
            with Image.open(target_path) as opened:
                target_image = opened.convert("RGB")
            sheet.paste(input_image, (0, y + 30))
            sheet.paste(target_image, (512, y + 30))
            title = (
                f"{row['index']:09d}  {row['release_id']}  {row['crop']}  "
                f"input pixels={row['endpoints']['input_last']['qualifying_pixel_count_at_256x144']}  "
                "INPUT-last | TARGET-last"
            )
            draw.text((8, y + 8), title, fill="#ffffff", font=font)
            draw.line((0, y + card_height - 1, card_width, y + card_height - 1), fill="#6ea8c7")
        destination = args.output / f"stage-review-{page_index:02d}.jpg"
        sheet.save(destination, quality=92)
        print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
