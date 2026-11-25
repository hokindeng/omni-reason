#!/usr/bin/env python3
"""Render contact-sheet evidence for a frozen Gate A audit selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    LEFT_RGB,
    MASK_ALPHA_DENOMINATOR,
    MASK_ALPHA_NUMERATOR,
    OBJECT_RGB,
    RIGHT_RGB,
)
from src.pipeline.contact import (  # noqa: E402
    assess_intervals,
    derive_frame_masks,
    frame_number,
    load_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--sparse-json", type=Path, required=True)
    parser.add_argument("--dense-zip", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--rows", type=int, default=4)
    return parser.parse_args()


def _overlay(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> None:
    alpha = MASK_ALPHA_NUMERATOR
    denominator = MASK_ALPHA_DENOMINATOR
    selected = mask.astype(bool)
    if not np.any(selected):
        return
    source = rgb[selected].astype(np.uint16)
    tint = np.asarray(color, dtype=np.uint16)
    rgb[selected] = ((source * (denominator - alpha) + tint * alpha + denominator // 2) // denominator).astype(np.uint8)


def _state_label(state: object) -> str:
    kind = getattr(state, "kind")
    contact = getattr(state, "contact")
    if kind == "contact" and contact is not None:
        return contact.name
    return kind


def main() -> int:
    args = parse_args()
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    sparse = load_json(args.sparse_json)
    dense = load_json(args.dense_zip)
    assessments = {item.interpolation_id: item for item in assess_intervals(sparse, dense)}
    dense_frames = {
        (item["image"]["interpolation"], frame_number(item["image"]["name"])): item
        for item in dense["video_annotations"]
    }

    tile_width, image_height, label_height = 427, 240, 28
    tile_height = image_height + label_height
    page_size = args.columns * args.rows
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[Image.Image, str]] = []

    for selected in audit["selected_frames"]:
        number = int(selected["frame_number"])
        interpolation = selected["interpolation_id"]
        interval = assessments[interpolation]
        dense_frame = dense_frames[(interpolation, number)]
        source_path = args.frames_dir / f"{selected['video_id']}_frame_{number:010d}.jpg"
        image = Image.open(source_path).convert("RGB")
        rgb = np.asarray(image).copy()
        masks = derive_frame_masks(
            dense_frame["annotations"], interval.left_state, interval.right_state
        )
        _overlay(rgb, masks["object"], OBJECT_RGB)
        _overlay(rgb, masks["left_hand"], LEFT_RGB)
        _overlay(rgb, masks["right_hand"], RIGHT_RGB)
        rendered_image = Image.fromarray(rgb).resize((tile_width, image_height))
        label = (
            f"{interpolation} f{number}  L:{_state_label(interval.left_state)} "
            f"R:{_state_label(interval.right_state)}"
        )
        rendered.append((rendered_image, label))

    for offset in range(0, len(rendered), page_size):
        page = Image.new("RGB", (args.columns * tile_width, args.rows * tile_height), "white")
        draw = ImageDraw.Draw(page)
        for local_index, (frame, label) in enumerate(rendered[offset : offset + page_size]):
            x = (local_index % args.columns) * tile_width
            y = (local_index // args.columns) * tile_height
            page.paste(frame, (x, y + label_height))
            draw.text((x + 4, y + 7), label, fill="black")
        page.save(args.output_dir / f"contact_audit_{offset // page_size + 1:02d}.jpg", quality=94)

    print(f"Rendered {len(rendered)} selected frames into {len(list(args.output_dir.glob('contact_audit_*.jpg')))} sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
