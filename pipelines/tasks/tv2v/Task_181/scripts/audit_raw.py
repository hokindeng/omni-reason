#!/usr/bin/env python3
"""Audit YouTube-VIS train relationships and render deterministic mask/frame checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.source import (  # noqa: E402
    YouTubeVISSource,
    decode_segmentation,
    read_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument("--frames-root", type=Path)
    frames.add_argument("--frames-archive", type=Path)
    parser.add_argument("--visualization-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--visualization-count", type=int, default=50)
    parser.add_argument("--verify-all-frames", action="store_true")
    parser.add_argument(
        "--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS
    )
    return parser.parse_args()


def write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different file: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary collision: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


def evenly_spaced(values: list[int], count: int) -> tuple[int, ...]:
    if count <= 0 or count > len(values):
        raise ValueError("visualization-count must be within the video inventory")
    if count == 1:
        return (values[0],)
    indices = [round(index * (len(values) - 1) / (count - 1)) for index in range(count)]
    selected = tuple(values[index] for index in indices)
    if len(set(selected)) != count:
        raise RuntimeError("Evenly spaced video selection is not unique")
    return selected


def category_color(category_id: int, instance_id: int) -> np.ndarray:
    digest = hashlib.sha256(f"{category_id}:{instance_id}".encode("ascii")).digest()
    return np.asarray(
        [64 + digest[0] % 192, 64 + digest[1] % 192, 64 + digest[2] % 192],
        dtype=np.uint8,
    )


def render_check(
    source: YouTubeVISSource, video_id: int
) -> tuple[bytes, dict[str, object]]:
    video = source.videos[video_id]
    instances = source.instances_by_video.get(video_id, ())
    chosen_index: int | None = None
    visible: list[tuple[int, int, np.ndarray]] = []
    for frame_index in range(len(video.file_names)):
        current: list[tuple[int, int, np.ndarray]] = []
        for instance in instances:
            mask = decode_segmentation(
                instance.segmentations[frame_index],
                height=video.height,
                width=video.width,
            )
            if np.any(mask):
                current.append((instance.id, instance.category_id, mask))
        if current:
            chosen_index = frame_index
            visible = current
            break
    if chosen_index is None:
        raise ValueError(f"Selected video has no visible annotated mask: {video_id}")
    with source.open_frame(video.file_names[chosen_index]) as stream:
        original = read_image(stream)
    overlay = original.astype(np.float32)
    for instance_id, category_id, mask in visible:
        color = category_color(category_id, instance_id).astype(np.float32)
        overlay[mask] = 0.55 * overlay[mask] + 0.45 * color
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, color.tolist(), 2)
    overlay = np.clip(np.rint(overlay), 0, 255).astype(np.uint8)
    combined = np.concatenate((original, overlay), axis=1)
    from io import BytesIO

    buffer = BytesIO()
    Image.fromarray(combined, "RGB").save(buffer, format="PNG", optimize=False)
    payload = buffer.getvalue()
    details: dict[str, object] = {
        "video_id": video_id,
        "frame_index": chosen_index,
        "frame_name": video.file_names[chosen_index],
        "visible_instance_ids": [value[0] for value in visible],
        "visible_category_ids": [value[1] for value in visible],
        "png_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return payload, details


def main() -> int:
    args = parse_args()
    if args.visualization_count < 1:
        raise ValueError("visualization-count must be positive")
    with YouTubeVISSource(
        annotations=args.annotations.resolve(),
        frames_root=(args.frames_root.resolve() if args.frames_root else None),
        frames_archive=(args.frames_archive.resolve() if args.frames_archive else None),
        require_official_counts=not args.allow_fixture_counts,
    ) as source:
        inventory = source.inventory_report()
        verified_frames = 0
        decoded_mask_slots = 0
        nonempty_mask_slots = 0
        if args.verify_all_frames:
            for video in source.videos.values():
                instances = source.instances_by_video.get(video.id, ())
                for frame_index, file_name in enumerate(video.file_names):
                    with source.open_frame(file_name) as stream:
                        frame = read_image(stream)
                    if frame.shape != (video.height, video.width, 3):
                        raise ValueError(f"Frame geometry mismatch: {file_name}")
                    verified_frames += 1
                    for instance in instances:
                        segmentation = instance.segmentations[frame_index]
                        if (
                            segmentation is None
                            or segmentation == []
                            or segmentation == {}
                        ):
                            continue
                        mask = decode_segmentation(
                            segmentation,
                            height=video.height,
                            width=video.width,
                        )
                        decoded_mask_slots += 1
                        if not np.any(mask):
                            raise ValueError(
                                "Declared mask decodes empty: "
                                f"instance={instance.id}, frame={frame_index}"
                            )
                        nonempty_mask_slots += 1
            if decoded_mask_slots != inventory["declared_visible_mask_slot_count"]:
                raise RuntimeError(
                    "Decoded mask-slot count does not cover every declared visible mask"
                )
        selected = evenly_spaced(sorted(source.videos), args.visualization_count)
        visualizations = []
        for video_id in selected:
            payload, details = render_check(source, video_id)
            filename = f"video-{video_id}-mask-alignment.png"
            write_same_or_fail(args.visualization_root.resolve() / filename, payload)
            details["file"] = filename
            visualizations.append(details)
        report = {
            "schema": "task181-youtube-vis-raw-audit/1",
            "inventory": inventory,
            "all_frames_verified": args.verify_all_frames,
            "verified_frame_count": verified_frames,
            "decoded_mask_slot_count": decoded_mask_slots,
            "nonempty_mask_slot_count": nonempty_mask_slots,
            "mask_alignment_visualization_count": len(visualizations),
            "mask_alignment_visualizations": visualizations,
        }
        report["audit_sha256"] = hashlib.sha256(
            json.dumps(
                report,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        write_same_or_fail(
            args.report.resolve(),
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
        )
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
