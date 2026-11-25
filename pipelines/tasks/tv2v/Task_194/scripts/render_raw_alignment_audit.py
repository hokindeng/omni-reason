#!/usr/bin/env python3
"""Render a deterministic >=50-sequence TrackingNet frame/box alignment audit."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import (  # noqa: E402
    download_s3_object_to_path,
    parse_annotation_bytes,
    parse_s3_uri,
    s3_client,
)


RAW_PREFIX = "raw/taxonomy/Task_194_tracking_error_correction_data-pipeline/"
EXPECTED_SEQUENCES = 7533
CHUNK_QUOTAS = {"TRAIN_0": 17, "TRAIN_1": 17, "TRAIN_2": 16}
FRAMES_PER_SEQUENCE = 5
SEQUENCES_PER_PAGE = 10
THUMB_HEIGHT = 180
HEADER_HEIGHT = 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--raw-prefix", default=RAW_PREFIX)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def list_descriptor_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = str(item["Key"])
            if "/sequences/" in key and key.endswith("/source.json"):
                keys.append(key)
    return sorted(keys)


def select_descriptors(descriptors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for chunk, quota in CHUNK_QUOTAS.items():
        eligible = [
            item
            for item in descriptors
            if item["chunk"] == chunk and item["audit"]["status"] == "pass"
        ]
        eligible.sort(
            key=lambda item: hashlib.sha256(
                f"task194-raw-alignment/1\n{item['sequence_id']}".encode()
            ).hexdigest()
        )
        if len(eligible) < quota:
            raise ValueError(f"{chunk} has fewer than {quota} passing descriptors")
        selected.extend(eligible[:quota])
    selected.sort(key=lambda item: (item["chunk"], item["sequence_id"]))
    return selected


def frame_indexes(frame_count: int) -> list[int]:
    if frame_count < FRAMES_PER_SEQUENCE:
        raise ValueError("sequence has too few frames for the alignment audit")
    return [
        int(math.floor(position * (frame_count - 1) / (FRAMES_PER_SEQUENCE - 1)))
        for position in range(FRAMES_PER_SEQUENCE)
    ]


def render_sequence_strip(
    *,
    descriptor: dict[str, Any],
    client: Any,
    temporary_root: Path,
) -> tuple[Image.Image, dict[str, Any]]:
    sequence_id = descriptor["sequence_id"]
    zip_path = temporary_root / f"{descriptor['chunk']}-{sequence_id}.zip"
    download_s3_object_to_path(
        client, descriptor["artifacts"]["frames_zip"]["uri"], zip_path
    )
    annotation_bucket, annotation_key = parse_s3_uri(
        descriptor["artifacts"]["annotation"]["uri"]
    )
    annotation_bytes = client.get_object(Bucket=annotation_bucket, Key=annotation_key)[
        "Body"
    ].read()
    boxes = parse_annotation_bytes(annotation_bytes)
    indexes = frame_indexes(len(boxes))
    rendered: list[Image.Image] = []
    dimensions: list[list[int]] = []
    with zipfile.ZipFile(zip_path) as archive:
        members = {
            int(Path(info.filename).stem): info
            for info in archive.infolist()
            if not info.is_dir()
        }
        if len(members) != len(boxes):
            raise ValueError(
                f"{sequence_id} frame/box count mismatch during visual audit"
            )
        for index in indexes:
            with archive.open(members[index]) as handle:
                with Image.open(handle) as source:
                    source.load()
                    image = source.convert("RGB")
            dimensions.append([image.width, image.height])
            scale = THUMB_HEIGHT / image.height
            thumb_width = max(1, int(math.floor(image.width * scale + 0.5)))
            thumb = image.resize((thumb_width, THUMB_HEIGHT), Image.Resampling.LANCZOS)
            box = boxes[index]
            draw = ImageDraw.Draw(thumb)
            draw.rectangle(
                [
                    box.x * scale,
                    box.y * scale,
                    (box.x + box.width) * scale,
                    (box.y + box.height) * scale,
                ],
                outline=(240, 200, 8),
                width=3,
            )
            draw.rectangle((0, 0, 74, 20), fill=(0, 0, 0))
            draw.text((4, 3), f"frame {index}", fill=(255, 255, 255))
            rendered.append(thumb)
    strip_width = sum(image.width for image in rendered)
    strip = Image.new("RGB", (strip_width, HEADER_HEIGHT + THUMB_HEIGHT), (25, 25, 25))
    ImageDraw.Draw(strip).text(
        (4, 5),
        f"{descriptor['chunk']} / {sequence_id} / {len(boxes)} frames+boxes",
        fill=(255, 255, 255),
        font=ImageFont.load_default(),
    )
    left = 0
    for image in rendered:
        strip.paste(image, (left, HEADER_HEIGHT))
        left += image.width
    zip_path.unlink(missing_ok=True)
    return strip, {
        "chunk": descriptor["chunk"],
        "sequence_id": sequence_id,
        "source_uri": descriptor["source_uri"],
        "frame_count": len(boxes),
        "box_count": len(boxes),
        "sampled_frame_indexes": indexes,
        "sampled_dimensions": dimensions,
        "machine_pairing_status": "PASS",
        "visual_alignment_status": "PENDING_OWNER_INSPECTION",
    }


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("--workers must be in [1,16]")
    client = s3_client(args.profile, args.region)
    keys = list_descriptor_keys(client, args.bucket, args.raw_prefix)
    if len(keys) != EXPECTED_SEQUENCES:
        raise SystemExit(
            f"formal visual audit requires {EXPECTED_SEQUENCES} descriptors, observed {len(keys)}"
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        descriptors = list(
            executor.map(
                lambda key: json.loads(
                    client.get_object(Bucket=args.bucket, Key=key)["Body"].read()
                ),
                keys,
            )
        )
    selected = select_descriptors(descriptors)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    page_files: list[dict[str, Any]] = []
    strips: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="task194-alignment-") as temporary:
        temporary_root = Path(temporary)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            rendered = executor.map(
                lambda descriptor: render_sequence_strip(
                    descriptor=descriptor,
                    client=client,
                    temporary_root=temporary_root,
                ),
                selected,
            )
            for ordinal, (strip, report) in enumerate(rendered, 1):
                strips.append(strip)
                reports.append(report)
                if len(strips) == SEQUENCES_PER_PAGE or ordinal == len(selected):
                    page_number = len(page_files) + 1
                    page_width = max(image.width for image in strips)
                    page_height = sum(image.height for image in strips)
                    page = Image.new("RGB", (page_width, page_height), (12, 12, 12))
                    top = 0
                    for image in strips:
                        page.paste(image, (0, top))
                        top += image.height
                    page_path = (
                        args.output_dir / f"raw-alignment-page-{page_number:02d}.png"
                    )
                    page.save(page_path, format="PNG", optimize=True)
                    page_files.append(
                        {
                            "file": page_path.name,
                            "bytes": page_path.stat().st_size,
                            "sha256": sha256_path(page_path),
                            "sequence_count": len(strips),
                        }
                    )
                    strips = []
    value = {
        "schema_version": "task194-raw-alignment-visual-audit/1",
        "status": "AWAITING_OWNER_VISUAL_INSPECTION",
        "selection": {
            "method": "lowest SHA256(task194-raw-alignment/1\\nsequence_id) within chunk",
            "chunk_quotas": CHUNK_QUOTAS,
            "sequence_count": len(reports),
            "frames_per_sequence": FRAMES_PER_SEQUENCE,
        },
        "source_fps_evidence": {
            "released_cadence_fps": 30,
            "basis": "official YT-BB download contract requires 30-FPS accurate-seek decode; TrackingNet publishes those extracted JPEG sequences without per-sequence container FPS metadata",
            "bounded_anchor_probe": {
                "sequence_id": "__Q5A7gExpI_0",
                "checked_anchors": 13,
                "mean_iou": 0.984975,
                "mapping": "one-second anchors at 30-frame intervals after the documented leading one-second offset",
            },
        },
        "pages": page_files,
        "sequences": reports,
    }
    value["report_digest"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_bytes(canonical_json_bytes(value))
    print(
        json.dumps(
            {
                "status": value["status"],
                "sequence_count": len(reports),
                "page_count": len(page_files),
                "report_output": str(args.report_output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
