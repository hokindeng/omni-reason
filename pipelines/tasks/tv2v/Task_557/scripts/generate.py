#!/usr/bin/env python3
"""Generate MoCA camouflaged-animal bbox/motion-state visualization pairs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    ARCHIVE_NAME,
    DATASET,
    DATASET_LICENSE,
    DISPLAY_FPS,
    FINAL_PREFIX,
    OUTPUT_SIZE,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
    prompt,
)
from src.pipeline.inventory import canonical_sha256, select_gate_b, sha256_file  # noqa: E402

FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
MOTION_BGR = {"locomotion": (0, 165, 255), "subtle_motion": (255, 255, 0), "still": (180, 180, 180)}
MAX_PUBLISHER_BBOX_OVERFLOW_PX = 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("local", "validation", "full"), required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    return parser.parse_args()


def probe(path: Path) -> dict[str, Any]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,codec_name,pix_fmt",
                "-of", "json", str(path),
            ],
            text=True,
        )
    )["streams"][0]
    numerator, denominator = payload["r_frame_rate"].split("/", 1)
    return {
        "file": path.name,
        "width": int(payload["width"]),
        "height": int(payload["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(payload["nb_read_frames"]),
        "codec": payload["codec_name"],
        "pixel_format": payload["pix_fmt"],
    }


def metadata_media(probe_result: dict[str, Any]) -> dict[str, Any]:
    """Return the exact closed Metadata 1.2 media object."""
    return {
        key: probe_result[key]
        for key in ("file", "width", "height", "fps", "num_frames")
    }


def transcode(source: Path, destination: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(source), "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(DISPLAY_FPS), "-tag:v", "avc1", "-movflags", "+faststart", str(destination),
        ],
        check=True,
    )


def scale_publisher_bbox(
    bbox_xywh: list[float], source_size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Clip publisher rounding drift at image edges, then scale the bbox."""
    source_width, source_height = source_size
    x, y, box_width, box_height = bbox_xywh
    if box_width <= 0 or box_height <= 0:
        raise ValueError("publisher bbox must have positive width and height")
    overflow = max(
        0.0,
        -x,
        -y,
        x + box_width - source_width,
        y + box_height - source_height,
    )
    if overflow > MAX_PUBLISHER_BBOX_OVERFLOW_PX:
        raise ValueError(f"publisher bbox exceeds the frame by {overflow:.3f}px")
    x1_source = min(max(x, 0.0), float(source_width))
    y1_source = min(max(y, 0.0), float(source_height))
    x2_source = min(max(x + box_width, 0.0), float(source_width))
    y2_source = min(max(y + box_height, 0.0), float(source_height))
    x1 = round(x1_source * OUTPUT_SIZE[0] / source_width)
    y1 = round(y1_source * OUTPUT_SIZE[1] / source_height)
    x2 = round(x2_source * OUTPUT_SIZE[0] / source_width)
    y2 = round(y2_source * OUTPUT_SIZE[1] / source_height)
    if not (0 <= x1 < x2 <= OUTPUT_SIZE[0] and 0 <= y1 < y2 <= OUTPUT_SIZE[1]):
        raise ValueError("publisher bbox is empty after bounded edge clipping")
    return x1, y1, x2, y2


def generate_videos(source_root: Path, candidate: dict[str, Any], input_path: Path, target_path: Path) -> None:
    input_intermediate = input_path.with_name(".input.intermediate.mp4")
    target_intermediate = target_path.with_name(".target.intermediate.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    input_writer = cv2.VideoWriter(str(input_intermediate), fourcc, DISPLAY_FPS, OUTPUT_SIZE)
    target_writer = cv2.VideoWriter(str(target_intermediate), fourcc, DISPLAY_FPS, OUTPUT_SIZE)
    if not input_writer.isOpened() or not target_writer.isOpened():
        raise RuntimeError("cannot open intermediate video writers")
    try:
        for row in candidate["frames"]:
            path = source_root / "MoCA" / "JPEGImages" / candidate["sequence"] / f"{row['frame_id']:05d}.jpg"
            original = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if original is None:
                raise ValueError(f"cannot decode {path}")
            height, width = original.shape[:2]
            frame = cv2.resize(original, OUTPUT_SIZE, interpolation=cv2.INTER_AREA)
            target = frame.copy()
            try:
                x1, y1, x2, y2 = scale_publisher_bbox(row["bbox_xywh"], (width, height))
            except ValueError as error:
                raise ValueError(f"invalid publisher bbox for {path}: {error}") from error
            cv2.rectangle(target, (x1, y1), (x2, y2), MOTION_BGR[row["motion_state"]], 5, cv2.LINE_AA)
            input_writer.write(frame)
            target_writer.write(target)
    finally:
        input_writer.release()
        target_writer.release()
    try:
        transcode(input_intermediate, input_path)
        transcode(target_intermediate, target_path)
    finally:
        input_intermediate.unlink(missing_ok=True)
        target_intermediate.unlink(missing_ok=True)


def _assert_clean_formal(stage: str, expected: str) -> None:
    if not FULL_SHA.fullmatch(expected):
        raise ValueError("--producing-commit must be a full lowercase SHA")
    if stage == "local":
        return
    head = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "status", "--porcelain=v1", "--untracked-files=all"], text=True
    )
    if head != expected or status:
        raise ValueError("formal generation requires the exact clean producing commit")


def main() -> None:
    args = parse_args()
    _assert_clean_formal(args.stage, args.producing_commit)
    if args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite {args.audit_output}")
    inventory = json.loads(args.inventory.read_text())
    if inventory.get("schema_version") != "task557-moca-source-inventory/1":
        raise ValueError("wrong inventory schema")
    candidates = select_gate_b(inventory) if args.stage == "validation" else inventory["candidates"]
    raw_archive = inventory["raw_objects"][ARCHIVE_NAME]
    args.output_root.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for candidate in candidates:
        ordinal = int(candidate["candidate_index"]) + 1
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        destination = args.output_root / sample_id
        expected_prompt = prompt() + "\n"
        if destination.exists():
            metadata = json.loads((destination / "metadata.json").read_text())
            if metadata["sample_id"] != sample_id or (destination / "prompt.txt").read_text() != expected_prompt:
                raise ValueError(f"existing sample identity collision: {sample_id}")
            status = "skipped"
        else:
            temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=args.output_root))
            try:
                generate_videos(
                    args.source_root,
                    candidate,
                    temporary / "input_video.mp4",
                    temporary / "target_video.mp4",
                )
                input_probe = probe(temporary / "input_video.mp4")
                target_probe = probe(temporary / "target_video.mp4")
                if input_probe != {**target_probe, "file": "input_video.mp4"}:
                    raise ValueError("Input/Target media identity differs")
                if input_probe["codec"] != "h264" or input_probe["pixel_format"] != "yuv420p":
                    raise ValueError("canonical media must be H.264/yuv420p")
                source = {
                    "dataset": DATASET,
                    "split": "publisher-release",
                    "sample_id": candidate["sequence"],
                    "uri": raw_archive["s3_uri"],
                }
                task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
                optional = {
                    "source_license": DATASET_LICENSE,
                    "sequence": candidate["sequence"],
                    "source_frame_ids": [row["frame_id"] for row in candidate["frames"]],
                    "display_fps": DISPLAY_FPS,
                    "display_cadence_note": "every fifth publisher JPEG; display cadence only",
                    "motion_color_bgr": {key: list(value) for key, value in MOTION_BGR.items()},
                    "annotation_policy": "publisher-bbox-with-at-most-2px-edge-clipping-and-forward-filled-publisher-motion-state",
                    "source_inventory_sha256": inventory["inventory_sha256"],
                    "raw_archive": {
                        key: raw_archive[key] for key in ("s3_uri", "version_id", "sha256", "bytes")
                    },
                }
                metadata = {
                    "schema_version": "1.2",
                    "sample_id": sample_id,
                    "task": task,
                    "source": source,
                    "media": {
                        "input": metadata_media(input_probe),
                        "target": metadata_media(target_probe),
                    },
                    "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": args.producing_commit},
                    "optional": optional,
                    "identity": {
                        "sample_fingerprint": canonical_sha256({"task": task, "source": source, "optional": optional})
                    },
                }
                (temporary / "prompt.txt").write_text(expected_prompt)
                (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
                os.rename(temporary, destination)
                status = "written"
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        files = sorted(destination.iterdir())
        if [path.name for path in files] != ["input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4"]:
            raise ValueError("sample must contain exactly four canonical files")
        audit_rows.append(
            {
                "sample_id": sample_id,
                "candidate_index": candidate["candidate_index"],
                "sequence": candidate["sequence"],
                "status": status,
                "files": {
                    path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in files
                },
            }
        )
    audit = {
        "schema_version": "task557-generation-audit/1",
        "stage": args.stage,
        "producing_commit": args.producing_commit,
        "source_inventory_sha256": inventory["inventory_sha256"],
        "sample_count": len(audit_rows),
        "written": sum(row["status"] == "written" for row in audit_rows),
        "skipped": sum(row["status"] == "skipped" for row in audit_rows),
        "final_prefix": FINAL_PREFIX if args.stage == "full" else None,
        "samples": audit_rows,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: audit[key] for key in ("stage", "sample_count", "written", "skipped")}))


if __name__ == "__main__":
    main()
