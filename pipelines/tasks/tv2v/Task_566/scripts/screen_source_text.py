#!/usr/bin/env python3
"""Fail-closed lower-band OCR screening for task-caption leakage in Input."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path
from typing import Any

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import resolve_clean_commit  # noqa: E402
from pipeline.config import SCREENING_SCHEMA  # noqa: E402
from pipeline.source import read_exact_source, sha256_file  # noqa: E402

SAMPLE_FPS = 2.0
RECORDED_SCORE_MIN = 0.60
STRONG_SCORE_MIN = 0.75
LOWER_BAND_START = 0.58
CENTERED_MIN_WIDTH = 0.20
MIN_STRONG_FRAMES = 2


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def model_binding() -> dict[str, Any]:
    import cv2
    import numpy as np
    import onnxruntime
    import rapidocr

    root = Path(rapidocr.__file__).resolve().parent / "models"
    models = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(root.glob("*.onnx"))
    }
    if not models:
        raise ValueError("RapidOCR model files are missing")
    return {
        "name": "task566-rapidocr-overlay-screen",
        "version": "1.0.0",
        "rapidocr_version": importlib.metadata.version("rapidocr"),
        "onnxruntime_version": onnxruntime.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "models": models,
        "sampling_fps": SAMPLE_FPS,
        "recorded_score_min": RECORDED_SCORE_MIN,
        "strong_score_min": STRONG_SCORE_MIN,
        "lower_band_start": LOWER_BAND_START,
        "centered_min_width": CENTERED_MIN_WIDTH,
        "minimum_strong_frames": MIN_STRONG_FRAMES,
        "text_retention": "recognized text is retained only as normalized SHA-256",
    }


def sampled_indices(frame_count: int, fps: float) -> set[int]:
    count = max(1, int(math.ceil((frame_count / fps) * SAMPLE_FPS)))
    result = {
        min(frame_count - 1, int(round(index * fps / SAMPLE_FPS)))
        for index in range(count)
    }
    result.update({0, frame_count - 1})
    return result


def screen_video(engine: Any, path: Path, source_sha256: str) -> dict[str, Any]:
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("cannot decode source video for OCR screening")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if min(fps, frame_count, width, height) <= 0:
        raise ValueError("invalid source properties for OCR screening")
    requested = sampled_indices(frame_count, fps)
    detections: list[dict[str, Any]] = []
    decoded = sampled = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        index = decoded
        decoded += 1
        if index not in requested:
            continue
        sampled += 1
        output = engine(frame, use_cls=False, text_score=RECORDED_SCORE_MIN)
        if output is None or output.txts is None:
            continue
        if not (len(output.txts) == len(output.scores) == len(output.boxes)):
            raise ValueError("RapidOCR output lengths differ")
        for text, score, box in zip(output.txts, output.scores, output.boxes):
            score = float(score)
            normalized = " ".join(str(text).split())
            alnum = sum(character.isalnum() for character in normalized)
            if score < RECORDED_SCORE_MIN or alnum < 2:
                continue
            points = np.asarray(box, dtype=np.float64)
            if points.shape != (4, 2) or not np.isfinite(points).all():
                raise ValueError("RapidOCR returned a malformed box")
            x0, y0 = points.min(axis=0)
            x1, y1 = points.max(axis=0)
            normalized_box = [
                round(max(0.0, min(1.0, x0 / width)), 6),
                round(max(0.0, min(1.0, y0 / height)), 6),
                round(max(0.0, min(1.0, x1 / width)), 6),
                round(max(0.0, min(1.0, y1 / height)), 6),
            ]
            center_y = (normalized_box[1] + normalized_box[3]) / 2
            box_width = normalized_box[2] - normalized_box[0]
            center_x = (normalized_box[0] + normalized_box[2]) / 2
            overlay_risk = bool(
                center_y >= LOWER_BAND_START
                or (box_width >= CENTERED_MIN_WIDTH and 0.20 <= center_x <= 0.80)
            )
            detections.append(
                {
                    "frame_index": index,
                    "timestamp_seconds": round(index / fps, 6),
                    "text_sha256": text_hash(normalized),
                    "alnum_length": alnum,
                    "score": round(score, 6),
                    "box_xyxy_normalized": normalized_box,
                    "overlay_risk": overlay_risk,
                }
            )
    capture.release()
    if decoded != frame_count:
        raise ValueError("OCR screening did not decode the complete source video")
    strong_frames = sorted(
        {
            record["frame_index"]
            for record in detections
            if record["overlay_risk"] and record["score"] >= STRONG_SCORE_MIN
        }
    )
    disposition = (
        "exclude_burned_text" if len(strong_frames) >= MIN_STRONG_FRAMES else "clear"
    )
    return {
        "sha256": source_sha256,
        "disposition": disposition,
        "method": "rapidocr-screen-space-text/1",
        "decoded_frames": decoded,
        "sampled_frames": sampled,
        "recorded_detection_count": len(detections),
        "strong_overlay_risk_frames": strong_frames,
        "detections": detections,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit")
    arguments = parser.parse_args()
    commit = arguments.commit or resolve_clean_commit(ROOT.parents[2])
    inventory = json.loads(arguments.inventory.read_text(encoding="utf-8"))
    try:
        from rapidocr import RapidOCR
    except ImportError as error:
        raise RuntimeError("rapidocr is required for source-text screening") from error
    engine = RapidOCR(
        params={
            "Global.log_level": "error",
            "Det.limit_side_len": 640,
            "Det.limit_type": "max",
        }
    )
    records = []
    client = boto3.client("s3")
    for candidate in inventory["candidates"]:
        if candidate["desirable_filtering"] != "desirable":
            continue
        source = (
            arguments.source_cache / candidate["source"]["sha256"] / "input_video.mp4"
        )
        if not source.exists():
            read_exact_source(candidate, source, s3_client=client)
        records.append(screen_video(engine, source, candidate["source"]["sha256"]))
    result = {
        "schema_version": SCREENING_SCHEMA,
        "generation_commit": commit,
        "join_sha256": inventory["join_sha256"],
        "archive_sha256": inventory["archive_sha256"],
        "base_inventory_sha256": sha256_file(arguments.inventory),
        "detector": model_binding(),
        "record_count": len(records),
        "clear_count": sum(record["disposition"] == "clear" for record in records),
        "excluded_count": sum(
            record["disposition"] == "exclude_burned_text" for record in records
        ),
        "records": records,
    }
    result["screening_sha256"] = hashlib.sha256(canonical_bytes(result)).hexdigest()
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if arguments.output.exists():
        if arguments.output.read_text(encoding="utf-8") != payload:
            raise FileExistsError("refusing to overwrite a different screening report")
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "record_count": result["record_count"],
                "clear_count": result["clear_count"],
                "excluded_count": result["excluded_count"],
                "screening_sha256": result["screening_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
