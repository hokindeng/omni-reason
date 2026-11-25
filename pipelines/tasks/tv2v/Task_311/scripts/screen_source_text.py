#!/usr/bin/env python3
"""Screen every Task 311 source video for burned-in text and media integrity."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import boto3
import numpy as np
from botocore.config import Config as BotocoreConfig


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.composite_raw import (  # noqa: E402
    CompositeRawReader,
    canonical_bytes,
    load_inventory,
    materialize_object,
)
from src.pipeline.render import NativeFrameDecoder, SourceMediaFacts  # noqa: E402
from src.pipeline.source import NExTQASource  # noqa: E402


EXPECTED_ACCOUNT = "__OMNI_AWS_ACCOUNT__"
SCREEN_FPS = 2.0
OCR_LIMIT_SIDE_LEN = 640
OCR_LIMIT_TYPE = "max"
OCR_RECORDED_SCORE_MIN = 0.60
OCR_STRONG_SCORE_MIN = 0.75
OCR_SINGLE_CHAR_PERSISTENT_SCORE_MIN = 0.90
OCR_SINGLE_CHAR_CENTER_DISTANCE_MAX = 0.03
OCR_SINGLE_CHAR_PERSISTENT_MIN_FRAMES = 3
OCR_SINGLE_CHAR_PERSISTENT_MIN_SPAN_SECONDS = 1.0
OCR_SINGLE_CHAR_PERSISTENT_MAX_SPAN_SECONDS = 5.0
OCR_SINGLE_CHAR_CORNER_BAND = 0.12
OCR_SINGLE_CHAR_MAX_BOX_EDGE = 0.20
ANNOTATION_PATHS = (
    "annotations/NExT-OE/train.csv",
    "annotations/NExT-OE/val.csv",
    "annotations/NExT-OE/test.csv",
    "annotations/NExT-QA/map_vid_vidorID.json",
)
SCREEN_CHECKPOINT_SCHEMA = "task311-source-text-screening-checkpoint/2"


class OCRRuntimeError(RuntimeError):
    pass


def json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"


def write_json_atomic(path: Path, value: Any) -> None:
    payload = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_same_or_fail(path: Path, value: Any) -> None:
    payload = json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def seal_screening_checkpoint(
    *,
    generation_commit: str,
    raw_inventory_sha256: str,
    screening_config_sha256: str,
    total_video_count: int,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    checkpoint: dict[str, Any] = {
        "schema": SCREEN_CHECKPOINT_SCHEMA,
        "generation_commit": generation_commit,
        "raw_inventory_sha256": raw_inventory_sha256,
        "screening_config_sha256": screening_config_sha256,
        "total_video_count": total_video_count,
        "completed_video_count": len(records),
        "records": records,
    }
    checkpoint["checkpoint_sha256"] = hashlib.sha256(
        canonical_bytes(checkpoint)
    ).hexdigest()
    return checkpoint


def load_screening_checkpoint(
    path: Path,
    *,
    generation_commit: str,
    raw_inventory_sha256: str,
    screening_config_sha256: str,
    video_records: list[dict[str, Any]],
    expected_by_member: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema",
        "generation_commit",
        "raw_inventory_sha256",
        "screening_config_sha256",
        "total_video_count",
        "completed_video_count",
        "records",
        "checkpoint_sha256",
    }
    if not isinstance(checkpoint, dict) or set(checkpoint) != expected_keys:
        raise ValueError("Source-screening checkpoint shape differs")
    supplied_digest = checkpoint["checkpoint_sha256"]
    unsigned = {
        key: value
        for key, value in checkpoint.items()
        if key != "checkpoint_sha256"
    }
    if supplied_digest != hashlib.sha256(canonical_bytes(unsigned)).hexdigest():
        raise ValueError("Source-screening checkpoint digest differs")
    if (
        checkpoint["schema"] != SCREEN_CHECKPOINT_SCHEMA
        or checkpoint["generation_commit"] != generation_commit
        or checkpoint["raw_inventory_sha256"] != raw_inventory_sha256
        or checkpoint["screening_config_sha256"] != screening_config_sha256
        or checkpoint["total_video_count"] != len(video_records)
    ):
        raise ValueError("Source-screening checkpoint identity differs")
    completed = checkpoint["completed_video_count"]
    records = checkpoint["records"]
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or completed <= 0
        or completed > len(video_records)
        or (completed % 5 != 0 and completed != len(video_records))
        or not isinstance(records, list)
        or len(records) != completed
        or not all(isinstance(record, dict) for record in records)
    ):
        raise ValueError("Source-screening checkpoint progress is malformed")

    result: dict[str, dict[str, Any]] = {}
    for raw_record, record in zip(video_records[:completed], records):
        member = raw_record["logical_member"]
        expected = expected_by_member.get(member)
        reasons = record.get("reason_codes")
        decision = record.get("decision")
        detections = record.get("detections", [])
        if (
            expected is None
            or record.get("logical_member") != member
            or record.get("video_id") != expected["video_id"]
            or record.get("raw_sha256") != raw_record["sha256"]
            or record.get("raw_backend") != raw_record["backend"]
            or decision not in {"ELIGIBLE_NO_DETECTED_TEXT", "EXCLUDE"}
            or not isinstance(reasons, list)
            or any(not isinstance(reason, str) or not reason for reason in reasons)
            or (decision == "ELIGIBLE_NO_DETECTED_TEXT" and reasons)
            or (decision == "EXCLUDE" and not reasons)
            or not isinstance(detections, list)
            or any(
                not isinstance(detection, dict)
                or "text" in detection
                or not isinstance(detection.get("text_sha256"), str)
                or len(detection["text_sha256"]) != 64
                for detection in detections
            )
            or member in result
        ):
            raise ValueError(
                f"Source-screening checkpoint record differs: {member}"
            )
        result[member] = record
    return result


def object_index(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for item in inventory["objects"]:
        relative = item.get("relative_key")
        if not isinstance(relative, str) or not relative:
            raise ValueError("Raw object lacks relative_key")
        if relative in result:
            raise ValueError(f"Duplicate Raw relative key: {relative}")
        result[relative] = item
    return result


def materialize_annotations(
    s3: Any,
    inventory: dict[str, Any],
    dataset_root: Path,
) -> None:
    objects = object_index(inventory)
    for relative in ANNOTATION_PATHS:
        record = objects.get(relative)
        if record is None:
            raise ValueError(f"Raw inventory lacks annotation: {relative}")
        materialize_object(s3, record, dataset_root / relative)
    (dataset_root / "NExTVideo").mkdir(parents=True, exist_ok=True)


def expected_media_by_member(dataset_root: Path) -> dict[str, dict[str, Any]]:
    source = NExTQASource(
        dataset_root,
        require_official_counts=True,
        require_media=False,
    )
    rows = source._read_rows()
    mapping = source._load_map()
    by_video: dict[str, dict[str, Any]] = {}
    for row in rows:
        facts = {
            "video_id": row.video_id,
            "width": row.width,
            "height": row.height,
            "num_frames": row.frame_count,
        }
        prior = by_video.setdefault(row.video_id, facts)
        if prior != facts:
            raise ValueError(f"Official media facts vary within video {row.video_id}")
    result = {
        f"NExTVideo/{mapping[video_id]}.mp4": facts
        for video_id, facts in by_video.items()
    }
    if len(result) != 5_440:
        raise ValueError("Official media-fact video census changed")
    return result


def probe_quick(ffprobe: str, path: Path, expected_frames: int) -> tuple[SourceMediaFacts, dict[str, Any]]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("Expected exactly one primary source video stream")
    stream = streams[0]
    raw_rate = stream.get("avg_frame_rate")
    if raw_rate in {None, "0/0", "N/A"}:
        raw_rate = stream.get("r_frame_rate")
    rate = Fraction(str(raw_rate))
    width = int(stream["width"])
    height = int(stream["height"])
    if rate <= 0 or min(width, height, expected_frames) <= 0:
        raise ValueError("Invalid source video facts")
    header_frames = stream.get("nb_frames")
    return (
        SourceMediaFacts(
            width=width,
            height=height,
            fps_fraction=f"{rate.numerator}/{rate.denominator}",
            fps=float(rate),
            num_frames=expected_frames,
        ),
        {
            "codec_name": stream.get("codec_name"),
            "width": width,
            "height": height,
            "fps_fraction": f"{rate.numerator}/{rate.denominator}",
            "fps": float(rate),
            "header_num_frames": (
                int(header_frames)
                if isinstance(header_frames, str) and header_frames.isdigit()
                else None
            ),
        },
    )


def sampled_indices(num_frames: int, fps: float) -> set[int]:
    duration = num_frames / fps
    count = max(1, int(math.ceil(duration * SCREEN_FPS)))
    indices = {
        min(num_frames - 1, int(round(index * fps / SCREEN_FPS)))
        for index in range(count)
    }
    indices.update({0, num_frames - 1})
    return indices


def normalized_alnum_length(text: str) -> int:
    return sum(character.isalnum() for character in text)


def normalized_box(box: Any, width: int, height: int) -> list[float]:
    array = np.asarray(box, dtype=np.float64)
    if array.shape != (4, 2) or not np.isfinite(array).all():
        raise OCRRuntimeError("RapidOCR returned a malformed box")
    x0, y0 = array.min(axis=0)
    x1, y1 = array.max(axis=0)
    return [
        float(round(max(0.0, min(1.0, x0 / width)), 6)),
        float(round(max(0.0, min(1.0, y0 / height)), 6)),
        float(round(max(0.0, min(1.0, x1 / width)), 6)),
        float(round(max(0.0, min(1.0, y1 / height)), 6)),
    ]


def text_hash(text: str) -> str:
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def single_character_corner_watermark_persists(
    detections: list[dict[str, Any]],
) -> bool:
    singles = [
        item
        for item in detections
        if item["alnum_length"] == 1
        and item["score"] >= OCR_SINGLE_CHAR_PERSISTENT_SCORE_MIN
    ]
    for index, first in enumerate(singles):
        first_box = first["box_xyxy_normalized"]
        first_center = (
            (first_box[0] + first_box[2]) / 2,
            (first_box[1] + first_box[3]) / 2,
        )
        first_width = first_box[2] - first_box[0]
        first_height = first_box[3] - first_box[1]
        in_corner = (
            first_center[0] <= OCR_SINGLE_CHAR_CORNER_BAND
            or first_center[0] >= 1 - OCR_SINGLE_CHAR_CORNER_BAND
        ) and (
            first_center[1] <= OCR_SINGLE_CHAR_CORNER_BAND
            or first_center[1] >= 1 - OCR_SINGLE_CHAR_CORNER_BAND
        )
        if (
            not in_corner
            or max(first_width, first_height) > OCR_SINGLE_CHAR_MAX_BOX_EDGE
        ):
            continue
        matches = [first]
        for second in singles[index + 1 :]:
            if first["text_sha256"] != second["text_sha256"]:
                continue
            span = second["timestamp_seconds"] - first["timestamp_seconds"]
            if span > OCR_SINGLE_CHAR_PERSISTENT_MAX_SPAN_SECONDS:
                break
            if second["frame_index"] == first["frame_index"]:
                continue
            second_box = second["box_xyxy_normalized"]
            second_center = (
                (second_box[0] + second_box[2]) / 2,
                (second_box[1] + second_box[3]) / 2,
            )
            distance = math.dist(first_center, second_center)
            if distance <= OCR_SINGLE_CHAR_CENTER_DISTANCE_MAX:
                matches.append(second)
                if (
                    len({item["frame_index"] for item in matches})
                    >= OCR_SINGLE_CHAR_PERSISTENT_MIN_FRAMES
                    and span >= OCR_SINGLE_CHAR_PERSISTENT_MIN_SPAN_SECONDS
                ):
                    return True
    return False


def detector_binding(engine: Any) -> dict[str, Any]:
    import cv2
    import onnxruntime
    import rapidocr

    model_root = Path(rapidocr.__file__).resolve().parent / "models"
    model_files = {
        path.name: {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(model_root.iterdir())
        if path.is_file() and path.suffix == ".onnx"
    }
    if not model_files:
        raise OCRRuntimeError("RapidOCR model files are missing")
    return {
        "name": "task311-rapidocr-source-text-screen",
        "version": "1.0.0",
        "rapidocr_version": importlib.metadata.version("rapidocr"),
        "onnxruntime_version": onnxruntime.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "models": model_files,
        "sampling_fps": SCREEN_FPS,
        "sampling_rule": (
            "round(k * source_fps / 2) for k=0..ceil(duration*2)-1, "
            "plus exact first and last frames"
        ),
        "detector_limit_side_len": OCR_LIMIT_SIDE_LEN,
        "detector_limit_type": OCR_LIMIT_TYPE,
        "recorded_score_min": OCR_RECORDED_SCORE_MIN,
        "strong_score_min": OCR_STRONG_SCORE_MIN,
        "strong_min_alnum_characters": 2,
        "persistent_single_character_score_min": (
            OCR_SINGLE_CHAR_PERSISTENT_SCORE_MIN
        ),
        "persistent_single_character_corner_band": OCR_SINGLE_CHAR_CORNER_BAND,
        "persistent_single_character_max_box_edge": OCR_SINGLE_CHAR_MAX_BOX_EDGE,
        "persistent_single_character_center_distance_max": (
            OCR_SINGLE_CHAR_CENTER_DISTANCE_MAX
        ),
        "persistent_single_character_min_frames": (
            OCR_SINGLE_CHAR_PERSISTENT_MIN_FRAMES
        ),
        "persistent_single_character_min_span_seconds": (
            OCR_SINGLE_CHAR_PERSISTENT_MIN_SPAN_SECONDS
        ),
        "persistent_single_character_max_span_seconds": (
            OCR_SINGLE_CHAR_PERSISTENT_MAX_SPAN_SECONDS
        ),
        "text_retention": "SHA-256 and character count only; recognized text is not retained",
        "engine_type": type(engine).__name__,
    }


def screen_video(
    *,
    engine: Any,
    ffmpeg: str,
    ffprobe: str,
    path: Path,
    raw_record: dict[str, Any],
    expected: dict[str, Any],
) -> dict[str, Any]:
    try:
        facts, probe = probe_quick(ffprobe, path, int(expected["num_frames"]))
        media_mismatch = (
            facts.width != int(expected["width"])
            or facts.height != int(expected["height"])
            or (
                probe["header_num_frames"] is not None
                and probe["header_num_frames"] != int(expected["num_frames"])
            )
        )
        requested = sampled_indices(facts.num_frames, facts.fps)
        detections: list[dict[str, Any]] = []
        sampled = decoded = 0
        for frame_index, frame_rgb in enumerate(
            NativeFrameDecoder(ffmpeg, path, facts)
        ):
            decoded += 1
            if frame_index not in requested:
                continue
            sampled += 1
            try:
                output = engine(
                    frame_rgb[:, :, ::-1],
                    use_cls=False,
                    text_score=OCR_RECORDED_SCORE_MIN,
                )
            except Exception as error:  # RapidOCR has backend-specific exceptions.
                raise OCRRuntimeError(type(error).__name__) from error
            if output is None or output.txts is None:
                continue
            if not (
                len(output.txts) == len(output.scores) == len(output.boxes)
            ):
                raise OCRRuntimeError("RapidOCR output lengths differ")
            for text, score, box in zip(output.txts, output.scores, output.boxes):
                score_value = float(score)
                if score_value < OCR_RECORDED_SCORE_MIN:
                    continue
                detections.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": round(frame_index / facts.fps, 6),
                        "text_sha256": text_hash(str(text)),
                        "alnum_length": normalized_alnum_length(str(text)),
                        "score": round(score_value, 6),
                        "box_xyxy_normalized": normalized_box(
                            box, facts.width, facts.height
                        ),
                    }
                )
        strong = [
            item
            for item in detections
            if item["alnum_length"] >= 2
            and item["score"] >= OCR_STRONG_SCORE_MIN
        ]
        persistent_single = single_character_corner_watermark_persists(detections)
        reasons: list[str] = []
        if media_mismatch:
            reasons.append("OFFICIAL_MEDIA_FACTS_MISMATCH")
        if strong or persistent_single:
            reasons.append("DETECTED_SOURCE_TEXT")
        return {
            "logical_member": raw_record["logical_member"],
            "video_id": expected["video_id"],
            "raw_sha256": raw_record["sha256"],
            "raw_backend": raw_record["backend"],
            "expected_media": {
                "width": int(expected["width"]),
                "height": int(expected["height"]),
                "num_frames": int(expected["num_frames"]),
            },
            "observed_media": probe,
            "decoded_frames": decoded,
            "sampled_frames": sampled,
            "recorded_detection_count": len(detections),
            "strong_detection_count": len(strong),
            "persistent_single_character_corner_watermark": persistent_single,
            "detections": detections,
            "reason_codes": reasons,
            "decision": "ELIGIBLE_NO_DETECTED_TEXT" if not reasons else "EXCLUDE",
        }
    except OCRRuntimeError:
        raise
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
        return {
            "logical_member": raw_record["logical_member"],
            "video_id": expected["video_id"],
            "raw_sha256": raw_record["sha256"],
            "raw_backend": raw_record["backend"],
            "reason_codes": ["SOURCE_MEDIA_DECODE_FAILURE"],
            "error_class": type(error).__name__,
            "decision": "EXCLUDE",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--limit-videos", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.limit_videos is not None and args.limit_videos <= 0:
        parser.error("--limit-videos must be positive")
    return args


def main() -> int:
    args = parse_args()
    generation_commit = resolve_clean_commit(REPOSITORY_ROOT)
    inventory = load_inventory(args.raw_inventory.resolve())
    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    if session.client("sts").get_caller_identity()["Account"] != EXPECTED_ACCOUNT:
        raise ValueError("AWS account differs from frozen Task 311 source")
    s3 = session.client(
        "s3",
        config=BotocoreConfig(
            signature_version="s3v4",
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = work_dir / "dataset"
    materialize_annotations(s3, inventory, dataset_root)
    expected = expected_media_by_member(dataset_root)

    try:
        from rapidocr import RapidOCR
    except ImportError as error:
        raise OCRRuntimeError("rapidocr is required for formal source screening") from error
    engine = RapidOCR(
        params={
            "Global.log_level": "error",
            "Det.limit_side_len": OCR_LIMIT_SIDE_LEN,
            "Det.limit_type": OCR_LIMIT_TYPE,
        }
    )
    binding = detector_binding(engine)
    screening_config = {
        "schema": "task311-source-text-screening-config/1",
        "generation_commit": generation_commit,
        "raw_inventory_sha256": inventory["inventory_sha256"],
        "detector": binding,
        "eligibility_policy": (
            "Exclude a complete video on any >=0.75 OCR result containing at least "
            "two alphanumeric characters, or a small >=0.90 one-character corner "
            "result repeated in at least three distinct frames across 1-5 seconds "
            "at normalized center distance <=0.03; also exclude any "
            "official media-fact mismatch or decode failure. Scene text can therefore "
            "be conservatively excluded when automation cannot prove it is physical."
        ),
    }
    config_sha256 = hashlib.sha256(canonical_bytes(screening_config)).hexdigest()

    video_records = sorted(
        inventory["videos"], key=lambda item: item["logical_member"]
    )
    if args.limit_videos is not None:
        video_records = video_records[: args.limit_videos]
    checkpoint_path = args.checkpoint.resolve()
    records_by_member = load_screening_checkpoint(
        checkpoint_path,
        generation_commit=generation_commit,
        raw_inventory_sha256=inventory["inventory_sha256"],
        screening_config_sha256=config_sha256,
        video_records=video_records,
        expected_by_member=expected,
    )
    if records_by_member:
        print(
            f"SOURCE_SCREEN_CHECKPOINT_RESUME_PASS\t"
            f"{len(records_by_member)}/{len(video_records)}",
            flush=True,
        )
    with CompositeRawReader(s3, inventory) as raw:
        for index, raw_record in enumerate(video_records, start=1):
            logical_member = raw_record["logical_member"]
            if logical_member in records_by_member:
                print(
                    f"SCREEN_SKIPPED_EXACT\t{index}/{len(video_records)}\t{logical_member}",
                    flush=True,
                )
                continue
            expected_record = expected.get(logical_member)
            if expected_record is None:
                raise ValueError(f"Missing official media facts: {logical_member}")
            descriptor, temporary_name = tempfile.mkstemp(
                prefix="task311-source-screen-", suffix=".mp4", dir=work_dir
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            temporary.unlink()
            try:
                raw.materialize_video(raw_record, temporary)
                record = screen_video(
                    engine=engine,
                    ffmpeg=args.ffmpeg,
                    ffprobe=args.ffprobe,
                    path=temporary,
                    raw_record=raw_record,
                    expected=expected_record,
                )
            finally:
                temporary.unlink(missing_ok=True)
            records_by_member[logical_member] = record
            records = [
                records_by_member[item["logical_member"]]
                for item in video_records
                if item["logical_member"] in records_by_member
            ]
            if index % 5 == 0 or index == len(video_records):
                write_json_atomic(
                    checkpoint_path,
                    seal_screening_checkpoint(
                        generation_commit=generation_commit,
                        raw_inventory_sha256=inventory["inventory_sha256"],
                        screening_config_sha256=config_sha256,
                        total_video_count=len(video_records),
                        records=records,
                    ),
                )
            print(
                f"{record['decision']}\t{index}/{len(video_records)}\t{logical_member}\t"
                f"{','.join(record['reason_codes']) or '-'}",
                flush=True,
            )

    ordered_records = [
        records_by_member[item["logical_member"]] for item in video_records
    ]
    final_checkpoint = load_screening_checkpoint(
        checkpoint_path,
        generation_commit=generation_commit,
        raw_inventory_sha256=inventory["inventory_sha256"],
        screening_config_sha256=config_sha256,
        video_records=video_records,
        expected_by_member=expected,
    )
    if len(final_checkpoint) != len(video_records):
        raise ValueError("Source-screening checkpoint is incomplete")
    checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    complete = args.limit_videos is None
    report: dict[str, Any] = {
        "schema": "task311-source-text-screening/1",
        "status": "PASS" if complete else "PARTIAL_TEST_ONLY",
        "generation_commit": generation_commit,
        "raw_inventory_sha256": inventory["inventory_sha256"],
        "screening_config": screening_config,
        "screening_config_sha256": config_sha256,
        "checkpoint_schema": SCREEN_CHECKPOINT_SCHEMA,
        "checkpoint_sha256": checkpoint_payload["checkpoint_sha256"],
        "video_count": len(ordered_records),
        "eligible_video_count": sum(
            item["decision"] == "ELIGIBLE_NO_DETECTED_TEXT"
            for item in ordered_records
        ),
        "excluded_video_count": sum(
            item["decision"] == "EXCLUDE" for item in ordered_records
        ),
        "decision_counts": dict(
            sorted(Counter(item["decision"] for item in ordered_records).items())
        ),
        "reason_counts": dict(
            sorted(
                Counter(
                    reason
                    for item in ordered_records
                    for reason in item["reason_codes"]
                ).items()
            )
        ),
        "records": ordered_records,
    }
    report["screening_sha256"] = hashlib.sha256(canonical_bytes(report)).hexdigest()
    write_json_same_or_fail(args.output.resolve(), report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "schema",
                    "status",
                    "video_count",
                    "eligible_video_count",
                    "excluded_video_count",
                    "decision_counts",
                    "reason_counts",
                    "screening_config_sha256",
                    "screening_sha256",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OCRRuntimeError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
