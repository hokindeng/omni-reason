"""Task 352 deterministic Physion annotation pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import h5py
import imageio_ffmpeg
import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import (
    FALLING_BGR,
    FALLING_PERSISTENCE_FRAMES,
    HDF5_FPS,
    MAX_SUPPORT_TO_FALLING_GAP,
    MIN_WORLD_FRAME_DROP,
    MIN_WORLD_VERTICAL_VELOCITY,
    MIN_WORLD_WINDOW_DROP,
    NOT_FALLING_BGR,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SUPPORTED_BGR,
    SUPPORT_ABSENCE_FRAMES,
    SUPPORT_LOST_BGR,
    TARGET_OUTLINE_BGR,
    TASK_ID,
    TASK_NAME,
    sample_id,
)
from src.pipeline.source import load_inventory, stage_source


@dataclass(frozen=True)
class Annotation:
    source_id: str
    source_kind: str
    frame_count: int
    fps: float
    width: int
    height: int
    support_lost_frame: int | None
    falling_frame: int | None
    outcome_class: str
    target_id: int | None = None
    target_type: str | None = None
    did_fall_final: bool | None = None


def _scalar(group: h5py.Group, name: str):
    value = group[name][()]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _red_mask(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([12, 255, 255]))
    upper = cv2.inRange(hsv, np.array([168, 90, 70]), np.array([179, 255, 255]))
    mask = cv2.bitwise_or(lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return np.zeros(mask.shape, dtype=np.uint8)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == index, 255, 0).astype(np.uint8)


def derive_visual_proxy_annotation(path: Path) -> Annotation:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable MP4: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    centers: list[tuple[float, float] | None] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        mask = _red_mask(frame)
        moments = cv2.moments(mask)
        if moments["m00"] <= 0:
            centers.append(None)
        else:
            centers.append(
                (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
            )
    capture.release()
    if len(centers) < 10 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"invalid MP4 media: {path}")

    values = np.full((len(centers), 2), np.nan, dtype=np.float64)
    for index, center in enumerate(centers):
        if center is not None:
            values[index] = center
    for axis in range(2):
        valid = np.isfinite(values[:, axis])
        if np.count_nonzero(valid) < 5:
            raise ValueError(f"target is not trackable: {path}")
        indices = np.arange(len(values))
        values[~valid, axis] = np.interp(indices[~valid], indices[valid], values[valid, axis])
    smooth = np.stack(
        [
            np.median(values[max(0, index - 2) : min(len(values), index + 3)], axis=0)
            for index in range(len(values))
        ]
    )
    baseline = np.median(smooth[: min(20, len(smooth))], axis=0)
    displacement = np.linalg.norm(smooth - baseline, axis=1)
    fallen = bool(
        np.max(displacement) >= 24.0
        and np.median(displacement[-min(20, len(displacement)) :]) >= 12.0
    )
    falling_frame = None
    if fallen:
        eventual = np.flatnonzero(displacement >= 24.0)
        eventual_frame = int(eventual[0])
        for index in range(5, eventual_frame + 1):
            end = min(len(smooth) - 1, index + 8)
            if (
                np.linalg.norm(smooth[end] - smooth[index]) >= 4.0
                and np.count_nonzero(
                    np.linalg.norm(np.diff(smooth[index : end + 1], axis=0), axis=1)
                    >= 0.25
                )
                >= 5
            ):
                falling_frame = index
                break
        if falling_frame is None:
            falling_frame = max(1, eventual_frame - 1)
    support_lost_frame = None if falling_frame is None else max(0, falling_frame - 1)
    return Annotation(
        source_id=path.stem,
        source_kind="physion-test-core-visual-proxy",
        frame_count=len(centers),
        fps=fps,
        width=width,
        height=height,
        support_lost_frame=support_lost_frame,
        falling_frame=falling_frame,
        outcome_class="support-loss-and-falling" if fallen else "stable-supported-negative",
        did_fall_final=fallen,
    )


def derive_hdf5_annotation(path: Path) -> Annotation:
    with h5py.File(path, "r") as handle:
        static = handle["static"]
        frame_names = sorted(handle["frames"].keys())
        object_ids = [int(value) for value in static["object_ids"][()]]
        target_id = int(_scalar(static, "target_id"))
        zone_id = int(_scalar(static, "zone_id"))
        probe_id = int(_scalar(static, "probe_id"))
        target_index = object_ids.index(target_id)
        object_index = {object_id: index for index, object_id in enumerate(object_ids)}
        active_pairs: set[tuple[int, int]] = set()
        supported: list[bool] = []
        target_y: list[float] = []
        target_vy: list[float] = []
        did_fall: list[bool] = []
        for frame_name in frame_names:
            frame = handle["frames"][frame_name]
            for pair_values, raw_state in zip(
                frame["collisions/object_ids"][()],
                frame["collisions/states"][()],
            ):
                pair = tuple(sorted(int(value) for value in pair_values))
                if raw_state.decode("ascii").lower() == "exit":
                    active_pairs.discard(pair)
                else:
                    active_pairs.add(pair)
            positions = frame["objects/positions"][()]
            target_center_y = float(positions[target_index, 1])
            support_now = False
            for pair in active_pairs:
                if target_id not in pair:
                    continue
                other_id = pair[0] if pair[1] == target_id else pair[1]
                if other_id in {zone_id, probe_id} or other_id not in object_index:
                    continue
                if float(positions[object_index[other_id], 1]) < target_center_y:
                    support_now = True
                    break
            supported.append(support_now)
            target_y.append(target_center_y)
            target_vy.append(float(frame["objects/velocities"][target_index, 1]))
            did_fall.append(bool(frame["labels/did_fall"][()]))

        support_lost_frame = None
        for index in range(5, len(supported) - SUPPORT_ABSENCE_FRAMES):
            if any(supported[index - 5 : index]) and not any(
                supported[index : index + SUPPORT_ABSENCE_FRAMES]
            ):
                support_lost_frame = index
                break
        falling_frame = None
        start = support_lost_frame if support_lost_frame is not None else 1
        for index in range(max(1, start), len(target_y) - FALLING_PERSISTENCE_FRAMES):
            velocity = target_vy[index : index + FALLING_PERSISTENCE_FRAMES]
            positions = target_y[index : index + FALLING_PERSISTENCE_FRAMES + 1]
            steps = np.diff(positions)
            if (
                target_y[index] < target_y[index - 1] - MIN_WORLD_FRAME_DROP
                and all(value <= -MIN_WORLD_VERTICAL_VELOCITY for value in velocity)
                and np.count_nonzero(steps < -MIN_WORLD_FRAME_DROP)
                >= FALLING_PERSISTENCE_FRAMES - 1
                and positions[0] - positions[-1] >= MIN_WORLD_WINDOW_DROP
            ):
                falling_frame = index
                break
        positive = (
            support_lost_frame is not None
            and falling_frame is not None
            and 0 <= falling_frame - support_lost_frame <= MAX_SUPPORT_TO_FALLING_GAP
            and any(did_fall)
        )
        stable = (
            support_lost_frame is None
            and falling_frame is None
            and not any(did_fall)
        )
        first_image = cv2.imdecode(
            np.asarray(handle[f"frames/{frame_names[0]}/images/_img"][()], dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if first_image is None:
            raise ValueError(f"cannot decode HDF5 RGB: {path}")
        return Annotation(
            source_id=str(_scalar(static, "stimulus_name")),
            source_kind="physion-hdf5-collision-world-kinematics",
            frame_count=len(frame_names),
            fps=HDF5_FPS,
            width=int(first_image.shape[1]),
            height=int(first_image.shape[0]),
            support_lost_frame=support_lost_frame,
            falling_frame=falling_frame,
            outcome_class=(
                "support-loss-and-falling"
                if positive
                else "stable-supported-negative"
                if stable
                else "ambiguous-excluded"
            ),
            target_id=target_id,
            target_type=str(_scalar(static, "target_type")),
            did_fall_final=bool(any(did_fall)),
        )


def derive_annotation(path: Path) -> Annotation:
    if path.suffix.lower() in {".hdf5", ".h5"}:
        return derive_hdf5_annotation(path)
    if path.suffix.lower() == ".mp4":
        return derive_visual_proxy_annotation(path)
    raise ValueError(f"unsupported source: {path}")


def _hdf5_frames(path: Path) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    with h5py.File(path, "r") as handle:
        static = handle["static"]
        object_ids = [int(value) for value in static["object_ids"][()]]
        target_index = object_ids.index(int(_scalar(static, "target_id")))
        target_rgb = np.asarray(static["object_segmentation_colors"][target_index], dtype=np.int16)
        for frame_name in sorted(handle["frames"].keys()):
            frame = handle["frames"][frame_name]
            image = cv2.imdecode(
                np.asarray(frame["images/_img"][()], dtype=np.uint8), cv2.IMREAD_COLOR
            )
            identifier = cv2.imdecode(
                np.asarray(frame["images/_id"][()], dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None or identifier is None:
                raise ValueError(f"cannot decode frame {frame_name} from {path}")
            identifier_rgb = cv2.cvtColor(identifier, cv2.COLOR_BGR2RGB).astype(np.int16)
            distance = np.max(np.abs(identifier_rgb - target_rgb[None, None, :]), axis=2)
            yield image, np.where(distance <= 2, 255, 0).astype(np.uint8)


def _mp4_frames(path: Path) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame, _red_mask(frame)
    finally:
        capture.release()


def _source_frames(path: Path) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    return _hdf5_frames(path) if path.suffix.lower() in {".hdf5", ".h5"} else _mp4_frames(path)


def _outline(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = frame.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, TARGET_OUTLINE_BGR, 3, cv2.LINE_AA)
    cv2.putText(output, "TARGET", (16, output.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TARGET_OUTLINE_BGR, 2, cv2.LINE_AA)
    return output


def state_overlay_layout(width: int, height: int) -> dict[str, object]:
    """Return a stable, in-frame layout for both possible state labels."""
    if width < 160 or height < 120:
        raise ValueError(f"unsupported state-overlay geometry: {width}x{height}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    labels = ("SUPPORT: SUPPORT LOST", "MOTION: NOT FALLING")
    left = max(12, int(round(width * 0.047)))
    right = width - left
    available_width = right - left - 8
    maximum_scale = 0.82
    widest_at_maximum = max(
        cv2.getTextSize(label, font, maximum_scale, thickness)[0][0]
        for label in labels
    )
    font_scale = min(
        maximum_scale,
        maximum_scale * available_width / widest_at_maximum,
    )
    while max(
        cv2.getTextSize(label, font, font_scale, thickness)[0][0]
        for label in labels
    ) > available_width:
        font_scale -= 0.01
    if font_scale < 0.40:
        raise ValueError(f"state labels cannot fit legibly at {width}x{height}")
    text_height = max(
        cv2.getTextSize(label, font, font_scale, thickness)[0][1]
        for label in labels
    )
    baseline = max(
        cv2.getTextSize(label, font, font_scale, thickness)[1]
        for label in labels
    )
    top = max(8, int(round(height * 0.02)))
    first_y = top + text_height + 6
    second_y = first_y + text_height + max(8, int(round(text_height * 0.55)))
    bottom = second_y + baseline + 6
    if bottom >= height - 20:
        raise ValueError(f"state overlay is too tall for {width}x{height}")
    return {
        "font": font,
        "font_scale": font_scale,
        "thickness": thickness,
        "left": left,
        "right": right,
        "top": top,
        "first_y": first_y,
        "second_y": second_y,
        "bottom": bottom,
        "labels": labels,
    }


def _target_frame(
    frame: np.ndarray, mask: np.ndarray, index: int, annotation: Annotation
) -> np.ndarray:
    output = _outline(frame, mask)
    support_lost = (
        annotation.support_lost_frame is not None and index >= annotation.support_lost_frame
    )
    falling = annotation.falling_frame is not None and index >= annotation.falling_frame
    layout = state_overlay_layout(output.shape[1], output.shape[0])
    left = int(layout["left"])
    right = int(layout["right"])
    top = int(layout["top"])
    bottom = int(layout["bottom"])
    overlay = output.copy()
    cv2.rectangle(
        overlay,
        (left - 6, top - 4),
        (right + 4, bottom),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.68, output, 0.32, 0, output)
    support_text = "SUPPORT LOST" if support_lost else "SUPPORTED"
    motion_text = "FALLING" if falling else "NOT FALLING"
    cv2.putText(
        output,
        f"SUPPORT: {support_text}",
        (left, int(layout["first_y"])),
        int(layout["font"]),
        float(layout["font_scale"]),
        SUPPORT_LOST_BGR if support_lost else SUPPORTED_BGR,
        int(layout["thickness"]),
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"MOTION: {motion_text}",
        (left, int(layout["second_y"])),
        int(layout["font"]),
        float(layout["font_scale"]),
        FALLING_BGR if falling else NOT_FALLING_BGR,
        int(layout["thickness"]),
        cv2.LINE_AA,
    )
    if index in {annotation.support_lost_frame, annotation.falling_frame}:
        cv2.rectangle(
            output,
            (left - 6, top - 4),
            (right + 4, bottom),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    progress = int(round((output.shape[1] - 20) * index / max(1, annotation.frame_count - 1)))
    cv2.line(output, (10, output.shape[0] - 8), (output.shape[1] - 10, output.shape[0] - 8), (90, 90, 90), 4)
    cv2.circle(output, (10 + progress, output.shape[0] - 8), 5, FALLING_BGR if falling else SUPPORT_LOST_BGR if support_lost else SUPPORTED_BGR, -1, cv2.LINE_AA)
    return output


def _ffmpeg_process(path: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", f"{fps:.8f}", "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "1", "-map_metadata", "-1", "-movflags", "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def _probe(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"unreadable generated video: {path}")
        return {
            "file": path.name,
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(float(capture.get(cv2.CAP_PROP_FPS)), 6),
            "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_sample(
    source_path: Path,
    output_root: Path,
    row: dict[str, Any],
    pipeline_commit: str,
) -> tuple[str, str]:
    annotation = derive_annotation(source_path)
    sid = sample_id(row["candidate_index"])
    expected = (
        row["expected_outcome_class"],
        row["expected_support_lost_frame"],
        row["expected_falling_frame"],
    )
    actual = (
        annotation.outcome_class,
        annotation.support_lost_frame,
        annotation.falling_frame,
    )
    if actual != expected:
        raise ValueError(f"derived annotation does not match frozen risk matrix: {actual} != {expected}")
    destination = output_root / sid
    if destination.exists():
        expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        if {item.name for item in destination.iterdir()} != expected:
            raise FileExistsError(f"invalid existing sample; refusing overwrite: {destination}")
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=sid, expected_commit=pipeline_commit, require_1_2=True)
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"non-canonical prompt in existing sample: {destination}")
        return sid, "skipped_valid"

    temporary = output_root / f".{sid}.partial-{os.getpid()}"
    if temporary.exists():
        raise FileExistsError(f"partial collision: {temporary}")
    temporary.mkdir(parents=True)
    input_path = temporary / "input_video.mp4"
    target_path = temporary / "target_video.mp4"
    input_process = _ffmpeg_process(input_path, annotation.width, annotation.height, annotation.fps)
    target_process = _ffmpeg_process(target_path, annotation.width, annotation.height, annotation.fps)
    try:
        for index, (frame, mask) in enumerate(_source_frames(source_path)):
            input_frame = _outline(frame, mask)
            target_frame = _target_frame(frame, mask, index, annotation)
            assert input_process.stdin is not None and target_process.stdin is not None
            input_process.stdin.write(input_frame.tobytes())
            target_process.stdin.write(target_frame.tobytes())
        assert input_process.stdin is not None and target_process.stdin is not None
        input_process.stdin.close()
        target_process.stdin.close()
        if input_process.wait() != 0 or target_process.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")
        input_media = _probe(input_path)
        target_media = _probe(target_path)
        for media in (input_media, target_media):
            if (
                media["width"] != annotation.width
                or media["height"] != annotation.height
                or media["num_frames"] != annotation.frame_count
                or not math.isclose(media["fps"], annotation.fps, abs_tol=1e-3)
            ):
                raise ValueError(f"generated media mismatch: {media}")
        with (temporary / "prompt.txt").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            stream.write(PROMPT + "\n")
        source_digest = _sha256(source_path)
        if source_digest != row["sha256"]:
            raise ValueError("source SHA-256 changed during generation")
        optional = {
            "annotation_source": annotation.source_kind,
            "outcome_class": annotation.outcome_class,
            "support_lost_frame": annotation.support_lost_frame,
            "falling_frame": annotation.falling_frame,
            "source_sha256": source_digest,
            "source_s3_version_id": row["s3_version_id"],
            "source_s3_checksum_sha256": row["s3_checksum_sha256"],
            "raw_owner_task": row["raw_owner_task"],
            "upstream_member": row["upstream_member"],
            "target_id": annotation.target_id,
            "target_type": annotation.target_type,
            "did_fall_final": annotation.did_fall_final,
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sid,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": "Physion-NeurIPS-2021-Support", "split": row["split"], "sample_id": row["upstream_member"], "uri": row["s3_uri"]},
            "media": {"input": input_media, "target": target_media},
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": pipeline_commit},
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sid, expected_commit=pipeline_commit, require_1_2=True)
        with (temporary / "metadata.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            stream.write(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(destination)
        return sid, "generated"
    except Exception:
        for process in (input_process, target_process):
            if process.poll() is None:
                process.kill()
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def discover_sources(source_root: Path) -> list[Path]:
    paths = [
        path
        for path in source_root.iterdir()
        if path.is_file() and path.suffix.lower() in {".hdf5", ".h5", ".mp4"}
    ]
    return sorted(paths, key=lambda path: path.name)


def _repository_root() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=Path(__file__).resolve().parent,
    )
    return Path(result.stdout.strip())


def _commit(*, formal: bool, supplied: str | None) -> str:
    from core.base import resolve_clean_commit

    if formal:
        commit = resolve_clean_commit(_repository_root())
        if supplied is not None and supplied != commit:
            raise ValueError("--pipeline-commit does not match clean git HEAD")
        return commit
    if supplied is not None:
        if len(supplied) != 40 or any(character not in "0123456789abcdef" for character in supplied):
            raise ValueError("--pipeline-commit must be a lowercase 40-character SHA")
        return supplied
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=_repository_root(),
    )
    return result.stdout.strip()


def generate_dataset(
    *,
    manifest: Path,
    output_root: Path,
    num_samples: int,
    source_root: Path | None = None,
    cache_root: Path | None = None,
    formal: bool = False,
    pipeline_commit: str | None = None,
) -> dict[str, Any]:
    rows = load_inventory(manifest)
    if num_samples <= 0 or num_samples > len(rows):
        raise ValueError(f"--num-samples must be between 1 and {len(rows)}")
    commit = _commit(formal=formal, supplied=pipeline_commit)
    output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows[:num_samples]:
        source = stage_source(row, source_root=source_root, cache_root=cache_root)
        sid, status = generate_sample(source, output_root, row, commit)
        results.append({"sample_id": sid, "status": status, "source": row["relative_path"]})
    return {
        "schema": "task-352-generation-report/1",
        "pipeline_commit": commit,
        "requested_samples": num_samples,
        "results": results,
    }
