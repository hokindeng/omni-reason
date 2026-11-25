from __future__ import annotations

import bisect
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import (
    DATASET,
    FPS,
    FRAME_COUNT,
    INPUT_HEIGHT,
    INPUT_CAMERA,
    INPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_PREFIX,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    TARGET_CAMERA,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    TASK_ID,
    TASK_NAME,
    UPSTREAM_REVISION,
)
from .inventory import load_inventory, sha256_file
from .media_tools import ffmpeg_binary
from .sample_io import build_metadata, validate_sample, write_sample


class _VideoEncoder:
    def __init__(self, destination: Path, width: int, height: int) -> None:
        command = [
            ffmpeg_binary(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-fflags",
            "+bitexact",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-frames:v",
            str(FRAME_COUNT),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-flags",
            "+bitexact",
            "-g",
            str(FRAME_COUNT),
            "-keyint_min",
            str(FRAME_COUNT),
            "-sc_threshold",
            "0",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "90000",
            "-map_metadata",
            "-1",
            str(destination),
        ]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )

    def write(self, frame: np.ndarray) -> None:
        if self.process.stdin is None:
            raise RuntimeError("encoder stdin is closed")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        stderr = self.process.stderr.read() if self.process.stderr is not None else b""
        return_code = self.process.wait()
        if return_code:
            raise RuntimeError(
                f"ffmpeg failed with exit {return_code}: {stderr.decode('utf-8', 'replace')}"
            )


def _read_member(
    archive: zipfile.ZipFile, record: dict[str, Any], expected_shape: tuple[int, int]
) -> np.ndarray:
    info = archive.getinfo(record["member"])
    if info.file_size != record["bytes"] or f"{info.CRC:08x}" != record["crc32"]:
        raise ValueError(f"ZIP member size/CRC drift: {record['member']}")
    payload = archive.read(info)
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"ZIP member SHA-256 drift: {record['member']}")
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (expected_shape[1], expected_shape[0], 3):
        raise ValueError(f"unexpected PNG geometry: {record['member']}")
    return image


def _encode_sample(
    row: dict[str, Any], archives: dict[str, zipfile.ZipFile], temporary: Path
) -> tuple[Path, Path]:
    input_path = temporary / "input_video.mp4"
    target_path = temporary / "target_video.mp4"
    input_encoder = _VideoEncoder(input_path, INPUT_WIDTH, INPUT_HEIGHT)
    target_encoder = _VideoEncoder(target_path, TARGET_WIDTH, TARGET_HEIGHT)
    body_error: BaseException | None = None
    try:
        for frame in row["frames"]:
            input_frame = _read_member(
                archives[frame["sources"][INPUT_CAMERA]["archive"]],
                frame["sources"][INPUT_CAMERA],
                (SOURCE_WIDTH, SOURCE_HEIGHT),
            )
            target = _read_member(
                archives[frame["sources"][TARGET_CAMERA]["archive"]],
                frame["sources"][TARGET_CAMERA],
                (TARGET_WIDTH, TARGET_HEIGHT),
            )
            input_encoder.write(input_frame)
            target_encoder.write(target)
    except BaseException as exc:
        body_error = exc
    finally:
        close_errors = []
        for encoder in (input_encoder, target_encoder):
            try:
                encoder.close()
            except BaseException as exc:
                close_errors.append(exc)
        if body_error is not None:
            raise body_error
        if close_errors:
            raise close_errors[0]
    return input_path, target_path


def _v2_index(
    archive: zipfile.ZipFile, environment: str, difficulty: str, camera: str
) -> dict[tuple[str, int], zipfile.ZipInfo]:
    folder = f"image_lcam_{camera}"
    suffix = "_lcam_fish_image.png" if camera == "fish" else "_lcam_front.png"
    pattern = re.compile(
        rf"^{re.escape(environment)}/{re.escape(difficulty)}/"
        rf"(P\d+)/{folder}/(\d+){re.escape(suffix)}$"
    )
    result = {}
    for info in archive.infolist():
        match = pattern.fullmatch(info.filename)
        if match:
            key = (match.group(1), int(match.group(2)))
            if key in result:
                raise ValueError(f"duplicate ZIP member: {info.filename}")
            result[key] = info
    return result


def _read_v2_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    payload = archive.read(info)
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (expected_shape[1], expected_shape[0], 3):
        raise ValueError(f"unexpected PNG geometry: {info.filename}")
    return image


def _encode_v2_sample(
    trajectory: str,
    start_frame: int,
    front_archive: zipfile.ZipFile,
    fish_archive: zipfile.ZipFile,
    front_index: dict[tuple[str, int], zipfile.ZipInfo],
    fish_index: dict[tuple[str, int], zipfile.ZipInfo],
    temporary: Path,
) -> tuple[Path, Path]:
    input_path = temporary / "input_video.mp4"
    target_path = temporary / "target_video.mp4"
    input_encoder = _VideoEncoder(input_path, INPUT_WIDTH, INPUT_HEIGHT)
    target_encoder = _VideoEncoder(target_path, TARGET_WIDTH, TARGET_HEIGHT)
    body_error: BaseException | None = None
    try:
        for frame_id in range(start_frame, start_frame + FRAME_COUNT):
            key = (trajectory, frame_id)
            input_encoder.write(
                _read_v2_member(
                    front_archive, front_index[key], (SOURCE_WIDTH, SOURCE_HEIGHT)
                )
            )
            target_encoder.write(
                _read_v2_member(
                    fish_archive, fish_index[key], (TARGET_WIDTH, TARGET_HEIGHT)
                )
            )
    except BaseException as exc:
        body_error = exc
    finally:
        close_errors = []
        for encoder in (input_encoder, target_encoder):
            try:
                encoder.close()
            except BaseException as exc:
                close_errors.append(exc)
        if body_error is not None:
            raise body_error
        if close_errors:
            raise close_errors[0]
    return input_path, target_path


def _locate_v2_ordinal(
    inventory: dict[str, Any], ordinal: int
) -> tuple[dict[str, Any], dict[str, Any], int]:
    if ordinal < 0 or ordinal >= inventory["candidate_count"]:
        raise ValueError(f"candidate ordinal out of range: {ordinal}")
    pairs = inventory["archive_pairs"]
    pair_index = bisect.bisect_right(
        [pair["ordinal_start"] for pair in pairs], ordinal
    ) - 1
    pair = pairs[pair_index]
    trajectories = pair["trajectories"]
    trajectory_index = bisect.bisect_right(
        [row["ordinal_start"] for row in trajectories], ordinal
    ) - 1
    trajectory = trajectories[trajectory_index]
    window_index = ordinal - trajectory["ordinal_start"]
    if window_index >= trajectory["sample_count"]:
        raise AssertionError(f"unresolved candidate ordinal: {ordinal}")
    return pair, trajectory, window_index


def _load_raw_bindings(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "task373-raw-bindings/1":
        raise ValueError("unexpected Raw bindings schema")
    result = value.get("objects")
    if not isinstance(result, dict):
        raise ValueError("Raw bindings objects must be a mapping")
    for source_path, row in result.items():
        if not all(
            isinstance(row.get(key), str) and row[key]
            for key in ("key", "version_id")
        ):
            raise ValueError(f"incomplete Raw binding for {source_path}")
    return result


def _generate_v2(
    inventory: dict[str, Any],
    inventory_sha256: str,
    archive_root: Path,
    output_root: Path,
    commit: str,
    chosen: list[int],
    raw_bindings_path: Path | None,
    sample_callback: Callable[[Path], None] | None,
) -> dict[str, Any]:
    raw_bindings = _load_raw_bindings(raw_bindings_path)
    grouped: dict[int, list[tuple[int, dict[str, Any], int]]] = {}
    for ordinal in chosen:
        pair, trajectory, window_index = _locate_v2_ordinal(inventory, ordinal)
        grouped.setdefault(pair["pair_index"], []).append(
            (ordinal, trajectory, window_index)
        )

    written = skipped = 0
    for pair_index in sorted(grouped):
        pair = inventory["archive_pairs"][pair_index]
        archive_paths = {}
        for camera in ("front", "fish"):
            expected = pair[camera]
            path = archive_root / Path(expected["path"])
            if not path.is_file() or path.stat().st_size != expected["size"]:
                raise ValueError(f"missing or size-drifted archive: {path}")
            if sha256_file(path) != expected["sha256"]:
                raise ValueError(f"SHA-drifted archive: {path}")
            if expected["path"] not in raw_bindings:
                raise ValueError(f"Raw VersionId binding missing: {expected['path']}")
            archive_paths[camera] = path
        with zipfile.ZipFile(archive_paths["front"]) as front_archive, zipfile.ZipFile(
            archive_paths["fish"]
        ) as fish_archive:
            front_index = _v2_index(
                front_archive, pair["environment"], pair["difficulty"], "front"
            )
            fish_index = _v2_index(
                fish_archive, pair["environment"], pair["difficulty"], "fish"
            )
            if set(front_index) != set(fish_index):
                raise ValueError("front/fish local frame-set mismatch")
            for ordinal, trajectory, window_index in sorted(grouped[pair_index]):
                sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
                destination = output_root / sample_id
                if destination.exists():
                    validate_sample(destination, commit, sample_id)
                    skipped += 1
                    if sample_callback is not None:
                        sample_callback(destination)
                    continue
                start_frame = window_index
                end_frame = start_frame + FRAME_COUNT - 1
                with tempfile.TemporaryDirectory(
                    prefix=f"task373-{ordinal:09d}-"
                ) as tmp_name:
                    input_video, target_video = _encode_v2_sample(
                        trajectory["trajectory"],
                        start_frame,
                        front_archive,
                        fish_archive,
                        front_index,
                        fish_index,
                        Path(tmp_name),
                    )
                    binding_rows = {
                        camera: raw_bindings[pair[camera]["path"]]
                        for camera in ("front", "fish")
                    }
                    optional = {
                        "environment": pair["environment"],
                        "difficulty": pair["difficulty"],
                        "trajectory": trajectory["trajectory"],
                        "window_index": window_index,
                        "frame_ids": list(range(start_frame, end_frame + 1)),
                        "input_camera": "lcam_front",
                        "target_camera": "lcam_fish",
                        "target_camera_model": "TartanAir V2 standard Linear Spherical",
                        "upstream_revision": UPSTREAM_REVISION,
                        "source_inventory_sha256": inventory_sha256,
                        "raw_archive_versions": {
                            camera: binding_rows[camera]["version_id"]
                            for camera in ("front", "fish")
                        },
                        "raw_archive_sha256": {
                            camera: pair[camera]["sha256"]
                            for camera in ("front", "fish")
                        },
                    }
                    metadata = build_metadata(
                        sample_id=sample_id,
                        commit=commit,
                        task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                        source={
                            "dataset": DATASET,
                            "split": pair["difficulty"].removeprefix("Data_"),
                            "sample_id": (
                                f"{pair['environment']}/{pair['difficulty']}/"
                                f"{trajectory['trajectory']}:frames-"
                                f"{start_frame:06d}-{end_frame:06d}"
                            ),
                            "uri": (
                                f"{RAW_PREFIX}/{binding_rows['front']['key']}#"
                                f"{trajectory['trajectory']}/"
                                f"{start_frame:06d}-{end_frame:06d}"
                            ),
                        },
                        pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION},
                        optional=optional,
                    )
                    status = write_sample(
                        destination, input_video, target_video, metadata
                    )
                    written += status == "written"
                    skipped += status == "skipped"
                    if sample_callback is not None:
                        sample_callback(destination)
    return {
        "candidate_count": inventory["candidate_count"],
        "selected_count": len(chosen),
        "written": written,
        "skipped": skipped,
        "inventory_sha256": inventory_sha256,
    }


def generate(
    inventory_path: Path,
    inventory_sha256: str,
    archive_root: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    raw_bindings_path: Path | None = None,
    sample_callback: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    inventory = load_inventory(inventory_path, inventory_sha256)
    candidate_count = (
        inventory["candidate_count"]
        if inventory["schema"] == "task373-source-inventory/2"
        else len(inventory["samples"])
    )
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    chosen = (
        ordinals
        if ordinals is not None
        else list(
            range(
                min(
                    candidate_count,
                    num_samples if num_samples is not None else candidate_count,
                )
            )
        )
    )
    if len(chosen) != len(set(chosen)) or any(
        value < 0 or value >= candidate_count for value in chosen
    ):
        raise ValueError("candidate ordinals must be unique and in range")
    if inventory["schema"] == "task373-source-inventory/2":
        return _generate_v2(
            inventory,
            inventory_sha256,
            archive_root,
            output_root,
            commit,
            chosen,
            raw_bindings_path,
            sample_callback,
        )

    samples = inventory["samples"]

    required_cameras = (INPUT_CAMERA, TARGET_CAMERA)
    archive_names = {
        frame["sources"][camera]["archive"]
        for row in samples
        for frame in row["frames"]
        for camera in required_cameras
    }
    inventory_archives = {
        inventory["archives"][camera]["filename"]: inventory["archives"][camera]
        for camera in required_cameras
    }
    if set(inventory_archives) != archive_names:
        raise ValueError("inventory archive set does not match sample member references")
    archive_paths = {}
    for name in sorted(archive_names):
        path = archive_root / name
        expected = inventory_archives[name]
        if not path.is_file() or path.stat().st_size != expected["size"]:
            raise ValueError(f"missing or size-drifted archive: {path}")
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"SHA-drifted archive: {path}")
        archive_paths[name] = path
    archives = {name: zipfile.ZipFile(path) for name, path in archive_paths.items()}
    written = skipped = 0
    try:
        for ordinal in chosen:
            row = samples[ordinal]
            sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            destination = output_root / sample_id
            if destination.exists():
                validate_sample(destination, commit, sample_id)
                skipped += 1
                continue
            with tempfile.TemporaryDirectory(prefix=f"task373-{ordinal:09d}-") as tmp_name:
                input_video, target_video = _encode_sample(row, archives, Path(tmp_name))
                frame_ids = [frame["frame_id"] for frame in row["frames"]]
                optional = {
                    "environment": inventory["upstream"]["environment"],
                    "difficulty": inventory["upstream"]["difficulty"],
                    "trajectory": row["trajectory"],
                    "window_index": row["window_index"],
                    "frame_ids": frame_ids,
                    "input_camera": "lcam_front",
                    "target_camera": "lcam_fish",
                    "target_camera_model": "TartanAir V2 standard Linear Spherical",
                    "upstream_revision": UPSTREAM_REVISION,
                    "source_inventory_sha256": inventory_sha256,
                    "raw_manifest_sha256": inventory["raw_manifest_sha256"],
                    "raw_archive_versions": {
                        camera: inventory["archives"][camera]["version_id"]
                        for camera in sorted(required_cameras)
                    },
                }
                metadata = build_metadata(
                    sample_id=sample_id,
                    commit=commit,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={
                        "dataset": DATASET,
                        "split": "hard",
                        "sample_id": (
                            f"{row['trajectory']}:frames-"
                            f"{row['start_frame']:06d}-{row['end_frame']:06d}"
                        ),
                        "uri": (
                            f"{RAW_PREFIX}/manifest.json#"
                            f"{row['trajectory']}/{row['start_frame']:06d}-{row['end_frame']:06d}"
                        ),
                    },
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION},
                    optional=optional,
                )
                status = write_sample(destination, input_video, target_video, metadata)
                written += status == "written"
                skipped += status == "skipped"
    finally:
        for archive in archives.values():
            archive.close()
    return {
        "candidate_count": len(samples),
        "selected_count": len(chosen),
        "written": written,
        "skipped": skipped,
        "inventory_sha256": inventory_sha256,
    }
