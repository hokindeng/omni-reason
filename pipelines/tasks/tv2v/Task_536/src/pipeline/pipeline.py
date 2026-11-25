"""Deterministic sparse-array ultrasound Validation generator."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from core.base import compute_sample_fingerprint, validate_metadata


TASK = {
    "id": "Task_536",
    "name": "ultrasound_sparse_array_video_reconstruction",
    "modality": "v2v",
}
PROMPT = (
    "Recover the full-aperture progressive-compounded ultrasound sequence from "
    "the sparse receive-channel acquisition while preserving anatomy, "
    "steering-angle order, and frame timing."
)
PIPELINE_VERSION = "0.3.0"
EXPECTED_SHAPE = (1, 87, 192, 2133)
WIDTH = 384
HEIGHT = 216
FPS = 10
SPARSE_CHANNEL_STEP = 4
BEAMFORM_WIDTH = 173
BEAMFORM_HEIGHT = 216
SPEED_OF_SOUND = 1540.0
ELEMENT_PITCH = 0.00023
SAMPLING_FREQUENCY = 20833333.333333332
DEPTH_MIN = 0.0002
DEPTH_MAX = 0.055
DYNAMIC_RANGE_DB = 60.0
SETTINGS_SHA256 = {
    "beamforming_settings.yaml": (
        "5c2b56ed9c8fc2aac10b68f94599eaf2853274eda588cd6c407fd40baed0f316"
    ),
    "sequence_verasonics_ge9ld_87pws.mat": (
        "f5f0ffac0944806c154f5d59c5cb635d85f31d63fb735f8015e94e9d404c2112"
    ),
    "steering_angles.npy": (
        "d8524cf54faea5f9cfd08b351286a10e55e7234064f40099d5cf210f4c39878b"
    ),
    "time_axis.npy": (
        "490c59141375effa5ac843b864ef163994006d52cb1fe165d0025271ccbceb06"
    ),
    "time_axis_per_angle.npy": (
        "bd9ea878c9a5f6cc2a8b9072d8ed35006cd31fb37fe114e090367bd5b9780b34"
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_path(source_root: Path, row: dict[str, Any]) -> Path:
    marker = "/subset/"
    raw_uri = row["raw_uri"]
    if marker not in raw_uri:
        raise ValueError(f"raw_uri is outside the canonical subset: {raw_uri}")
    relative = raw_uri.split(marker, 1)[1]
    path = source_root / relative
    if not path.is_file():
        raise FileNotFoundError(f"selected source is missing: {path}")
    return path


def _verify_source(path: Path, row: dict[str, Any]) -> None:
    expected_bytes = row["bytes"]
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"{row['acquisition_id']} byte count differs from selection manifest"
        )
    if _sha256(path) != row["sha256"]:
        raise ValueError(
            f"{row['acquisition_id']} SHA-256 differs from selection manifest"
        )


def _load_settings(settings_root: Path) -> tuple[np.ndarray, np.ndarray]:
    for name, expected_sha256 in SETTINGS_SHA256.items():
        path = settings_root / name
        if not path.is_file() or _sha256(path) != expected_sha256:
            raise ValueError(f"beamforming setting identity differs: {name}")
    angles = np.load(settings_root / "steering_angles.npy", allow_pickle=False)
    time_axis = np.load(settings_root / "time_axis.npy", allow_pickle=False)
    if angles.shape != (EXPECTED_SHAPE[1],):
        raise ValueError("steering-angle count differs from acquisition shape")
    if time_axis.shape != (EXPECTED_SHAPE[3],):
        raise ValueError("RF time-axis length differs from acquisition shape")
    if not np.all(np.diff(time_axis) > 0):
        raise ValueError("RF time axis must be strictly increasing")
    return angles.astype(np.float32), time_axis.astype(np.float32)


def _beamforming_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    channel_count = EXPECTED_SHAPE[2]
    elements = (
        np.arange(channel_count, dtype=np.float32)
        - (channel_count - 1) / 2.0
    ) * ELEMENT_PITCH
    x_grid = np.linspace(
        elements[0],
        elements[-1],
        BEAMFORM_WIDTH,
        dtype=np.float32,
    )
    z_grid = np.linspace(
        DEPTH_MIN,
        DEPTH_MAX,
        BEAMFORM_HEIGHT,
        dtype=np.float32,
    )
    x_mesh, z_mesh = np.meshgrid(x_grid, z_grid)
    receive_time = np.sqrt(
        (x_mesh[None, :, :] - elements[:, None, None]) ** 2
        + z_mesh[None, :, :] ** 2
    ) / SPEED_OF_SOUND
    return (
        x_mesh,
        z_mesh,
        receive_time.astype(np.float32),
        np.arange(channel_count)[:, None, None],
    )


def _bmode(rf_image: np.ndarray) -> np.ndarray:
    depth = rf_image.shape[0]
    hilbert_filter = np.zeros(depth, dtype=np.float32)
    hilbert_filter[0] = 1.0
    hilbert_filter[1 : (depth + 1) // 2] = 2.0
    if depth % 2 == 0:
        hilbert_filter[depth // 2] = 1.0
    analytic = np.fft.ifft(
        np.fft.fft(rf_image, axis=0) * hilbert_filter[:, None],
        axis=0,
    )
    envelope = np.abs(analytic)
    peak = float(envelope.max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("beamformed image has no finite positive envelope")
    decibels = 20.0 * np.log10(envelope / peak + 1e-12)
    return np.clip(
        (decibels + DYNAMIC_RANGE_DB) / DYNAMIC_RANGE_DB * 255.0,
        0,
        255,
    ).astype(np.uint8)


def _video_canvas(image: np.ndarray) -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    left = (WIDTH - BEAMFORM_WIDTH) // 2
    canvas[:, left : left + BEAMFORM_WIDTH] = image
    return canvas


def _beamform_frames(
    data: np.ndarray,
    *,
    angles: np.ndarray,
    time_axis: np.ndarray,
    geometry: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x_mesh, z_mesh, receive_time, channel_index = geometry
    cumulative_full = np.zeros(
        (BEAMFORM_HEIGHT, BEAMFORM_WIDTH),
        dtype=np.float32,
    )
    cumulative_sparse = np.zeros_like(cumulative_full)
    input_frames = []
    target_frames = []
    for angle_index, angle in enumerate(angles):
        transmit_time = (
            x_mesh * np.sin(angle) + z_mesh * np.cos(angle)
        ) / SPEED_OF_SOUND
        sample_position = (
            receive_time
            + transmit_time[None, :, :]
            - time_axis[0]
        ) * SAMPLING_FREQUENCY
        valid = (
            (sample_position >= 0)
            & (sample_position <= EXPECTED_SHAPE[3] - 1)
        )
        low = np.clip(
            sample_position.astype(np.int32),
            0,
            EXPECTED_SHAPE[3] - 2,
        )
        weight = sample_position - low
        signal = data[0, angle_index]
        delayed = (
            (1.0 - weight) * signal[channel_index, low]
            + weight * signal[channel_index, low + 1]
        )
        delayed *= valid
        cumulative_full += delayed.mean(axis=0)
        cumulative_sparse += delayed[::SPARSE_CHANNEL_STEP].mean(axis=0)
        input_frames.append(_video_canvas(_bmode(cumulative_sparse)))
        target_frames.append(_video_canvas(_bmode(cumulative_full)))
    return input_frames, target_frames


def _write_video(frames: Iterable[np.ndarray], path: Path) -> None:
    payload = b"".join(frame.tobytes() for frame in frames)
    command = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-vf",
        "format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(path),
    ]
    result = subprocess.run(command, input=payload, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))


def _probe_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    observed = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if observed != {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": float(FPS),
        "num_frames": EXPECTED_SHAPE[1],
    }:
        raise ValueError(f"{path} does not match the canonical media profile")
    result = subprocess.run(
        [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    expected_bytes = WIDTH * HEIGHT * EXPECTED_SHAPE[1]
    if len(result.stdout) != expected_bytes:
        raise ValueError(f"{path} did not decode to the expected frame payload")
    return observed


def _metadata(
    *,
    sample_id: str,
    row: dict[str, Any],
    pipeline_commit: str,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": TASK,
        "source": {
            "dataset": "EPFL Ultrafast Ultrasound Datasets",
            "split": row["split"],
            "sample_id": row["acquisition_id"],
            "uri": row["raw_uri"],
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "num_frames": EXPECTED_SHAPE[1],
            },
            "target": {
                "file": "target_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "num_frames": EXPECTED_SHAPE[1],
            },
        },
        "pipeline": {
            "name": TASK["name"],
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "archive": row["archive"],
            "archive_member": row["member"],
            "body_region": Path(row["member"]).parent.name,
            "raw_bytes": row["bytes"],
            "raw_sha256": row["sha256"],
            "volunteer_id": row["volunteer_id"],
            "receive_channel_mask": "every_4th",
            "window_frames": EXPECTED_SHAPE[1],
            "reconstruction": "progressive_cpwc_delay_and_sum",
            "dynamic_range_db": DYNAMIC_RANGE_DB,
            "depth_range_m": [DEPTH_MIN, DEPTH_MAX],
            "settings_uri": (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_536_ultrasound_sparse_array_video_reconstruction_data-pipeline/"
                "settings.zip"
            ),
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_sample(
    directory: Path,
    *,
    expected_metadata: dict[str, Any],
    pipeline_commit: str,
) -> None:
    expected_names = {
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
    }
    if {item.name for item in directory.iterdir()} != expected_names:
        raise ValueError(f"{directory} does not contain exactly four canonical files")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_metadata["sample_id"],
        expected_commit=pipeline_commit,
        require_1_2=True,
    )
    if metadata != expected_metadata:
        raise ValueError(f"{directory} metadata differs from the selected source")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"{directory} prompt differs from the task contract")
    _probe_video(directory / "input_video.mp4")
    _probe_video(directory / "target_video.mp4")


def _generate_one(
    *,
    source_path: Path,
    output_root: Path,
    sample_id: str,
    row: dict[str, Any],
    pipeline_commit: str,
    angles: np.ndarray,
    time_axis: np.ndarray,
    geometry: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> str:
    destination = output_root / sample_id
    metadata = _metadata(
        sample_id=sample_id,
        row=row,
        pipeline_commit=pipeline_commit,
    )
    _verify_source(source_path, row)
    if destination.exists():
        _validate_sample(
            destination,
            expected_metadata=metadata,
            pipeline_commit=pipeline_commit,
        )
        return "skipped"

    temporary = output_root / f".{sample_id}.tmp-{uuid.uuid4().hex}"
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        with np.load(source_path, allow_pickle=False) as archive:
            if set(archive.files) != {"data", "body_region", "volunteer_id"}:
                raise ValueError(f"{row['acquisition_id']} has unexpected NPZ keys")
            data = archive["data"]
            if data.shape != EXPECTED_SHAPE or not np.isfinite(data).all():
                raise ValueError(f"{row['acquisition_id']} has invalid data")
            if archive["volunteer_id"].shape != () or int(
                archive["volunteer_id"].item()
            ) != row["volunteer_id"]:
                raise ValueError(
                    f"{row['acquisition_id']} volunteer_id differs from manifest"
                )
            body_region = str(archive["body_region"].item()).lower()
            expected_body_region = Path(row["member"]).parent.name.lower()
            if (
                archive["body_region"].shape != ()
                or body_region != expected_body_region
            ):
                raise ValueError(f"{row['acquisition_id']} has invalid body_region")
            input_frames, target_frames = _beamform_frames(
                data,
                angles=angles,
                time_axis=time_axis,
                geometry=geometry,
            )
            _write_video(input_frames, temporary / "input_video.mp4")
            _write_video(target_frames, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _validate_sample(
            temporary,
            expected_metadata=metadata,
            pipeline_commit=pipeline_commit,
        )
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return "generated"


def generate(
    source_root: Path,
    output_root: Path,
    pipeline_commit: str,
    *,
    settings_root: Path,
    num_samples: int | None = None,
) -> dict[str, Any]:
    manifest_path = source_root / "selection_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("task_id") != TASK["id"]:
        raise ValueError("selection manifest task_id does not match Task_536")
    selection = manifest.get("selection")
    if not isinstance(selection, list) or not selection:
        raise ValueError("selection manifest has no candidates")
    acquisition_ids = [row["acquisition_id"] for row in selection]
    raw_uris = [row["raw_uri"] for row in selection]
    if len(set(acquisition_ids)) != len(selection) or len(set(raw_uris)) != len(selection):
        raise ValueError("selection manifest contains duplicate source identities")
    if num_samples is None:
        num_samples = len(selection)
    if not 1 <= num_samples <= len(selection):
        raise ValueError(f"num_samples must be in [1, {len(selection)}]")

    angles, time_axis = _load_settings(settings_root)
    geometry = _beamforming_geometry()
    output_root.mkdir(parents=True, exist_ok=True)
    samples = []
    counts = {"generated": 0, "skipped": 0}
    for index, row in enumerate(selection[:num_samples]):
        sample_id = (
            "Task_536_ultrasound_sparse_array_video_reconstruction_"
            f"{index:09d}"
        )
        status = _generate_one(
            source_path=_source_path(source_root, row),
            output_root=output_root,
            sample_id=sample_id,
            row=row,
            pipeline_commit=pipeline_commit,
            angles=angles,
            time_axis=time_axis,
            geometry=geometry,
        )
        counts[status] += 1
        samples.append(
            {
                "sample_id": sample_id,
                "source_sample_id": row["acquisition_id"],
                "status": status,
            }
        )
    return {
        "candidate_count": len(selection),
        "selected_count": num_samples,
        **counts,
        "samples": samples,
    }
