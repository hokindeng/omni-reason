from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import h5py

from core.base import TaskSample, validate_sample, write_sample
from .config import (DATASET, FPS, FRAME_COUNT, HEIGHT, INPUT_VIEW,
                     PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_PREFIX,
                     SOURCE_HEIGHT, SOURCE_RECORD, SOURCE_WIDTH, TARGET_VIEW,
                     TASK_ID, TASK_NAME, WIDTH)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inventory(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("source inventory SHA-256 mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    expected = list(range(len(rows)))
    if [row.get("ordinal") for row in rows] != expected:
        raise ValueError("candidate inventory ordinals are not continuous")
    for row in rows:
        if len(row.get("input_indices", [])) != FRAME_COUNT or len(row.get("target_indices", [])) != FRAME_COUNT:
            raise ValueError("candidate does not contain exactly 60 aligned source indices")
        for key in ("input_indices", "target_indices"):
            values = row[key]
            if values != sorted(values) or min(values) < 0:
                raise ValueError(f"invalid {key}")
    return rows


def _decode_selected(source: Path, indices: list[int]) -> bytes:
    first, last = indices[0], indices[-1]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1",
        "-fflags", "+bitexact", "-i", str(source),
        "-vf", f"trim=start_frame={first}:end_frame={last + 1}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-an", "pipe:1",
    ]
    decoded = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    frame_bytes = SOURCE_WIDTH * SOURCE_HEIGHT * 3
    count = last - first + 1
    if len(decoded) != count * frame_bytes:
        raise ValueError("source frame decode length mismatch")
    return b"".join(decoded[(index-first)*frame_bytes:(index-first+1)*frame_bytes] for index in indices)


def _encode_selected(source: Path, indices: list[int], destination: Path) -> None:
    frames = _decode_selected(source, indices)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-fflags", "+bitexact",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SOURCE_WIDTH}x{SOURCE_HEIGHT}",
        "-r", str(FPS), "-i", "pipe:0", "-frames:v", str(FRAME_COUNT),
        "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos", "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
        "-flags", "+bitexact",
        "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0",
        "-movflags", "+faststart", "-video_track_timescale", "90000", "-map_metadata", "-1",
        str(destination),
    ]
    subprocess.run(command, input=frames, check=True)


def generate(inventory_path: Path, inventory_sha256: str, h5_root: Path,
             output_root: Path, commit: str, num_samples: int | None = None,
             ordinals: list[int] | None = None) -> dict[str, Any]:
    candidates = load_inventory(inventory_path, inventory_sha256)
    chosen = ordinals if ordinals is not None else list(range(min(len(candidates), num_samples or len(candidates))))
    if len(chosen) != len(set(chosen)) or any(value < 0 or value >= len(candidates) for value in chosen):
        raise ValueError("candidate ordinals must be unique and in range")
    written = skipped = 0
    for ordinal in chosen:
        row = candidates[ordinal]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        existing = output_root / sample_id
        if existing.exists():
            validate_sample(existing, commit, sample_id)
            skipped += 1
            continue
        source_h5 = h5_root / row["member"].removeprefix("data/")
        if not source_h5.is_file() or source_h5.stat().st_size != row["h5_bytes"]:
            raise ValueError(f"missing or size-drifted HDF5: {source_h5}")
        if sha256_file(source_h5) != row["h5_sha256"]:
            raise ValueError(f"SHA-drifted HDF5: {source_h5}")
        with tempfile.TemporaryDirectory(prefix=f"task250-{ordinal:09d}-") as tmp_name:
            tmp = Path(tmp_name)
            with h5py.File(source_h5, "r") as handle:
                for view in (INPUT_VIEW, TARGET_VIEW):
                    (tmp / f"{view}.mp4").write_bytes(bytes(handle[view][()]))
            _encode_selected(tmp / f"{INPUT_VIEW}.mp4", row["input_indices"], tmp / "input_video.mp4")
            _encode_selected(tmp / f"{TARGET_VIEW}.mp4", row["target_indices"], tmp / "target_video.mp4")
            recording = Path(row["member"]).stem
            optional = {
                "recording": recording,
                "window_index": row["window_index"],
                "time_grid_start_unix": row["time_grid_start_unix"],
                "time_grid_end_unix": row["time_grid_end_unix"],
                "input_view": INPUT_VIEW,
                "target_view": TARGET_VIEW,
                "alignment": "nearest-source-frame-on-15fps-common-timestamp-grid",
                "input_source_frame_indices": row["input_indices"],
                "target_source_frame_indices": row["target_indices"],
                "source_inventory_sha256": inventory_sha256,
                "raw_data_zip_version_id": row["raw_data_zip_version_id"],
            }
            sample = TaskSample(
                sample_id=sample_id,
                input_video=tmp / "input_video.mp4",
                target_video=tmp / "target_video.mp4",
                prompt=PROMPT,
                task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                source={"dataset": f"{DATASET} ({SOURCE_RECORD})", "split": row["split"],
                        "sample_id": f"{recording}:window-{row['window_index']:04d}",
                        "uri": f"{RAW_PREFIX}/data.zip#/{row['member']}"},
                pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                optional=optional,
            )
            status, destination = write_sample(sample, output_root)
            validate_sample(destination, commit, sample_id)
            written += status == "written"
            skipped += status == "skipped"
    return {"candidate_count": len(candidates), "selected_count": len(chosen),
            "written": written, "skipped": skipped, "inventory_sha256": inventory_sha256}
