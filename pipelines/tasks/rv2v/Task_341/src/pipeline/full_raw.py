"""Scale-only DROID Raw adapter for Task 341 Full generation.

This module preserves the reviewed v4 Prompt, renderer, causal timestamp rule,
and fixed absolute-error thresholds.  It only replaces the eight-example TFDS
loader with immutable public Raw objects so the complete success pool can be
processed recoverably.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np

from core.sample import write_sample
from . import generator, render


BUCKET = "gresearch"
INVENTORY_SCHEMA = "rv2v-task341-droid-raw-success-candidates/1"
PIPELINE_VERSION = "1.4.0-full-raw-scale-adapter"
SOURCE_DATASET = "DROID droid_raw/1.0.1 successful trajectories"
SOURCE_SPLIT = "raw-success-paired-candidate-census"


class EpisodeRejected(ValueError):
    """A deterministic source-eligibility rejection, safe to count and resume."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def iter_candidates(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if header.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError("candidate inventory schema differs")
        observed = 0
        for expected_index, line in enumerate(handle):
            candidate = json.loads(line)
            if candidate.get("candidate_index") != expected_index:
                raise ValueError("candidate inventory ordering/index differs")
            observed += 1
            yield candidate
        if observed != header.get("candidate_count"):
            raise ValueError("candidate inventory count differs from header")


def _download_url(item: dict[str, Any]) -> str:
    name = urllib.parse.quote(item["name"], safe="")
    query = urllib.parse.urlencode({"alt": "media", "generation": item["generation"]})
    return f"https://storage.googleapis.com/download/storage/v1/b/{BUCKET}/o/{name}?{query}"


def download_exact(item: dict[str, Any], destination: Path) -> Path:
    """Download a frozen GCS generation and verify its public object identity."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        payload = destination.read_bytes()
        md5 = base64.b64encode(hashlib.md5(payload).digest()).decode()
        if len(payload) == item["bytes"] and md5 == item["md5_base64"]:
            return destination
        raise ValueError(f"cached source identity differs: {destination}")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    request = urllib.request.Request(_download_url(item), headers={"User-Agent": "task341-full/1"})
    last_error: Exception | None = None
    for attempt in range(8):
        digest = hashlib.md5()
        size = 0
        try:
            with urllib.request.urlopen(request, timeout=300) as response, temporary.open("xb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    size += len(block)
                output.flush()
                os.fsync(output.fileno())
            observed_md5 = base64.b64encode(digest.digest()).decode()
            if size != item["bytes"] or observed_md5 != item["md5_base64"]:
                raise ValueError(f"downloaded source identity differs: {item['name']}")
            os.rename(temporary, destination)
            return destination
        except (OSError, urllib.error.URLError) as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt == 7:
                break
            time.sleep(min(2 ** attempt, 20))
        finally:
            temporary.unlink(missing_ok=True)
    raise RuntimeError(f"source download failed after retries: {item['name']}") from last_error


def resolve_source(candidate: dict[str, Any], cache_root: Path) -> dict[str, Any]:
    cache = cache_root / f"candidate-{candidate['candidate_index']:09d}"
    metadata_candidates = candidate.get("metadata_candidates", [])
    h5_candidates = candidate.get("trajectory_h5_candidates", [])
    if len(metadata_candidates) != 1:
        raise EpisodeRejected("metadata_count_not_one", str(len(metadata_candidates)))
    if len(h5_candidates) != 1:
        raise EpisodeRejected("trajectory_h5_count_not_one", str(len(h5_candidates)))
    metadata_path = download_exact(metadata_candidates[0], cache / "metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("success") is not True:
        raise EpisodeRejected("metadata_not_success", "metadata.success is not true")
    if metadata.get("lab") != candidate["lab"]:
        raise EpisodeRejected("metadata_lab_mismatch", "metadata lab differs from object prefix")
    camera_serial = str(metadata.get("ext2_cam_serial", ""))
    if not camera_serial:
        raise EpisodeRejected("missing_ext2_camera_serial", "metadata has no ext2_cam_serial")
    expected_suffix = f"/recordings/MP4/{camera_serial}.mp4"
    matches = [
        value for value in candidate["plain_mp4_candidates"]
        if value["name"] == candidate["episode_root"] + expected_suffix
    ]
    if len(matches) != 1:
        raise EpisodeRejected(
            "ext2_mp4_count_not_one", f"expected one {expected_suffix}, observed {len(matches)}"
        )
    h5_path = download_exact(h5_candidates[0], cache / "trajectory.h5")
    return {
        "metadata": metadata,
        "metadata_path": metadata_path,
        "h5_path": h5_path,
        "mp4_object": matches[0],
        "mp4_path": cache / "exterior2.mp4",
        "camera_serial": camera_serial,
    }


def _finite(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise EpisodeRejected("non_finite_signal", name)


def load_aligned_signals(h5_path: Path, camera_serial: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    try:
        with h5py.File(h5_path, "r") as handle:
            command_joint = np.asarray(handle["action/joint_position"], dtype=float)
            command_gripper = np.asarray(handle["action/gripper_position"], dtype=float).reshape(-1, 1)
            measured_joint = np.asarray(handle["observation/robot_state/joint_positions"], dtype=float)
            measured_gripper = np.asarray(
                handle["observation/robot_state/gripper_position"], dtype=float
            ).reshape(-1, 1)
            command_time = np.asarray(
                handle["observation/timestamp/control/control_start"], dtype=np.int64
            )
            measured_time = np.asarray(
                handle["observation/timestamp/robot_state/read_end"], dtype=np.int64
            )
            camera_time = np.asarray(
                handle[f"observation/timestamp/cameras/{camera_serial}_estimated_capture"],
                dtype=np.int64,
            )
    except (KeyError, OSError, ValueError) as error:
        raise EpisodeRejected("invalid_h5", str(error)) from error
    arrays = {
        "command_joint": command_joint,
        "command_gripper": command_gripper,
        "measured_joint": measured_joint,
        "measured_gripper": measured_gripper,
        "command_time": command_time,
        "measured_time": measured_time,
        "camera_time": camera_time,
    }
    lengths = {name: len(value) for name, value in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise EpisodeRejected("array_length_mismatch", json.dumps(lengths, sort_keys=True))
    if command_joint.ndim != 2 or command_joint.shape[1] != 7 \
            or measured_joint.ndim != 2 or measured_joint.shape[1] != 7:
        raise EpisodeRejected("invalid_joint_shape", f"{command_joint.shape}/{measured_joint.shape}")
    for name, value in arrays.items():
        _finite(name, value)
    for name, value in (("control_start", command_time), ("read_end", measured_time),
                        ("camera_capture", camera_time)):
        if np.any(np.diff(value) < 0):
            raise EpisodeRejected("non_monotonic_timestamp", name)

    command_index = np.searchsorted(command_time, camera_time, side="right") - 1
    measured_index = np.searchsorted(measured_time, camera_time, side="right") - 1
    valid = (command_index >= 0) & (measured_index >= 0)
    rgb_index = np.arange(len(camera_time), dtype=int)[valid]
    command_index = command_index[valid]
    measured_index = measured_index[valid]
    aligned_camera = camera_time[valid]
    if len(rgb_index) < render.FRAME_COUNT:
        raise EpisodeRejected("fewer_than_90_causal_frames", str(len(rgb_index)))

    command_all = np.concatenate((command_joint, command_gripper), axis=1)
    measured_all = np.concatenate((measured_joint, measured_gripper), axis=1)
    command = command_all[command_index]
    measured = measured_all[measured_index]
    signed_error = command - measured
    absolute_error = np.abs(signed_error)
    displayed_magnitude = np.round(absolute_error, 3)
    severity = render.classify_magnitude(displayed_magnitude)
    command_lag = aligned_camera - command_time[command_index]
    measured_lag = aligned_camera - measured_time[measured_index]
    if np.any(command_lag < 0) or np.any(measured_lag < 0):
        raise EpisodeRejected("future_information", "negative causal lag")
    signals = {
        "command": command,
        "measured": measured,
        "signed_error": signed_error,
        "absolute_error": absolute_error,
        "displayed_magnitude": displayed_magnitude,
        "channel_severity": severity,
        "rgb_step_index": rgb_index,
        "command_step_index": command_index,
        "measured_step_index": measured_index,
        "camera_after_command_ms": command_lag,
        "camera_after_measurement_ms": measured_lag,
    }
    return signals, {
        "raw_h5_steps": len(camera_time),
        "causally_aligned_frames": len(rgb_index),
        "camera_after_command_ms": generator.percentile_summary(command_lag),
        "camera_after_measurement_ms": generator.percentile_summary(measured_lag),
    }


def select_episode_window(signals: dict[str, np.ndarray]) -> tuple[int, dict[str, Any]]:
    start, counts = generator.select_window(signals)
    selected = slice(start, start + render.FRAME_COUNT)
    magnitudes = signals["displayed_magnitude"][selected]
    severities = signals["channel_severity"][selected]
    ranges: dict[str, dict[str, float | int]] = {}
    for color_index, color_name in enumerate(("SMALL", "MEDIUM", "LARGE")):
        values = magnitudes[severities == color_index]
        if not values.size:
            raise EpisodeRejected("selected_window_missing_magnitude_class", color_name)
        ranges[color_name] = {
            "min": float(values.min()), "max": float(values.max()), "count": int(values.size)
        }
    monotonic = (
        ranges["SMALL"]["max"] <= ranges["MEDIUM"]["min"]
        and ranges["MEDIUM"]["max"] <= ranges["LARGE"]["min"]
    )
    if not monotonic:
        raise EpisodeRejected("magnitude_color_not_monotonic", json.dumps(ranges, sort_keys=True))
    return start, {"panel_counts": counts, "ranges": ranges, "monotonic": True}


def decode_selected_frames(mp4_path: Path, indexes: np.ndarray) -> list[np.ndarray]:
    if len(indexes) != render.FRAME_COUNT or np.any(np.diff(indexes) <= 0):
        raise EpisodeRejected("invalid_rgb_frame_indexes", indexes.tolist().__repr__())
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames", "-of", "json", str(mp4_path),
    ], text=True))
    streams = probe.get("streams", [])
    if len(streams) != 1:
        raise EpisodeRejected("invalid_ext2_mp4", "video stream count is not one")
    source_width, source_height = int(streams[0]["width"]), int(streams[0]["height"])
    if source_width < 1 or source_height < 1:
        raise EpisodeRejected("invalid_ext2_mp4", "non-positive dimensions")
    declared_frames = streams[0].get("nb_frames")
    if declared_frames not in (None, "N/A") and int(declared_frames) <= int(indexes[-1]):
        raise EpisodeRejected("mp4_shorter_than_selected_window", str(declared_frames))
    first, last = int(indexes[0]), int(indexes[-1])
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(mp4_path),
        "-vf", f"select=between(n\\,{first}\\,{last}),scale=320:180", "-vsync", "0",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    completed = subprocess.run(command, check=True, capture_output=True)
    width, height = 320, 180
    frame_bytes = width * height * 3
    if len(completed.stdout) % frame_bytes:
        raise EpisodeRejected("invalid_decoded_rgb_bytes", str(len(completed.stdout)))
    decoded = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(-1, height, width, 3)
    relative = indexes - first
    if int(relative[-1]) >= len(decoded):
        raise EpisodeRejected("mp4_decode_short", f"decoded {len(decoded)} through relative {relative[-1]}")
    return [decoded[int(index)].copy() for index in relative]


def render_media(
    destination: Path,
    frames: list[np.ndarray],
    signals: dict[str, np.ndarray],
    bounds: np.ndarray,
    style_cache: Path | None = None,
) -> dict[str, Any]:
    dynamic_paths = (
        destination / "input_video.mp4",
        destination / "target_video.mp4",
        destination / "reference" / "01_synchronized_telemetry.mp4",
    )
    style_path = destination / "reference" / "02_annotation_style.mp4"
    processes = [render.encoder(path) for path in dynamic_paths]
    source_hashes: list[str] = []
    input_chart_colors: list[int] = []
    bottom_mae: list[float] = []
    try:
        for output_index, source in enumerate(frames):
            input_frame = render.compose_frame(source, output_index, signals, bounds, target=False)
            target_frame = render.compose_frame(source, output_index, signals, bounds, target=True)
            reference_frame = render.compose_telemetry_reference_frame(output_index, signals, bounds)
            source_hashes.append(hashlib.sha256(source.tobytes()).hexdigest())
            chart_band = input_frame[:render.CHART_HEIGHT]
            input_chart_colors.append(
                1 if np.all(chart_band == chart_band[0, 0])
                else len(np.unique(chart_band.reshape(-1, 3), axis=0))
            )
            bottom_mae.append(float(np.abs(
                input_frame[render.CHART_HEIGHT:].astype(np.int16)
                - target_frame[render.CHART_HEIGHT:].astype(np.int16)
            ).mean()))
            for process, frame in zip(
                processes, (input_frame, target_frame, reference_frame)
            ):
                if process.stdin is None:
                    raise RuntimeError("ffmpeg stdin unavailable")
                process.stdin.write(frame.tobytes())
    finally:
        for process in processes:
            if process.stdin:
                process.stdin.close()
        codes = [process.wait() for process in processes]
    if any(codes):
        raise RuntimeError(f"ffmpeg failed with exit codes {codes}")
    if style_cache is None:
        build_style_reference(style_path)
    else:
        if not style_cache.is_file() or style_cache.stat().st_size <= 0:
            raise ValueError("shared style Reference cache is missing")
        shutil.copyfile(style_cache, style_path)
    return {
        "source_unique_frames": len(set(source_hashes)),
        "raw_bottom_rgb_mae_input_vs_target": max(bottom_mae),
        "raw_input_chart_band_max_unique_colors": max(input_chart_colors),
        "model_visible_telemetry_reference": True,
        "telemetry_reference_frame_alignment": "one_to_one_with_input_and_target",
    }


def build_style_reference(path: Path) -> None:
    """Create the sample-independent reviewed v4 style video once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    process = render.encoder(path)
    try:
        if process.stdin is None:
            raise RuntimeError("ffmpeg stdin unavailable")
        for output_index in range(render.FRAME_COUNT):
            process.stdin.write(render.compose_reference_frame(output_index).tobytes())
    finally:
        if process.stdin:
            process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError(f"style Reference ffmpeg failed with exit code {code}")


def generate_candidate(
    candidate: dict[str, Any], cache_root: Path, output_root: Path,
    task_root: Path, commit: str, style_cache: Path | None = None,
) -> tuple[str, Path, dict[str, Any]]:
    source = resolve_source(candidate, cache_root)
    signals, alignment_audit = load_aligned_signals(source["h5_path"], source["camera_serial"])
    command_start, magnitude_audit = select_episode_window(signals)
    selected = slice(command_start, command_start + render.FRAME_COUNT)
    selected_rgb = signals["rgb_step_index"][selected]
    download_exact(source["mp4_object"], source["mp4_path"])
    frames = decode_selected_frames(source["mp4_path"], selected_rgb)
    render.COMMAND_START = command_start
    render.EPISODE_ID = source["metadata"]["uuid"]
    bounds = render.make_bounds(signals["command"][selected], signals["measured"][selected])
    prompt = (task_root / "prompt_v4.txt").read_text(encoding="utf-8")
    spec_sha256 = generator.sha256_file(task_root / "annotation_spec_v4.json")
    render_audit: dict[str, Any] = {}
    source_objects = [
        candidate["metadata_candidates"][0],
        candidate["trajectory_h5_candidates"][0],
        source["mp4_object"],
    ]
    sample_id = f"{generator.TASK_PREFIX}_{candidate['candidate_index'] + 1:09d}"
    identity = {
        "sample_id": sample_id,
        "source": {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": source["metadata"]["uuid"],
            "uri": f"generator://gcs/{BUCKET}/{candidate['episode_root']}",
        },
        "pipeline": {
            "name": generator.PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "candidate_index": candidate["candidate_index"],
            "lab": candidate["lab"],
            "language_instruction": source["metadata"].get("current_task", ""),
            "annotation_spec_sha256": spec_sha256,
            "annotation_spec_version": "4.0",
            "prompt_sha256": hashlib.sha256((prompt.rstrip() + "\n").encode()).hexdigest(),
            "prompt_version": "4.0",
            "reference_role": "same_sample_synchronized_telemetry_plus_independent_synthetic_style",
            "reference_roles": {
                "reference/01_synchronized_telemetry.mp4": "same_sample_time_aligned_command_and_measured_data",
                "reference/02_annotation_style.mp4": "synthetic_presentation_grammar_and_fixed_thresholds_only",
            },
            "input_role": "rgb_only_no_command_or_measured_charts",
            "camera_stream": "exterior2_raw_mp4",
            "camera_serial": source["camera_serial"],
            "rgb_steps_zero_based_half_open": [int(selected_rgb[0]), int(selected_rgb[-1]) + 1],
            "command_step_indices": signals["command_step_index"][selected].tolist(),
            "measured_step_indices": signals["measured_step_index"][selected].tolist(),
            "alignment_rule": (
                "for each exterior2 camera estimated_capture timestamp t, use the latest "
                "controller control_start <= t and latest robot-state read_end <= t"
            ),
            "alignment_is_causal_no_future": True,
            "raw_physical_timestamp_certificate": True,
            "raw_timestamp_alignment": alignment_audit,
            "frame_count": render.FRAME_COUNT,
            "fps": render.FPS,
            "canvas": [render.WIDTH, render.HEIGHT],
            "chart_height": render.CHART_HEIGHT,
            "trace_frames": render.TRACE_FRAMES,
            "threshold_policy": (
                "fixed task-wide displayed-absolute-error thresholds explicitly repeated for "
                "J1-J7 and GRIP; sign never affects color; no overall severity"
            ),
            "magnitude_thresholds": {
                "per_channel": render.CHANNEL_THRESHOLDS,
                "scope": "fixed_task_wide_and_explicit_for_every_channel",
                "classification_value": "round(abs(command_minus_measured), 3)",
                "boundary_rule": "SMALL_lte_0.025_MEDIUM_lte_0.060_LARGE_gt_0.060",
            },
            "magnitude_color_panel_counts": magnitude_audit["panel_counts"],
            "magnitude_color_audit": {
                "monotonic": magnitude_audit["monotonic"],
                "sign_ignored": True,
                "display_precision_decimals": 3,
                "ranges": magnitude_audit["ranges"],
            },
            "source_inventory": source_objects,
            "render_audit": render_audit,
        },
    }

    def render_one(destination: Path) -> None:
        render_audit.update(render_media(destination, frames, signals, bounds, style_cache))

    status, destination = write_sample(output_root, identity, prompt, render_one)
    return status, destination, {
        "sample_id": sample_id,
        "candidate_index": candidate["candidate_index"],
        "source_id": source["metadata"]["uuid"],
        "lab": candidate["lab"],
        "selected_rgb": [int(selected_rgb[0]), int(selected_rgb[-1])],
    }
