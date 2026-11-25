"""Deterministic DROID-to-RV2V generator for Task 341 Gate B."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image

from core.sample import write_sample
from . import render


TASK_ID = "Task_341"
TASK_NAME = "robot_command_state_tracking_error_visualization"
TASK_PREFIX = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "task341-droid-command-state-error-rv2v"
PIPELINE_VERSION = "1.4.0-gate-b-model-visible-telemetry-fixed-thresholds"
SOURCE_DATASET = "DROID droid_100/1.0.0 RGB with droid_raw/1.0.1 physical timestamps"
SOURCE_SPLIT = "droid_100-train-debugging-subset"
RLDS_PATHS = [f"r2d2_faceblur-train.tfrecord-{index:05d}-of-00031" for index in range(3)]
EPISODE_INDICES = [0, 1, 2, 3, 4, 7, 8, 10]
INVENTORY_NAME = "2026-08-26_gate-b-source-inventory.json"
PILOT_REPORT_NAME = "2026-08-26_raw-timestamp-pilot.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(
    raw_root: Path, raw_timestamp_root: Path, task_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    inventory_path = task_root / "source_manifests" / INVENTORY_NAME
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    objects = inventory.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("source inventory has no objects")
    rlds_objects = [item for item in objects if item.get("kind") == "rlds"]
    if [item.get("local_path") for item in rlds_objects] != RLDS_PATHS:
        raise ValueError("source inventory differs from the three pinned DROID RLDS shards")
    raw_roles = {
        (item.get("episode_index"), item.get("role"))
        for item in objects if item.get("kind") == "raw"
    }
    expected_raw_roles = {
        (episode_index, role)
        for episode_index in EPISODE_INDICES for role in ("metadata", "trajectory_h5")
    }
    if raw_roles != expected_raw_roles:
        raise ValueError("source inventory lacks an exact Raw metadata/H5 pair for every episode")
    pilot_video_indices = {
        item.get("episode_index") for item in objects
        if item.get("kind") == "raw-pilot" and item.get("role") == "exterior2_mp4"
    }
    if pilot_video_indices != {0, 1, 2}:
        raise ValueError("Raw timestamp pilot must bind exterior2 MP4 for episodes 0, 1, and 2")
    local_paths: set[str] = set()
    for expected in objects:
        local_path = expected.get("local_path")
        if not isinstance(local_path, str) or local_path in local_paths:
            raise ValueError("source inventory local paths must be unique strings")
        generation = expected.get("generation")
        if not isinstance(generation, str) or not generation.isdigit():
            raise ValueError("every official GCS source object must bind an exact generation")
        local_paths.add(local_path)
        base = raw_root if expected["kind"] == "rlds" else raw_timestamp_root
        source = base / local_path
        if not source.is_file() or source.stat().st_size != expected["bytes"]:
            raise ValueError(f"pinned DROID object is missing or has the wrong byte count: {source}")
        if sha256_file(source) != expected["sha256"]:
            raise ValueError(f"pinned DROID object SHA-256 mismatch: {source}")
    for required in ("dataset_info.json", "features.json"):
        if not (raw_root / required).is_file():
            raise ValueError(f"TFDS builder file is missing: {required}")
    pilot_path = task_root / "source_manifests" / PILOT_REPORT_NAME
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if (
        pilot.get("status") != "PASS"
        or pilot.get("pilot_episode_indices") != [0, 1, 2]
        or pilot.get("formal_episode_indices") != EPISODE_INDICES
        or pilot.get("old_fixed_k_plus_1_rgb_rule_rejected") is not True
    ):
        raise ValueError("Raw timestamp pilot is absent, stale, or did not pass")
    return inventory, pilot


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "min": round(float(values.min()), 3),
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(float(values.max()), 3),
    }


def index_histogram(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {str(int(key)): int(value) for key, value in zip(unique, counts)}


def raw_episode_objects(inventory: dict[str, Any], episode_index: int) -> list[dict[str, Any]]:
    return [
        item for item in inventory["objects"]
        if item.get("episode_index") == episode_index and item.get("kind") == "raw"
    ]


def load_physical_alignment(
    raw_timestamp_root: Path,
    episode_index: int,
    steps: list[dict[str, Any]],
    inventory: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    objects = raw_episode_objects(inventory, episode_index)
    by_role = {item["role"]: item for item in objects}
    metadata_path = raw_timestamp_root / by_role["metadata"]["local_path"]
    h5_path = raw_timestamp_root / by_role["trajectory_h5"]["local_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    camera_serial = str(metadata["ext2_cam_serial"])
    with h5py.File(h5_path, "r") as handle:
        raw_command_joint = np.asarray(handle["action/joint_position"])
        raw_command_gripper = np.asarray(handle["action/gripper_position"])
        raw_measured_joint = np.asarray(handle["observation/robot_state/joint_positions"])
        raw_measured_gripper = np.asarray(handle["observation/robot_state/gripper_position"])
        command_time = np.asarray(
            handle["observation/timestamp/control/control_start"], dtype=np.int64
        )
        measurement_time = np.asarray(
            handle["observation/timestamp/robot_state/read_end"], dtype=np.int64
        )
        camera_time = np.asarray(
            handle[f"observation/timestamp/cameras/{camera_serial}_estimated_capture"],
            dtype=np.int64,
        )
    count = len(steps)
    raw_arrays = (
        raw_command_joint, raw_command_gripper, raw_measured_joint, raw_measured_gripper,
        command_time, measurement_time, camera_time,
    )
    if min(len(value) for value in raw_arrays) < count:
        raise ValueError(f"Raw arrays are shorter than RLDS episode {episode_index}")
    command_time = command_time[:count]
    measurement_time = measurement_time[:count]
    camera_time = camera_time[:count]
    if any(np.any(np.diff(value) < 0) for value in (command_time, measurement_time, camera_time)):
        raise ValueError(f"non-monotonic Raw timestamps in episode {episode_index}")

    rlds_command_joint = np.asarray(
        [step["action_dict"]["joint_position"] for step in steps], dtype=float
    )
    rlds_command_gripper = np.asarray(
        [step["action_dict"]["gripper_position"] for step in steps], dtype=float
    ).reshape(-1)
    rlds_measured_joint = np.asarray(
        [step["observation"]["joint_position"] for step in steps], dtype=float
    )
    rlds_measured_gripper = np.asarray(
        [step["observation"]["gripper_position"] for step in steps], dtype=float
    ).reshape(-1)
    low_dim_max_abs = {
        "command_joint": float(np.max(np.abs(rlds_command_joint - raw_command_joint[:count]))),
        "command_gripper": float(np.max(np.abs(rlds_command_gripper - raw_command_gripper[:count]))),
        "measured_joint": float(np.max(np.abs(rlds_measured_joint - raw_measured_joint[:count]))),
        "measured_gripper": float(np.max(np.abs(rlds_measured_gripper - raw_measured_gripper[:count]))),
    }
    if max(low_dim_max_abs.values()) > 2e-6:
        raise ValueError(f"RLDS/Raw values disagree in episode {episode_index}")

    command_index = np.searchsorted(command_time, camera_time, side="right") - 1
    measured_index = np.searchsorted(measurement_time, camera_time, side="right") - 1
    valid = (command_index >= 0) & (measured_index >= 0)
    rgb_index = np.arange(count, dtype=int)[valid]
    command_index = command_index[valid]
    measured_index = measured_index[valid]
    aligned_camera_time = camera_time[valid]
    command_lag = aligned_camera_time - command_time[command_index]
    measured_lag = aligned_camera_time - measurement_time[measured_index]
    if len(rgb_index) < render.FRAME_COUNT:
        raise ValueError(f"episode {episode_index} has fewer than 90 causally aligned RGB frames")
    if np.any(command_lag < 0) or np.any(measured_lag < 0):
        raise ValueError("causal timestamp alignment selected future information")
    return {
        "rgb_step_index": rgb_index,
        "command_step_index": command_index,
        "measured_step_index": measured_index,
        "camera_after_command_ms": command_lag,
        "camera_after_measurement_ms": measured_lag,
    }, {
        "raw_uuid": metadata["uuid"],
        "camera_serial": camera_serial,
        "rlds_steps": count,
        "raw_h5_steps": int(len(raw_command_joint)),
        "rlds_raw_low_dim_max_abs_difference": low_dim_max_abs,
        "rgb_minus_command_index": index_histogram(rgb_index - command_index),
        "rgb_minus_measured_index": index_histogram(rgb_index - measured_index),
        "camera_after_command_ms": percentile_summary(command_lag),
        "camera_after_measurement_ms": percentile_summary(measured_lag),
        "source_objects": objects,
    }


def decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def source_episode_id(file_path: str) -> str:
    parts = Path(file_path).parts
    try:
        root = parts.index("r2d2-data-full")
        lab, outcome, date, folder = parts[root + 1 : root + 5]
    except (ValueError, IndexError) as error:
        raise ValueError("unexpected DROID episode path") from error
    return "+".join((lab, outcome, date, folder.replace(":", "-")))


def select_window(signals: dict[str, np.ndarray]) -> tuple[int, dict[str, int]]:
    available = len(signals["command"])
    if available < render.FRAME_COUNT:
        raise ValueError("episode is shorter than the fixed 90-frame window")
    best: tuple[tuple[float, float, int], int, np.ndarray] | None = None
    ideal = np.asarray([0.5, 0.4, 0.1]) * (render.FRAME_COUNT * len(render.CHANNEL_NAMES))
    for start in range(available - render.FRAME_COUNT + 1):
        window = slice(start, start + render.FRAME_COUNT)
        counts = np.bincount(signals["channel_severity"][window].reshape(-1), minlength=3)
        imbalance = float(np.abs(counts - ideal).sum())
        motion = float(np.abs(np.diff(signals["command"][window], axis=0)).sum())
        candidate = ((imbalance, -motion, start), start, counts)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best[1], {
        "SMALL": int(best[2][0]),
        "MEDIUM": int(best[2][1]),
        "LARGE": int(best[2][2]),
    }


def _render_media(
    destination: Path,
    steps: list[dict[str, Any]],
    signals: dict[str, np.ndarray],
    bounds: np.ndarray,
) -> dict[str, Any]:
    input_path = destination / "input_video.mp4"
    target_path = destination / "target_video.mp4"
    telemetry_path = destination / "reference" / "01_synchronized_telemetry.mp4"
    style_path = destination / "reference" / "02_annotation_style.mp4"
    processes = [
        render.encoder(path)
        for path in (input_path, target_path, telemetry_path, style_path)
    ]
    source_hashes: list[str] = []
    bottom_mae: list[float] = []
    input_chart_band_unique_colors: list[int] = []
    try:
        for process in processes:
            if process.stdin is None:
                raise RuntimeError("ffmpeg stdin unavailable")
        for output_index in range(render.FRAME_COUNT):
            aligned_index = render.COMMAND_START + output_index
            rgb_step_index = int(signals["rgb_step_index"][aligned_index])
            jpeg = steps[rgb_step_index]["observation"][render.CAMERA_STREAM]
            source = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.uint8)
            input_frame = render.compose_frame(source, output_index, signals, bounds, target=False)
            target_frame = render.compose_frame(source, output_index, signals, bounds, target=True)
            telemetry_frame = render.compose_telemetry_reference_frame(output_index, signals, bounds)
            style_frame = render.compose_reference_frame(output_index)
            source_hashes.append(hashlib.sha256(source.tobytes()).hexdigest())
            input_chart_band_unique_colors.append(
                len(np.unique(input_frame[:render.CHART_HEIGHT].reshape(-1, 3), axis=0))
            )
            bottom_mae.append(float(np.abs(
                input_frame[render.CHART_HEIGHT:].astype(np.int16)
                - target_frame[render.CHART_HEIGHT:].astype(np.int16)
            ).mean()))
            for process, frame in zip(
                processes, (input_frame, target_frame, telemetry_frame, style_frame)
            ):
                assert process.stdin is not None
                process.stdin.write(frame.tobytes())
    finally:
        for process in processes:
            if process.stdin:
                process.stdin.close()
        codes = [process.wait() for process in processes]
    if any(codes):
        raise RuntimeError(f"ffmpeg failed with exit codes {codes}")
    return {
        "source_unique_frames": len(set(source_hashes)),
        "raw_bottom_rgb_mae_input_vs_target": max(bottom_mae),
        "raw_input_chart_band_max_unique_colors": max(input_chart_band_unique_colors),
        "model_visible_telemetry_reference": True,
        "telemetry_reference_frame_alignment": "one_to_one_with_input_and_target",
    }


def generate(
    raw_root: Path,
    raw_timestamp_root: Path,
    output_root: Path,
    commit: str,
    task_root: Path,
    ordinals: list[int] | None = None,
) -> dict[str, Any]:
    selected_ordinals = list(range(len(EPISODE_INDICES))) if ordinals is None else ordinals
    if len(selected_ordinals) != len(set(selected_ordinals)) or any(
        ordinal < 0 or ordinal >= len(EPISODE_INDICES) for ordinal in selected_ordinals
    ):
        raise ValueError("ordinals must be unique members of the frozen eight-sample plan")
    inventory, timestamp_pilot = verify_source(raw_root, raw_timestamp_root, task_root)
    render.RAW_DIR = raw_root
    prompt = (task_root / "prompt_v4.txt").read_text(encoding="utf-8")
    annotation_spec_sha256 = sha256_file(task_root / "annotation_spec_v4.json")
    results = []
    for ordinal in selected_ordinals:
        episode_index = EPISODE_INDICES[ordinal]
        episode, steps = render.load_episode(episode_index)
        alignment, alignment_audit = load_physical_alignment(
            raw_timestamp_root, episode_index, steps, inventory
        )
        signals = render.extract_signals(steps, **alignment)
        command_start, severity_counts = select_window(signals)
        render.EPISODE_INDEX = episode_index
        render.COMMAND_START = command_start
        file_path = decode_text(episode["episode_metadata"]["file_path"])
        episode_id = source_episode_id(file_path)
        render.EPISODE_ID = episode_id
        selected = slice(command_start, command_start + render.FRAME_COUNT)
        selected_rgb = signals["rgb_step_index"][selected]
        selected_command = signals["command_step_index"][selected]
        selected_measured = signals["measured_step_index"][selected]
        selected_command_lag = signals["camera_after_command_ms"][selected]
        selected_measured_lag = signals["camera_after_measurement_ms"][selected]
        selected_magnitude = signals["displayed_magnitude"][selected]
        selected_colors = signals["channel_severity"][selected]
        color_ranges = {}
        for color_index, color_name in enumerate(("SMALL", "MEDIUM", "LARGE")):
            values = selected_magnitude[selected_colors == color_index]
            if values.size == 0:
                raise ValueError(f"selected window has no {color_name} magnitude panels")
            color_ranges[color_name] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "count": int(values.size),
            }
        magnitude_color_monotonic = (
            color_ranges["SMALL"]["max"] <= color_ranges["MEDIUM"]["min"]
            and color_ranges["MEDIUM"]["max"] <= color_ranges["LARGE"]["min"]
        )
        if not magnitude_color_monotonic:
            raise ValueError("shared magnitude colors are not monotonic")
        bounds = render.make_bounds(signals["command"][selected], signals["measured"][selected])
        sample_id = f"{TASK_PREFIX}_{ordinal + 1:09d}"
        render_audit: dict[str, Any] = {}
        identity = {
            "sample_id": sample_id,
            "source": {
                "dataset": SOURCE_DATASET,
                "split": SOURCE_SPLIT,
                "sample_id": episode_id,
                "uri": (
                    f"generator://droid_100/1.0.0/episode-{episode_index}/"
                    f"rgb-{int(selected_rgb[0])}-{int(selected_rgb[-1]) + 1}"
                ),
            },
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": {
                "annotation_spec_sha256": annotation_spec_sha256,
                "annotation_spec_version": "4.0",
                "prompt_sha256": hashlib.sha256((prompt.rstrip() + "\n").encode()).hexdigest(),
                "prompt_version": "4.0",
                "reference_role": "same_sample_synchronized_telemetry_plus_independent_synthetic_style",
                "reference_roles": {
                    "reference/01_synchronized_telemetry.mp4": (
                        "same_sample_time_aligned_command_and_measured_data"
                    ),
                    "reference/02_annotation_style.mp4": (
                        "synthetic_presentation_grammar_and_fixed_thresholds_only"
                    ),
                },
                "input_role": "rgb_only_no_command_or_measured_charts",
                "camera_stream": render.CAMERA_STREAM,
                "episode_index": episode_index,
                "source_episode_file_path": file_path,
                "language_instruction": decode_text(steps[0]["language_instruction"]),
                "episode_steps": len(steps),
                "rgb_steps_zero_based_half_open": [int(selected_rgb[0]), int(selected_rgb[-1]) + 1],
                "command_step_indices": selected_command.tolist(),
                "measured_step_indices": selected_measured.tolist(),
                "alignment_rule": (
                    "for each exterior2 camera estimated_capture timestamp t, use the latest "
                    "controller control_start <= t and latest robot-state read_end <= t"
                ),
                "alignment_is_causal_no_future": True,
                "raw_physical_timestamp_certificate": True,
                "raw_timestamp_alignment": {
                    **alignment_audit,
                    "selected_camera_after_command_ms": percentile_summary(selected_command_lag),
                    "selected_camera_after_measurement_ms": percentile_summary(selected_measured_lag),
                    "pilot_report": PILOT_REPORT_NAME,
                    "pilot_report_sha256": sha256_file(
                        task_root / "source_manifests" / PILOT_REPORT_NAME
                    ),
                },
                "frame_count": render.FRAME_COUNT,
                "fps": render.FPS,
                "canvas": [render.WIDTH, render.HEIGHT],
                "chart_height": render.CHART_HEIGHT,
                "trace_frames": render.TRACE_FRAMES,
                "threshold_policy": (
                    "fixed task-wide displayed-absolute-error thresholds explicitly repeated "
                    "for J1-J7 and GRIP; sign never affects color; no overall severity"
                ),
                "magnitude_thresholds": {
                    "per_channel": render.CHANNEL_THRESHOLDS,
                    "scope": "fixed_task_wide_and_explicit_for_every_channel",
                    "classification_value": "round(abs(command_minus_measured), 3)",
                    "boundary_rule": "SMALL_lte_0.025_MEDIUM_lte_0.060_LARGE_gt_0.060",
                },
                "magnitude_color_panel_counts": severity_counts,
                "magnitude_color_audit": {
                    "monotonic": magnitude_color_monotonic,
                    "sign_ignored": True,
                    "display_precision_decimals": 3,
                    "ranges": color_ranges,
                },
                "source_inventory": inventory["objects"],
                "timestamp_pilot_status": timestamp_pilot["status"],
                "render_audit": render_audit,
            },
        }

        def render_sample(destination: Path) -> None:
            render_audit.update(_render_media(destination, steps, signals, bounds))

        status, destination = write_sample(output_root, identity, prompt, render_sample)
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        results.append({
            "ordinal": ordinal,
            "episode_index": episode_index,
            "sample_id": sample_id,
            "status": status,
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        })
    return {
        "schema": "task341-gate-b-generation/1",
        "pipeline_commit": commit,
        "results": results,
    }
