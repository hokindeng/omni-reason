"""End-to-end deterministic Task 255 sample generation."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2

from .config import (
    CAMERA_CHANNEL,
    EXPECTED_SCENES,
    EXPECTED_SELECTED_FRAMES,
    FPS,
    MODALITY,
    NUSCENES_VERSION,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
)
from .render import render_frame
from .sample import (
    TaskSample,
    sample_fingerprint,
    validate_sample,
    write_sample,
)
from .source import (
    SceneRef,
    camera_chain,
    interpolate_vehicle_states,
    load_nuscenes,
    sample_chain,
    scene_inventory,
    select_frames_10fps,
)
from .video import LosslessVideoWriter, PackedMask, verify_decoded_overlay_contract


def select_ordinals(
    total: int,
    ordinals: list[int] | None,
    num_samples: int | None,
) -> list[int]:
    if ordinals is not None and num_samples is not None:
        raise ValueError("ordinals and num_samples are mutually exclusive")
    selected = ordinals if ordinals is not None else list(
        range(min(total, total if num_samples is None else num_samples))
    )
    if len(selected) != len(set(selected)):
        raise ValueError("scene ordinals must be unique")
    if any(ordinal < 0 or ordinal >= total for ordinal in selected):
        raise ValueError("scene ordinal out of range")
    return selected


def inventory_document(nusc) -> dict[str, Any]:
    scenes = scene_inventory(nusc)
    selected_frame_total = 0
    rows = []
    for scene in scenes:
        samples = sample_chain(nusc, scene)
        selected = select_frames_10fps(samples, camera_chain(nusc, scene))
        selected_frame_total += len(selected)
        rows.append(
            {
                "ordinal": scene.ordinal,
                "scene_name": scene.name,
                "scene_token": scene.token,
                "split": scene.split,
                "selected_frames": len(selected),
                "first_source_timestamp_us": selected[0].source_timestamp_us,
                "last_source_timestamp_us": selected[-1].source_timestamp_us,
            }
        )
    if len(rows) != EXPECTED_SCENES or selected_frame_total != EXPECTED_SELECTED_FRAMES:
        raise ValueError("candidate inventory differs from the frozen Raw audit")
    canonical_rows = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema": "task255-candidate-inventory/1",
        "dataset": "nuScenes",
        "release": NUSCENES_VERSION,
        "camera": CAMERA_CHANNEL,
        "scene_count": len(rows),
        "selected_frame_count": selected_frame_total,
        "rows_sha256": hashlib.sha256(canonical_rows).hexdigest(),
        "rows": rows,
    }


def _build_scene_videos(
    nusc,
    dataroot: Path,
    samples: list[dict[str, Any]],
    frames,
    temporary: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    first_record = nusc.get("sample_data", frames[0].sample_data_token)
    width = int(first_record["width"])
    height = int(first_record["height"])
    input_video = temporary / "input_video.mp4"
    target_video = temporary / "target_video.mp4"
    input_writer = LosslessVideoWriter(input_video, width, height)
    target_writer = LosslessVideoWriter(target_video, width, height)
    masks: list[PackedMask] = []
    supported_total = visible_total = distance_filtered_total = 0
    overlap_filtered_total = 0
    stopped_total = moving_total = overlay_pixels = 0
    frames_with_overlay = 0
    try:
        for frame in frames:
            image_path = dataroot / frame.filename
            source_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if source_bgr is None:
                raise FileNotFoundError(f"missing or unreadable source image: {frame.filename}")
            source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
            if source_rgb.shape != (height, width, 3):
                raise ValueError(f"unexpected CAM_FRONT dimensions: {frame.filename}")
            states = interpolate_vehicle_states(nusc, samples, frame.source_timestamp_us)
            target_rgb, mask, stats = render_frame(
                source_rgb,
                states,
                nusc.get("ego_pose", frame.ego_pose_token),
                nusc.get("calibrated_sensor", frame.calibrated_sensor_token),
            )
            input_writer.write(source_rgb)
            target_writer.write(target_rgb)
            masks.append(PackedMask.from_mask(mask))
            supported_total += stats.supported_vehicles
            visible_total += stats.visible_vehicles
            distance_filtered_total += stats.distance_filtered_vehicles
            overlap_filtered_total += stats.overlap_filtered_vehicles
            stopped_total += stats.stopped_vehicles
            moving_total += stats.moving_vehicles
            overlay_pixels += stats.overlay_pixels
            frames_with_overlay += int(stats.overlay_pixels > 0)
    finally:
        input_error = target_error = None
        try:
            input_writer.close()
        except Exception as exc:  # preserve both ffmpeg diagnostics
            input_error = exc
        try:
            target_writer.close()
        except Exception as exc:
            target_error = exc
        if input_error:
            raise input_error
        if target_error:
            raise target_error
    if overlay_pixels == 0:
        shutil.copyfile(input_video, target_video)
    decoded_audit = verify_decoded_overlay_contract(
        input_video, target_video, masks, width, height
    )
    return input_video, target_video, {
        "width": width,
        "height": height,
        "fps": FPS,
        "selected_frames": len(frames),
        "first_grid_timestamp_us": frames[0].grid_timestamp_us,
        "last_grid_timestamp_us": frames[-1].grid_timestamp_us,
        "first_source_timestamp_us": frames[0].source_timestamp_us,
        "last_source_timestamp_us": frames[-1].source_timestamp_us,
        "selected_frame_identity_sha256": selected_frame_identity(frames),
        "supported_vehicle_frame_count": supported_total,
        "visible_vehicle_frame_count": visible_total,
        "distance_filtered_vehicle_frame_count": distance_filtered_total,
        "overlap_filtered_vehicle_frame_count": overlap_filtered_total,
        "stopped_vehicle_frame_count": stopped_total,
        "moving_vehicle_frame_count": moving_total,
        "frames_with_overlay": frames_with_overlay,
        "overlay_mask_pixels": overlay_pixels,
        "decoded_overlay_audit": decoded_audit,
    }


def selected_frame_identity(frames) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(
            f"{frame.index}:{frame.sample_data_token}:{frame.source_timestamp_us}\n".encode(
                "ascii"
            )
        )
    return digest.hexdigest()


def generate_scene(
    nusc,
    dataroot: Path,
    output_root: Path,
    scene: SceneRef,
    commit: str,
) -> tuple[str, Path, dict[str, Any]]:
    samples = sample_chain(nusc, scene)
    frames = select_frames_10fps(samples, camera_chain(nusc, scene))
    log = nusc.get("log", scene.log_token)
    sample_id = canonical_sample_id(scene.ordinal)
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY}
    source = {
        "dataset": "nuScenes",
        "split": scene.split,
        "sample_id": scene.token,
        "uri": RAW_PREFIX,
    }
    pipeline = {
        "name": PIPELINE_NAME,
        "version": PIPELINE_VERSION,
        "commit": commit,
    }
    optional = {
        "scene_name": scene.name,
        "log_token": scene.log_token,
        "location": log["location"],
        "selected_frames": len(frames),
        "selected_frame_identity_sha256": selected_frame_identity(frames),
    }
    destination = output_root / sample_id
    if destination.exists():
        metadata = validate_sample(destination, commit, sample_id)
        expected_fingerprints = {
            sample_fingerprint(task, source, optional),
            sample_fingerprint(
                task, source, {**optional, "no_visible_overlay": True}
            ),
        }
        if metadata["identity"]["sample_fingerprint"] not in expected_fingerprints:
            raise ValueError(f"existing sample identity collision: {sample_id}")
        return "skipped", destination, {
            "resume_validation": True,
            "selected_frames": len(frames),
            "selected_frame_identity_sha256": optional[
                "selected_frame_identity_sha256"
            ],
        }
    with tempfile.TemporaryDirectory(prefix=f"task255-{scene.name}-") as temporary_name:
        temporary = Path(temporary_name)
        input_video, target_video, audit = _build_scene_videos(
            nusc, dataroot, samples, frames, temporary
        )
        if audit["frames_with_overlay"] == 0:
            if (
                audit["overlay_mask_pixels"] != 0
                or not audit["decoded_overlay_audit"]["no_visible_overlay"]
            ):
                raise ValueError("no-overlay scene audit is internally inconsistent")
            optional["no_visible_overlay"] = True
        sample = TaskSample(
            sample_id=sample_id,
            input_video=input_video,
            target_video=target_video,
            prompt=PROMPT,
            task=task,
            source=source,
            pipeline=pipeline,
            optional=optional,
        )
        status, destination = write_sample(sample, output_root)
        return status, destination, audit


def generate(
    dataroot: Path,
    output_root: Path,
    commit: str,
    ordinals: list[int] | None = None,
    num_samples: int | None = None,
) -> dict[str, Any]:
    nusc = load_nuscenes(dataroot)
    scenes = scene_inventory(nusc)
    if len(scenes) != EXPECTED_SCENES:
        raise ValueError("nuScenes scene count differs from the frozen contract")
    selected = select_ordinals(len(scenes), ordinals, num_samples)
    records = []
    for ordinal in selected:
        scene = scenes[ordinal]
        status, destination, audit = generate_scene(
            nusc, dataroot, output_root, scene, commit
        )
        records.append(
            {
                "ordinal": ordinal,
                "scene": asdict(scene),
                "status": status,
                "destination": str(destination),
                "audit": audit,
            }
        )
    return {
        "schema": "task255-generation-result/1",
        "pipeline_commit": commit,
        "candidate_count": len(scenes),
        "selected_count": len(selected),
        "records": records,
    }
