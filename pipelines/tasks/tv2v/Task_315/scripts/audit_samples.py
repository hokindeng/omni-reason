#!/usr/bin/env python3
"""Audit generated Task 315 four-file samples and aligned overlay behavior."""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import sys
import tarfile
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample
from src.pipeline.config import (
    AXIS_LENGTH_METERS,
    DATASET_REVISION,
    GEOMETRY_CHANGE_THRESHOLD,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MODAL_ALPHA,
    OBJECT_PALETTE_RGB,
    OUTPUT_FRAME_COUNT,
    OUTPUT_FRAME_WINDOWS,
    OUTSIDE_CHANGE_THRESHOLD,
    PROMPT,
    RAW_PREFIX,
    RGB_STREAM,
    SOURCE_FRAME_COUNT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.hot3d import decode_sparse_rle, load_models, sha256_file


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _change_masks(
    input_frame: np.ndarray, target_frame: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return geometry-sensitive and codec-robust decoded change masks."""

    max_channel_difference = np.max(
        np.abs(input_frame.astype(np.int16) - target_frame.astype(np.int16)), axis=2
    )
    return (
        max_channel_difference > GEOMETRY_CHANGE_THRESHOLD,
        max_channel_difference > OUTSIDE_CHANGE_THRESHOLD,
    )


def compare_videos(input_path: Path, target_path: Path) -> dict[str, float | int]:
    input_video = cv2.VideoCapture(str(input_path))
    target_video = cv2.VideoCapture(str(target_path))
    changed = []
    frames = 0
    while True:
        input_ok, input_frame = input_video.read()
        target_ok, target_frame = target_video.read()
        if input_ok != target_ok:
            raise ValueError("Input/Target decode lengths differ")
        if not input_ok:
            break
        if input_frame.shape != target_frame.shape:
            raise ValueError("Input/Target decoded geometry differs")
        geometry_change, _ = _change_masks(input_frame, target_frame)
        changed.append(float(np.mean(geometry_change)))
        frames += 1
    input_video.release()
    target_video.release()
    if frames != OUTPUT_FRAME_COUNT:
        raise ValueError(f"decoded {frames} frames instead of {OUTPUT_FRAME_COUNT}")
    if min(changed) <= 0.0001 or max(changed) >= 0.40:
        raise ValueError("overlay coverage is empty or obscures too much of the source")
    return {
        "decoded_frames": frames,
        "changed_fraction_min": min(changed),
        "changed_fraction_mean": float(np.mean(changed)),
        "changed_fraction_max": max(changed),
    }


def _read_json(archive: tarfile.TarFile, name: str) -> dict:
    source = archive.extractfile(name)
    if source is None:
        raise ValueError(f"source archive member is missing: {name}")
    return json.load(source)


def _quaternion_matrix(values: list[float]) -> np.ndarray:
    quaternion = np.asarray(values, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("invalid source quaternion")
    w, x, y, z = quaternion
    norm = float(np.dot(quaternion, quaternion))
    if norm <= 0:
        raise ValueError("zero source quaternion")
    scale = 2.0 / norm
    return np.asarray(
        [
            [1 - scale * (y * y + z * z), scale * (x * y - w * z), scale * (x * z + w * y)],
            [scale * (x * y + w * z), 1 - scale * (x * x + z * z), scale * (y * z - w * x)],
            [scale * (x * z - w * y), scale * (y * z + w * x), 1 - scale * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _camera_points(
    points: np.ndarray, world_from_object: dict, world_from_camera: dict
) -> np.ndarray:
    object_rotation = _quaternion_matrix(world_from_object["quaternion_wxyz"])
    camera_rotation = _quaternion_matrix(world_from_camera["quaternion_wxyz"])
    object_translation = np.asarray(world_from_object["translation_xyz"], dtype=np.float64)
    camera_translation = np.asarray(world_from_camera["translation_xyz"], dtype=np.float64)
    world = np.asarray(points, dtype=np.float64) @ object_rotation.T + object_translation
    return (world - camera_translation) @ camera_rotation


def _project(points: np.ndarray, values: list[float]) -> np.ndarray:
    parameters = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or parameters.shape != (15,):
        raise ValueError("invalid independent projection input")
    if not np.all(np.isfinite(points)) or np.any(points[:, 2] <= 1e-9):
        raise ValueError("independent projection received invalid depth")
    normalized = points[:, :2] / points[:, 2:3]
    radius = np.linalg.norm(normalized, axis=1)
    theta = np.arctan(radius)
    polynomial = np.ones_like(theta)
    power = theta * theta
    for coefficient in parameters[3:9]:
        polynomial += coefficient * power
        power *= theta * theta
    scale = np.ones_like(radius)
    nonzero = radius >= np.finfo(np.float64).eps
    scale[nonzero] = theta[nonzero] * polynomial[nonzero] / radius[nonzero]
    radial_x, radial_y = (normalized * scale[:, None]).T
    radial_squared = radial_x * radial_x + radial_y * radial_y
    radial_fourth = radial_squared * radial_squared
    p0, p1 = parameters[9:11]
    tangential = 2 * (radial_x * p0 + radial_y * p1)
    distorted_x = (
        radial_x
        + tangential * radial_x
        + radial_squared * p0
        + parameters[11] * radial_squared
        + parameters[12] * radial_fourth
    )
    distorted_y = (
        radial_y
        + tangential * radial_y
        + radial_squared * p1
        + parameters[13] * radial_squared
        + parameters[14] * radial_fourth
    )
    return parameters[0] * np.stack((distorted_x, distorted_y), axis=1) + parameters[1:3]


def _identity_colors(identities: tuple[str, ...]) -> dict[str, tuple[int, int, int]]:
    colors = list(OBJECT_PALETTE_RGB)
    index = 0
    while len(colors) < len(identities):
        hue = (index * 0.618033988749895) % 1.0
        candidate = tuple(
            round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.78, 0.95)
        )
        if candidate not in colors and candidate != (0, 0, 0):
            colors.append(candidate)
        index += 1
    return dict(zip(sorted(identities), colors))


def audit_source_geometry(
    sample: Path, metadata: dict, source_root: Path
) -> dict[str, float | int | None]:
    optional = metadata["optional"]
    optional_keys = {
        "dataset_revision",
        "archive_sha256",
        "archive_size",
        "clip_id",
        "participant_id",
        "source_sequence_id",
        "stream_id",
        "first_timestamp_ns",
        "last_timestamp_ns",
        "output_window",
        "output_frame_start",
        "output_frame_stop_exclusive",
        "output_first_timestamp_ns",
        "output_last_timestamp_ns",
        "object_instance_ids",
        "object_model_sha256",
    }
    if set(optional) != optional_keys or optional["dataset_revision"] != DATASET_REVISION:
        raise ValueError(f"sample provenance fields drift: {sample.name}")
    if optional["stream_id"] != RGB_STREAM:
        raise ValueError(f"sample stream identity drift: {sample.name}")
    output_window = (
        optional["output_window"],
        optional["output_frame_start"],
        optional["output_frame_stop_exclusive"],
    )
    if output_window not in OUTPUT_FRAME_WINDOWS:
        raise ValueError(f"sample output window drift: {sample.name}")
    frame_start = optional["output_frame_start"]
    frame_stop = optional["output_frame_stop_exclusive"]
    if frame_stop - frame_start != OUTPUT_FRAME_COUNT:
        raise ValueError(f"sample output window length drift: {sample.name}")
    clip_id = optional["clip_id"]
    archive_relative = f"train_aria/clip-{clip_id:06d}.tar"
    archive_path = source_root / archive_relative
    expected_source = {
        "dataset": "HOT3D-Clips",
        "split": "train/Aria",
        "sample_id": f"clip-{clip_id:06d}",
        "uri": f"{RAW_PREFIX}{archive_relative}",
    }
    if metadata["source"] != expected_source:
        raise ValueError(f"source identity drift: {sample.name}")
    if archive_path.stat().st_size != optional["archive_size"]:
        raise ValueError(f"source archive size drift: {sample.name}")
    if sha256_file(archive_path) != optional["archive_sha256"]:
        raise ValueError(f"source archive digest drift: {sample.name}")
    identity_values = optional["object_instance_ids"]
    if (
        not isinstance(identity_values, list)
        or identity_values != sorted(identity_values)
        or len(identity_values) != len(set(identity_values))
        or not identity_values
    ):
        raise ValueError(f"sample object ledger is not canonical: {sample.name}")
    identities = tuple(identity_values)
    bop_ids = tuple(sorted({int(identity.split(":", 1)[0]) for identity in identities}))
    meshes = load_models(source_root / "object_models_eval", bop_ids)
    expected_model_digests = optional["object_model_sha256"]
    if {str(bop_id): meshes[bop_id].sha256 for bop_id in bop_ids} != expected_model_digests:
        raise ValueError(f"object model digest drift: {sample.name}")
    colors = _identity_colors(identities)
    input_video = cv2.VideoCapture(str(sample / "input_video.mp4"))
    target_video = cv2.VideoCapture(str(sample / "target_video.mp4"))
    totals = {
        "modal": [0, 0],
        "modal_color": [0, 0],
        "amodal_occluded": [0, 0],
        "axes": [0, 0],
        "outside": [0, 0],
    }
    source_mean_errors: list[float] = []
    source_p99_errors: list[float] = []
    outside_change_fractions: list[float] = []
    source_timestamps: list[int] = []
    with tarfile.open(archive_path, "r:") as archive:
        source_first = int(
            _read_json(archive, "000000.info.json")["image_timestamps_ns"][RGB_STREAM]
        )
        source_last = int(
            _read_json(
                archive, f"{SOURCE_FRAME_COUNT - 1:06d}.info.json"
            )["image_timestamps_ns"][RGB_STREAM]
        )
        for frame_index in range(frame_start, frame_stop):
            input_ok, input_frame = input_video.read()
            target_ok, target_frame = target_video.read()
            if not input_ok or not target_ok:
                raise ValueError(f"premature video end: {sample.name}")
            image_member = archive.extractfile(
                f"{frame_index:06d}.image_{RGB_STREAM}.jpg"
            )
            if image_member is None:
                raise ValueError("source RGB frame is missing")
            source_frame = cv2.imdecode(
                np.frombuffer(image_member.read(), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            source_error = np.abs(
                input_frame.astype(np.int16) - source_frame.astype(np.int16)
            )
            source_mean_errors.append(float(np.mean(source_error)))
            source_p99_errors.append(float(np.percentile(source_error, 99)))
            delta, outside_delta = _change_masks(input_frame, target_frame)
            info = _read_json(archive, f"{frame_index:06d}.info.json")
            if (
                info["participant_id"] != optional["participant_id"]
                or info["sequence_id"] != optional["source_sequence_id"]
            ):
                raise ValueError(f"source grouping drift: {sample.name}")
            source_timestamps.append(int(info["image_timestamps_ns"][RGB_STREAM]))
            camera = _read_json(archive, f"{frame_index:06d}.cameras.json")[RGB_STREAM]
            objects = _read_json(archive, f"{frame_index:06d}.objects.json")
            allowed = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
            seen: set[str] = set()
            for bop_id_text, instances in objects.items():
                bop_id = int(bop_id_text)
                for instance in instances:
                    identity = f"{bop_id}:{instance['object_uid']}"
                    seen.add(identity)
                    mesh = meshes[bop_id]
                    projected = _project(
                        _camera_points(
                            mesh.vertices,
                            instance["T_world_from_object"],
                            camera["T_world_from_camera"],
                        ),
                        camera["calibration"]["projection_params"],
                    )
                    edge_mask = np.zeros_like(allowed)
                    for left_index, right_index in mesh.edges:
                        left = projected[int(left_index)]
                        right = projected[int(right_index)]
                        distance = float(np.linalg.norm(right - left))
                        if 0.5 < distance <= 4 * max(IMAGE_WIDTH, IMAGE_HEIGHT):
                            cv2.line(
                                edge_mask,
                                tuple(np.rint(left).astype(int)),
                                tuple(np.rint(right).astype(int)),
                                255,
                                2,
                                cv2.LINE_AA,
                            )
                    modal = decode_sparse_rle(instance["masks_modal"][RGB_STREAM]) > 0
                    decode_sparse_rle(instance["masks_amodal"][RGB_STREAM])
                    modal_support = (edge_mask > 0) & modal
                    occluded_support = (edge_mask > 0) & ~modal
                    totals["modal"][0] += int(np.count_nonzero(delta & modal_support))
                    totals["modal"][1] += int(np.count_nonzero(modal_support))
                    totals["amodal_occluded"][0] += int(
                        np.count_nonzero(delta & occluded_support)
                    )
                    totals["amodal_occluded"][1] += int(np.count_nonzero(occluded_support))
                    expected_color = np.asarray(tuple(reversed(colors[identity])), dtype=np.float32)
                    source_pixels = input_frame[modal_support].astype(np.float32)
                    target_pixels = target_frame[modal_support].astype(np.int16)
                    expected_pixels = np.rint(
                        (1.0 - MODAL_ALPHA) * source_pixels + MODAL_ALPHA * expected_color
                    ).astype(np.int16)
                    color_error = np.max(np.abs(target_pixels - expected_pixels), axis=1)
                    totals["modal_color"][0] += int(np.count_nonzero(color_error <= 35))
                    totals["modal_color"][1] += len(color_error)
                    axis_points = np.asarray(
                        [
                            [0.0, 0.0, 0.0],
                            [AXIS_LENGTH_METERS, 0.0, 0.0],
                            [0.0, AXIS_LENGTH_METERS, 0.0],
                            [0.0, 0.0, AXIS_LENGTH_METERS],
                        ]
                    )
                    projected_axes = _project(
                        _camera_points(
                            axis_points,
                            instance["T_world_from_object"],
                            camera["T_world_from_camera"],
                        ),
                        camera["calibration"]["projection_params"],
                    )
                    axis_mask = np.zeros_like(allowed)
                    origin = tuple(np.rint(projected_axes[0]).astype(int))
                    for endpoint in projected_axes[1:]:
                        cv2.line(
                            axis_mask,
                            origin,
                            tuple(np.rint(endpoint).astype(int)),
                            255,
                            5,
                            cv2.LINE_AA,
                        )
                    axis_support = axis_mask > 0
                    totals["axes"][0] += int(np.count_nonzero(delta & axis_support))
                    totals["axes"][1] += int(np.count_nonzero(axis_support))
                    allowed = cv2.bitwise_or(
                        allowed,
                        cv2.dilate(edge_mask, np.ones((11, 11), dtype=np.uint8)),
                    )
                    allowed = cv2.bitwise_or(
                        allowed,
                        cv2.dilate(axis_mask, np.ones((9, 9), dtype=np.uint8)),
                    )
            if seen != set(identities):
                raise ValueError(f"object ledger drift in independent audit: frame {frame_index}")
            outside = allowed == 0
            totals["outside"][0] += int(np.count_nonzero(outside_delta & outside))
            totals["outside"][1] += int(np.count_nonzero(outside))
            outside_change_fractions.append(
                float(np.count_nonzero(outside_delta & outside) / np.count_nonzero(outside))
            )
    input_video.release()
    target_video.release()
    if (
        source_first != optional["first_timestamp_ns"]
        or source_last != optional["last_timestamp_ns"]
        or source_timestamps[0] != optional["output_first_timestamp_ns"]
        or source_timestamps[-1] != optional["output_last_timestamp_ns"]
        or any(
            right <= left for left, right in pairwise(source_timestamps)
        )
    ):
        raise ValueError(f"source timestamp provenance drift: {sample.name}")

    def ratio(name: str) -> float | None:
        hits, total = totals[name]
        return float(hits / total) if total else None

    report = {
        "source_input_mae_mean": float(np.mean(source_mean_errors)),
        "source_input_p99_max": max(source_p99_errors),
        "modal_geometry_hit_fraction": ratio("modal"),
        "modal_color_agreement_fraction": ratio("modal_color"),
        "amodal_occluded_hit_fraction": ratio("amodal_occluded"),
        "amodal_occluded_support_pixels": totals["amodal_occluded"][1],
        "axis_hit_fraction": ratio("axes"),
        "changed_outside_allowed_fraction": ratio("outside"),
        "changed_outside_allowed_fraction_max_frame": max(outside_change_fractions),
    }
    if report["source_input_mae_mean"] > 5.0 or report["source_input_p99_max"] > 20.0:
        raise ValueError(f"Input no longer reconstructs the released RGB: {sample.name}")
    required_ratios = {
        "modal_geometry_hit_fraction": 0.80,
        "modal_color_agreement_fraction": 0.60,
        "axis_hit_fraction": 0.70,
    }
    for field, minimum in required_ratios.items():
        value = report[field]
        if value is None or value < minimum:
            raise ValueError(f"independent geometry audit failed {field}: {sample.name}")
    if (
        report["amodal_occluded_support_pixels"] >= 500
        and report["amodal_occluded_hit_fraction"] < 0.35
    ):
        raise ValueError(f"amodal occlusion audit failed: {sample.name}")
    if (
        report["changed_outside_allowed_fraction"] > 0.003
        or report["changed_outside_allowed_fraction_max_frame"] > 0.005
    ):
        raise ValueError(
            "unexpected Target edits outside overlay support: "
            f"sample={sample.name} fraction={report['changed_outside_allowed_fraction']:.9f} "
            f"max_frame={report['changed_outside_allowed_fraction_max_frame']:.9f}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = []
    fingerprints: set[str] = set()
    source_windows: set[tuple[str, str]] = set()
    for sample in sorted(path for path in args.samples.iterdir() if path.is_dir()):
        metadata = validate_sample(sample, expected_commit=args.expected_commit)
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
            raise ValueError(f"task identity mismatch: {sample.name}")
        if (sample / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"Prompt mismatch: {sample.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        source_window = (source_id, metadata["optional"]["output_window"])
        if fingerprint in fingerprints or source_window in source_windows:
            raise ValueError(f"duplicate logical identity or source window: {sample.name}")
        fingerprints.add(fingerprint)
        source_windows.add(source_window)
        reports.append(
            {
                "sample_id": sample.name,
                "source_id": source_id,
                "fingerprint": fingerprint,
                "input_sha256": digest(sample / "input_video.mp4"),
                "target_sha256": digest(sample / "target_video.mp4"),
                **compare_videos(sample / "input_video.mp4", sample / "target_video.mp4"),
                **audit_source_geometry(sample, metadata, args.source_root),
            }
        )
    if not reports:
        raise ValueError("no samples found")
    result = {
        "schema_version": "task315-sample-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(reports),
        "valid": True,
        "samples": reports,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
