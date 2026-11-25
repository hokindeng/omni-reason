#!/usr/bin/env python3
"""Render builder-only same-view contact diagnostics for threshold review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.camera import read_gigahands_calibrations  # noqa: E402
from src.pipeline.config import ContactPolicy  # noqa: E402
from src.pipeline.contact import build_static_object_distance_context  # noqa: E402
from src.pipeline.mano import (  # noqa: E402
    build_bimanual_frame_index,
    load_pinned_easymocap_mano_models,
    reconstruct_mano_mesh_sequence,
)
from src.pipeline.object_mesh import load_geometry_only_obj  # noqa: E402
from src.pipeline.object_pose import (  # noqa: E402
    interpolate_object_transforms,
    load_object_pose_track,
    transform_object_vertices,
)
from src.pipeline.rasterizer import distorted_pixel_lookup  # noqa: E402
from src.pipeline.source import resolve_same_view_sources  # noqa: E402
from src.pipeline.visualization import (  # noqa: E402
    classify_surface_faces,
    hand_surface_codes,
    object_surface_codes,
    render_geometry_frame,
)

SEQUENCE_PATTERN = re.compile(r"^(p\d{2,3}-[a-z0-9_-]+)-(\d{4})$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-root", type=Path, required=True)
    parser.add_argument("--scans-root", type=Path, required=True)
    parser.add_argument("--easymocap-root", type=Path, required=True)
    parser.add_argument("--gigahands-root", type=Path, required=True)
    parser.add_argument("--mano-left", type=Path, required=True)
    parser.add_argument("--mano-right", type=Path, required=True)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        metavar="DEMO_SEQUENCE|SCAN_RELATIVE_OBJ|CAMERA|FRAME,FRAME",
    )
    parser.add_argument("--contact-threshold-m", type=float, required=True)
    parser.add_argument(
        "--proximity-threshold-m",
        action="append",
        type=float,
        required=True,
    )
    parser.add_argument("--minimum-triangle-area-m2", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _contained_file(root: Path, relative: str) -> Path:
    raw = PurePosixPath(relative)
    if (
        raw.is_absolute()
        or not raw.parts
        or any(part in ("", ".", "..") for part in raw.parts)
    ):
        raise ValueError(f"unsafe scan-relative path: {relative!r}")
    root = root.resolve()
    path = root.joinpath(*raw.parts).resolve()
    if path.parent != root and root not in path.parents:
        raise ValueError(f"scan path escapes root: {relative!r}")
    if not path.is_file():
        raise ValueError(f"scan path is not a file: {path}")
    return path


def _parse_case(raw: str, scans_root: Path):
    parts = raw.split("|")
    if len(parts) != 4:
        raise ValueError(f"invalid diagnostic case: {raw!r}")
    sequence, mesh_relative, camera, raw_frames = parts
    match = SEQUENCE_PATTERN.fullmatch(sequence)
    if match is None or not camera:
        raise ValueError(f"invalid diagnostic sequence/camera: {raw!r}")
    try:
        frames = tuple(int(value) for value in raw_frames.split(","))
    except ValueError as exc:
        raise ValueError(f"invalid diagnostic frames: {raw_frames!r}") from exc
    if (
        not frames
        or any(frame < 0 for frame in frames)
        or any(
            current >= following
            for current, following in zip(frames, frames[1:], strict=False)
        )
    ):
        raise ValueError(
            "diagnostic frames must be non-negative and strictly increasing"
        )
    return {
        "sequence": sequence,
        "sequence_id": int(match.group(2)),
        "mesh_relative": mesh_relative,
        "mesh_path": _contained_file(scans_root, mesh_relative),
        "camera": camera,
        "frames": frames,
    }


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse JSON: {path}") from exc


def _parameters(raw, side):
    if not isinstance(raw, dict) or side not in raw or not isinstance(raw[side], dict):
        raise ValueError(f"MANO parameter JSON has no {side} object")
    return {name: np.asarray(values) for name, values in raw[side].items()}


def _decode_selected_frames(video_path: Path, requested, expected_count):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"cannot open exact diagnostic RGB: {video_path}")
    requested = set(requested)
    result = {}
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if count in requested:
            result[count] = frame
        count += 1
    capture.release()
    if count != expected_count or set(result) != requested:
        raise ValueError(
            f"diagnostic RGB decode mismatch: decoded {count}, expected {expected_count}, "
            f"selected {sorted(result)}"
        )
    return result


def _full_if_near(context, hand, entry_index, transform, args, maximum_proximity):
    preliminary = context.measure(
        hand.vertices[entry_index],
        hand.faces,
        transform[0],
        transform[1],
        minimum_triangle_area_m2=args.minimum_triangle_area_m2,
        include_hand_to_object=False,
        include_object_to_hand=False,
    )
    if preliminary.intersects or preliminary.minimum_distance_m <= maximum_proximity:
        return context.measure(
            hand.vertices[entry_index],
            hand.faces,
            transform[0],
            transform[1],
            minimum_triangle_area_m2=args.minimum_triangle_area_m2,
            include_hand_to_object=True,
            include_object_to_hand=True,
        )
    return preliminary


def _states(result, hand_faces, object_faces, policy):
    if result.hand_to_object_vertex_distances_m is None:
        return (
            np.zeros(len(hand_faces), dtype=np.uint8),
            np.zeros(len(object_faces), dtype=np.uint8),
        )
    hand = classify_surface_faces(
        hand_faces,
        result.hand_to_object_vertex_distances_m,
        exact_minimum_distance_m=result.minimum_distance_m,
        nearest_face_index=result.nearest_hand_face_index,
        intersects=result.intersects,
        intersection_face_indices=result.hand_intersection_face_indices,
        policy=policy,
    )
    obj = classify_surface_faces(
        object_faces,
        result.object_to_hand_vertex_distances_m,
        exact_minimum_distance_m=result.minimum_distance_m,
        nearest_face_index=result.nearest_object_face_index,
        intersects=result.intersects,
        intersection_face_indices=result.object_intersection_face_indices,
        policy=policy,
    )
    return hand, obj


def _label(image, text):
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        result,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return result


def _sheet(rows):
    resized_rows = []
    for row in rows:
        resized = [
            cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA) for image in row
        ]
        resized_rows.append(np.hstack(resized))
    return np.vstack(resized_rows)


def _render_case(args, models, case, policies, output):
    sequence = case["sequence"]
    sequence_key = f"{case['sequence_id']:03d}"
    hand_root = args.demo_root / "hand_pose" / sequence
    object_root = args.demo_root / "object_pose" / sequence
    raw_parameters = _load_json(hand_root / "params" / f"{sequence_key}.json")
    parameters = {side: _parameters(raw_parameters, side) for side in ("left", "right")}
    chosen = {
        side: _load_json(
            hand_root / "keypoints_3d" / sequence_key / f"chosen_frames_{side}.json"
        )
        for side in ("left", "right")
    }
    frame_index = build_bimanual_frame_index(
        chosen["left"],
        chosen["right"],
        parameters["left"],
        parameters["right"],
    )
    entry_by_frame = {entry.frame: entry for entry in frame_index.entries}
    if any(frame not in entry_by_frame for frame in case["frames"]):
        raise ValueError(
            f"diagnostic frame is not on the bimanual union for {sequence}"
        )
    hands = {
        side: reconstruct_mano_mesh_sequence(
            side, parameters[side], getattr(models, side)
        )
        for side in ("left", "right")
    }
    object_track = load_object_pose_track(object_root / "pose" / "optimized_pose.json")
    transforms = interpolate_object_transforms(object_track, case["frames"])
    object_mesh = load_geometry_only_obj(case["mesh_path"])
    context = build_static_object_distance_context(
        object_mesh.vertices,
        object_mesh.faces,
        minimum_triangle_area_m2=args.minimum_triangle_area_m2,
    )

    calibrations = read_gigahands_calibrations(hand_root / "optim_params.txt")
    resolution = resolve_same_view_sources(
        hand_root,
        sequence_id=case["sequence_id"],
        calibrations=calibrations,
        camera_order=[calibration.name for calibration in calibrations],
    )
    sources = [
        source
        for source in resolution.candidates
        if source.camera_name == case["camera"]
    ]
    if len(sources) != 1:
        raise ValueError(
            f"expected one exact diagnostic camera binding, got {len(sources)}"
        )
    source = sources[0]
    source_frames = _decode_selected_frames(
        source.video_path,
        case["frames"],
        source.frame_count,
    )
    lookup = distorted_pixel_lookup(source.calibration)
    maximum_proximity = max(policy.proximity_threshold_m for policy in policies)

    sheet_rows = []
    receipt_frames = []
    for transform_index, frame_number in enumerate(case["frames"]):
        entry = entry_by_frame[frame_number]
        transform = (
            transforms.rotations[transform_index],
            transforms.translations[transform_index],
        )
        object_world = transform_object_vertices(object_mesh.vertices, *transform)
        results = {}
        for side in ("left", "right"):
            parameter_index = getattr(entry, f"{side}_index")
            results[side] = (
                None
                if parameter_index is None
                else _full_if_near(
                    context,
                    hands[side],
                    parameter_index,
                    transform,
                    args,
                    maximum_proximity,
                )
            )
        diagnostic_row = [
            _label(source_frames[frame_number], f"source frame {frame_number}")
        ]
        policy_receipts = []
        for policy in policies:
            hand_states = {}
            object_states = {}
            geometries = []
            joints = {}
            for side in ("left", "right"):
                parameter_index = getattr(entry, f"{side}_index")
                if parameter_index is None:
                    hand_states[side] = np.zeros(len(hands[side].faces), dtype=np.uint8)
                    object_states[side] = np.zeros(
                        len(object_mesh.faces), dtype=np.uint8
                    )
                    joints[side] = None
                    continue
                hand_states[side], object_states[side] = _states(
                    results[side], hands[side].faces, object_mesh.faces, policy
                )
                geometries.append(
                    (
                        hands[side].vertices[parameter_index],
                        hands[side].faces,
                        hand_surface_codes(side, hand_states[side]),
                    )
                )
                joints[side] = hands[side].joints[parameter_index]
            geometries.insert(
                0,
                (
                    object_world,
                    object_mesh.faces,
                    object_surface_codes(object_states["left"], object_states["right"]),
                ),
            )
            rendered = render_geometry_frame(
                source_frames[frame_number],
                geometries,
                source.calibration,
                left_joints_world=joints["left"],
                right_joints_world=joints["right"],
                object_rotation=transform[0],
                object_translation=transform[1],
                pixel_lookup=lookup,
            )
            label = (
                f"contact {policy.contact_threshold_m * 1000:.0f} mm / "
                f"proximity {policy.proximity_threshold_m * 1000:.0f} mm"
            )
            diagnostic_row.append(_label(rendered.bgr, label))
            policy_receipts.append(
                {
                    "contact_threshold_m": policy.contact_threshold_m,
                    "proximity_threshold_m": policy.proximity_threshold_m,
                    "support_pixel_count": int(np.count_nonzero(rendered.support)),
                    "xray_patch_pixel_count": int(
                        np.count_nonzero(rendered.xray_patch_mask)
                    ),
                    "surface_code_counts": {
                        str(int(code)): int(count)
                        for code, count in zip(
                            *np.unique(rendered.surface_codes, return_counts=True),
                            strict=True,
                        )
                    },
                    "preencode_bgr_sha256": hashlib.sha256(
                        rendered.bgr.tobytes()
                    ).hexdigest(),
                }
            )
        sheet_rows.append(diagnostic_row)
        receipt_frames.append(
            {
                "frame": frame_number,
                "hands": {
                    side: (
                        None
                        if results[side] is None
                        else {
                            "minimum_distance_m": results[side].minimum_distance_m,
                            "intersects": results[side].intersects,
                            "directional_arrays_computed": (
                                results[side].hand_to_object_vertex_distances_m
                                is not None
                            ),
                        }
                    )
                    for side in ("left", "right")
                },
                "policies": policy_receipts,
            }
        )
    sheet = _sheet(sheet_rows)
    sheet_path = output / f"{sequence}.png"
    if not cv2.imwrite(str(sheet_path), sheet):
        raise ValueError(f"cannot write diagnostic sheet: {sheet_path}")
    return {
        "sequence": sequence,
        "camera": case["camera"],
        "source_stem": source.stem,
        "scan_relative_obj": case["mesh_relative"],
        "scan_obj_sha256": object_mesh.sha256,
        "sheet_file": sheet_path.name,
        "sheet_sha256": hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
        "frames": receipt_frames,
    }


def main():
    args = parse_args()
    output = args.output_dir.resolve()
    staging = output.with_name(output.name + ".part")
    if output.exists() or staging.exists():
        raise SystemExit(f"refusing to overwrite diagnostic output: {output}")
    cases = [_parse_case(raw, args.scans_root) for raw in args.case]
    if len({case["sequence"] for case in cases}) != len(cases):
        raise SystemExit("diagnostic cases contain duplicate sequences")
    policies = tuple(
        ContactPolicy(args.contact_threshold_m, proximity)
        for proximity in args.proximity_threshold_m
    )
    if len({policy.proximity_threshold_m for policy in policies}) != len(policies):
        raise SystemExit("diagnostic proximity policies must be unique")
    if (
        not np.isfinite(args.minimum_triangle_area_m2)
        or args.minimum_triangle_area_m2 <= 0
    ):
        raise SystemExit("--minimum-triangle-area-m2 must be finite and positive")

    models = load_pinned_easymocap_mano_models(
        easymocap_root=args.easymocap_root,
        gigahands_root=args.gigahands_root,
        mano_left_path=args.mano_left,
        mano_right_path=args.mano_right,
        device="cpu",
    )
    staging.mkdir(parents=True)
    result = {
        "schema": "task316.demo-contact-render-diagnostic/1.0",
        "formal_sample": False,
        "thresholds_frozen": False,
        "cases": [
            _render_case(args, models, case, policies, staging) for case in cases
        ],
    }
    receipt = staging / "receipt.json"
    with receipt.open("x") as destination:
        destination.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(staging, output)
    print(output)


if __name__ == "__main__":
    main()
