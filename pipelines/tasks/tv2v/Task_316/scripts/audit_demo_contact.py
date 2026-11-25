#!/usr/bin/env python3
"""Run reproducible canonical-mesh contact smoke checks on licensed builder inputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.contact import build_static_object_distance_context  # noqa: E402
from src.pipeline.mano import (  # noqa: E402
    EASYMOCAP_REVISION,
    GIGAHANDS_REVISION,
    MANO_MODEL_SHA256,
    build_bimanual_frame_index,
    load_pinned_easymocap_mano_models,
    reconstruct_mano_mesh_sequence,
)
from src.pipeline.object_mesh import load_geometry_only_obj  # noqa: E402
from src.pipeline.object_pose import (  # noqa: E402
    interpolate_object_transforms,
    load_object_pose_track,
)

SEQUENCE_PATTERN = re.compile(r"^(p\d{2,3}-[a-z0-9_-]+)-(\d{4})$")
EXPLORATORY_BINS_M = (0.0, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05)
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-root", type=Path, required=True)
    parser.add_argument("--scans-root", type=Path, required=True)
    parser.add_argument("--easymocap-root", type=Path, required=True)
    parser.add_argument("--gigahands-root", type=Path, required=True)
    parser.add_argument("--mano-left", type=Path, required=True)
    parser.add_argument("--mano-right", type=Path, required=True)
    parser.add_argument(
        "--track",
        action="append",
        required=True,
        metavar="DEMO_SEQUENCE=SCAN_RELATIVE_OBJ",
    )
    parser.add_argument("--minimum-triangle-area-m2", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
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


def _parse_track(raw: str, scans_root: Path):
    if raw.count("=") != 1:
        raise ValueError(f"track must be DEMO_SEQUENCE=SCAN_RELATIVE_OBJ: {raw!r}")
    sequence_name, relative_mesh = raw.split("=", 1)
    match = SEQUENCE_PATTERN.fullmatch(sequence_name)
    if match is None:
        raise ValueError(f"invalid demo sequence name: {sequence_name!r}")
    return (
        sequence_name,
        int(match.group(2)),
        relative_mesh,
        _contained_file(scans_root, relative_mesh),
    )


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse JSON: {path}") from exc


def _parameters(raw, side: str):
    if not isinstance(raw, dict) or side not in raw or not isinstance(raw[side], dict):
        raise ValueError(f"MANO parameter JSON has no {side} object")
    return {name: np.asarray(values) for name, values in raw[side].items()}


def _summary(rows):
    distances = np.asarray(
        [row["minimum_distance_m"] for row in rows], dtype=np.float64
    )
    intersections = np.asarray([row["intersects"] for row in rows], dtype=bool)
    return {
        "query_count": len(rows),
        "intersection_count": int(intersections.sum()),
        "distance_quantiles_m": {
            f"q{int(quantile * 100):02d}": float(np.quantile(distances, quantile))
            for quantile in QUANTILES
        },
        "counts_at_or_below_exploratory_distance_m": {
            format(boundary, ".3f"): int(np.count_nonzero(distances <= boundary))
            for boundary in EXPLORATORY_BINS_M
        },
    }


def _audit_track(args, models, track_spec):
    sequence_name, sequence_id, relative_mesh, mesh_path = track_spec
    sequence_key = f"{sequence_id:03d}"
    hand_root = args.demo_root / "hand_pose" / sequence_name
    object_root = args.demo_root / "object_pose" / sequence_name
    parameters_raw = _load_json(hand_root / "params" / f"{sequence_key}.json")
    left_parameters = _parameters(parameters_raw, "left")
    right_parameters = _parameters(parameters_raw, "right")
    left_frames = _load_json(
        hand_root / "keypoints_3d" / sequence_key / "chosen_frames_left.json"
    )
    right_frames = _load_json(
        hand_root / "keypoints_3d" / sequence_key / "chosen_frames_right.json"
    )
    frame_index = build_bimanual_frame_index(
        left_frames,
        right_frames,
        left_parameters,
        right_parameters,
    )
    hands = {
        "left": reconstruct_mano_mesh_sequence("left", left_parameters, models.left),
        "right": reconstruct_mano_mesh_sequence(
            "right", right_parameters, models.right
        ),
    }
    object_track = load_object_pose_track(object_root / "pose" / "optimized_pose.json")
    common_entries = tuple(
        entry
        for entry in frame_index.entries
        if object_track.frames[0] <= entry.frame <= object_track.frames[-1]
    )
    if not common_entries:
        raise ValueError(f"no common MANO/object frames for {sequence_name}")
    transforms = interpolate_object_transforms(
        object_track,
        [entry.frame for entry in common_entries],
    )
    object_mesh = load_geometry_only_obj(mesh_path)
    context = build_static_object_distance_context(
        object_mesh.vertices,
        object_mesh.faces,
        minimum_triangle_area_m2=args.minimum_triangle_area_m2,
    )

    rows = []
    for transform_index, entry in enumerate(common_entries):
        for side in ("left", "right"):
            parameter_index = getattr(entry, f"{side}_index")
            if parameter_index is None:
                continue
            result = context.measure(
                hands[side].vertices[parameter_index],
                hands[side].faces,
                transforms.rotations[transform_index],
                transforms.translations[transform_index],
                minimum_triangle_area_m2=args.minimum_triangle_area_m2,
                include_hand_to_object=False,
                include_object_to_hand=False,
            )
            rows.append(
                {
                    "frame": entry.frame,
                    "side": side,
                    "minimum_distance_m": result.minimum_distance_m,
                    "signed_minimum_distance_m": result.signed_minimum_distance_m,
                    "intersects": result.intersects,
                    "nearest_hand_face_index": result.nearest_hand_face_index,
                    "nearest_object_face_index": result.nearest_object_face_index,
                    "intersection_point_count": len(
                        result.intersection_points_object_local_m
                    ),
                    "hand_intersection_face_count": len(
                        result.hand_intersection_face_indices
                    ),
                    "object_intersection_face_count": len(
                        result.object_intersection_face_indices
                    ),
                }
            )
    if not rows:
        raise ValueError(f"no present-hand contact queries for {sequence_name}")
    smallest = sorted(
        rows, key=lambda row: (row["minimum_distance_m"], row["frame"], row["side"])
    )[:20]
    side_rows = {
        side: [row for row in rows if row["side"] == side] for side in ("left", "right")
    }
    return {
        "sequence": sequence_name,
        "scan_relative_obj": relative_mesh,
        "scan_obj_sha256": object_mesh.sha256,
        "scan_vertex_count": len(object_mesh.vertices),
        "scan_face_count": len(object_mesh.faces),
        "object_sparse_frame_count": len(object_track.frames),
        "object_frame_range": [object_track.frames[0], object_track.frames[-1]],
        "bimanual_union_frame_count": len(frame_index.entries),
        "common_frame_count": len(common_entries),
        "summary": _summary(rows),
        "left": _summary(side_rows["left"]),
        "right": _summary(side_rows["right"]),
        "smallest_distances": smallest,
    }


def main():
    args = parse_args()
    if (
        not np.isfinite(args.minimum_triangle_area_m2)
        or args.minimum_triangle_area_m2 <= 0
    ):
        raise SystemExit("--minimum-triangle-area-m2 must be finite and positive")
    output = args.output.resolve()
    part = output.with_name(output.name + ".part")
    if output.exists() or part.exists():
        raise SystemExit(f"refusing to overwrite audit output or partial: {output}")
    track_specs = [_parse_track(raw, args.scans_root) for raw in args.track]
    names = [spec[0] for spec in track_specs]
    if len(set(names)) != len(names):
        raise SystemExit("--track contains duplicate demo sequences")

    models = load_pinned_easymocap_mano_models(
        easymocap_root=args.easymocap_root,
        gigahands_root=args.gigahands_root,
        mano_left_path=args.mano_left,
        mano_right_path=args.mano_right,
        device="cpu",
    )
    result = {
        "schema": "task316.demo-canonical-contact-audit/1.0",
        "easymocap_revision": EASYMOCAP_REVISION,
        "gigahands_revision": GIGAHANDS_REVISION,
        "mano_model_sha256": MANO_MODEL_SHA256,
        "minimum_triangle_area_m2": args.minimum_triangle_area_m2,
        "classification_thresholds_frozen": False,
        "tracks": [_audit_track(args, models, spec) for spec in track_specs],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with part.open("x") as destination:
        json.dump(result, destination, indent=2, sort_keys=True)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(part, output)
    print(output)


if __name__ == "__main__":
    main()
