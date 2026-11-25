"""Canonical four-file generation and exact analytical reconstruction."""

from __future__ import annotations

import json
import tempfile
from collections import Counter, OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from core.base import (
    CANONICAL_FILES,
    atomic_publish,
    canonical_json,
    compute_sample_fingerprint,
    resolve_clean_commit,
    sha256_bytes,
    sha256_file,
    validate_sample,
)

from . import config
from .geometry import (
    apply_transform,
    construct_scene,
    point_to_polygon_edges,
    polygon_area,
    validate_scene,
)
from .models import Scene
from .render import (
    RenderBundle,
    encoder_identity,
    render_candidate_frames,
    verify_decoded_media,
    write_video,
)


def _rounded(value: float) -> float:
    result = round(float(value), 9)
    return 0.0 if result == -0.0 else result


def _point_json(point: np.ndarray) -> list[float]:
    return [_rounded(value) for value in point]


def _polygon_json(polygon: np.ndarray) -> list[list[float]]:
    return [_point_json(point) for point in polygon]


def _matrix_json(matrix: np.ndarray) -> list[list[float]]:
    return [[_rounded(value) for value in row] for row in matrix]


def _minimum_punch_clearance(scene: Scene, punch_index: int) -> float:
    punch = scene.punches[punch_index]
    by_path = {item.path: item for item in scene.fragments}
    return min(
        point_to_polygon_edges(
            punch.folded_xy,
            apply_transform(
                by_path[layer_path].transforms[-1],
                by_path[layer_path].original_polygon,
            ),
        )
        for layer_path in punch.penetrated_layer_paths_top_to_bottom
    )


def _optional_metadata(scene: Scene, bundle: RenderBundle) -> dict[str, Any]:
    plan = scene.plan
    folds = []
    for fold in scene.folds:
        folds.append(
            {
                "fold_index": fold.fold_index,
                "type": fold.kind,
                "mode": fold.mode,
                "moving_side": "positive" if fold.moving_sign > 0 else "negative",
                "line_normal": _point_json(fold.normal),
                "line_offset": _rounded(fold.offset),
                "crease_segment": _polygon_json(fold.crease_segment),
                "reflection_matrix": _matrix_json(fold.reflection_matrix),
                "pre_footprint": _polygon_json(fold.pre_footprint),
                "post_footprint": _polygon_json(fold.post_footprint),
                "pre_visible_area": _rounded(fold.pre_visible_area),
                "post_visible_area": _rounded(fold.post_visible_area),
            }
        )

    punches = []
    for punch in scene.punches:
        punches.append(
            {
                "punch_index": punch.punch_index,
                "folded_xy": _point_json(punch.folded_xy),
                "total_layer_count": punch.total_layer_count,
                "penetrated_layer_count": punch.penetrated_layer_count,
                "penetration_mode": punch.penetration_mode,
                "penetrated_layer_paths_top_to_bottom": list(
                    punch.penetrated_layer_paths_top_to_bottom
                ),
                "minimum_edge_or_crease_clearance": _rounded(
                    _minimum_punch_clearance(scene, punch.punch_index)
                ),
            }
        )

    analytic_holes = [
        {
            "punch_index": hole.punch_index,
            "layer_path": hole.layer_path,
            "layer_rank_top": hole.layer_rank_top,
            "folded_xy": _point_json(hole.folded_xy),
            "fully_unfolded_xy": _point_json(hole.original_xy),
        }
        for hole in sorted(
            scene.flat_holes,
            key=lambda item: (item.punch_index, item.layer_rank_top, item.layer_path),
        )
    ]
    palette = plan.palette
    payload: dict[str, Any] = {
        "candidate_index": plan.candidate_index,
        "candidate_id": plan.candidate_id,
        "seed": plan.seed,
        "split": plan.split,
        "difficulty": {
            "fold_count": plan.fold_count,
            "punch_count": plan.punch_count,
            "terminal_fold_kind": plan.terminal_fold_kind,
            "penetration_mode": plan.penetration_mode,
        },
        "geometry_version": config.GEOMETRY_VERSION,
        "render_version": config.RENDER_VERSION,
        "paper": {
            "original_polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "front_rgb": list(palette.front_rgb),
            "back_rgb": list(palette.back_rgb),
            "desk_rgb": list(palette.desk_rgb),
            "palette_name": palette.name,
            "hole_radius_paper_units": config.HOLE_RADIUS,
        },
        "folds": folds,
        "punches": punches,
        "analytic_unfolded_holes": analytic_holes,
        "analytic_validation": {
            "folded_visible_area": _rounded(polygon_area(scene.folded_footprint)),
            "minimum_required_visible_area": config.MIN_FOLDED_VISIBLE_AREA,
            "maximum_layer_count_at_each_punch": scene.expected_max_layer_count,
            "expected_final_hole_count": len(scene.flat_holes),
            "expected_final_hole_count_from_penetration_sum": sum(
                punch.penetrated_layer_count for punch in scene.punches
            ),
            "all_layer_stepwise_symmetry_required": plan.penetration_mode == "all_layers",
            "closed_form_inverse_valid": True,
        },
        "media_contract": {
            "width": config.WIDTH,
            "height": config.HEIGHT,
            "fps": config.FPS,
            "pixel_format": "yuv420p",
            "audio": False,
            "input_num_frames": len(bundle.input_frames),
            "target_num_frames": len(bundle.target_frames),
            "target_begins_at_input_end": True,
            "affine_interpolation": "smoothstep between identity/reflection-composed 3x3 matrices",
            "encoder_spec": config.ENCODER_SPEC,
        },
        "input_timeline": list(bundle.input_timeline),
        "target_timeline": list(bundle.target_timeline),
        "render_truth": {
            "input_raw_frames_sha256": bundle.input_raw_frames_sha256,
            "target_raw_frames_sha256": bundle.target_raw_frames_sha256,
            "continuation_boundary_raw_frame_sha256": bundle.boundary_raw_frame_sha256,
        },
    }
    return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def build_metadata(scene: Scene, bundle: RenderBundle, *, commit: str) -> OrderedDict[str, object]:
    metadata: OrderedDict[str, object] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", scene.plan.sample_id),
            (
                "task",
                OrderedDict(
                    [
                        ("id", config.TASK_ID),
                        ("name", config.TASK_NAME),
                        ("modality", "v2v"),
                    ]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", f"{config.TASK_NAME}_procedural"),
                        ("split", scene.plan.split),
                        ("sample_id", scene.plan.candidate_id),
                        ("uri", f"generator://{config.TASK_ID}/{scene.plan.candidate_id}"),
                    ]
                ),
            ),
            (
                "media",
                OrderedDict(
                    [
                        (
                            "input",
                            OrderedDict(
                                [
                                    ("file", "input_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", len(bundle.input_frames)),
                                ]
                            ),
                        ),
                        (
                            "target",
                            OrderedDict(
                                [
                                    ("file", "target_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", len(bundle.target_frames)),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", _optional_metadata(scene, bundle)),
            ("identity", OrderedDict([("sample_fingerprint", "")])),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)  # type: ignore[index]
    return metadata


def reconstruct_candidate(
    candidate_index: int,
    *,
    commit: str,
) -> tuple[Scene, RenderBundle, dict[str, Any]]:
    scene = construct_scene(candidate_index)
    validate_scene(scene)
    bundle = render_candidate_frames(scene)
    metadata = build_metadata(scene, bundle, commit=commit)
    return scene, bundle, metadata


def validate_generated_sample(
    sample_dir: str | Path,
    *,
    candidate_index: int,
    expected_commit: str,
    deep_media: bool,
) -> dict[str, Any]:
    path = Path(sample_dir)
    metadata = validate_sample(
        path,
        expected_commit=expected_commit,
        expected_prompt=config.PROMPT,
    )
    scene, bundle, expected_metadata = reconstruct_candidate(
        candidate_index,
        commit=expected_commit,
    )
    if path.name != scene.plan.sample_id:
        raise ValueError("sample directory does not match canonical candidate mapping")
    if metadata != expected_metadata:
        raise ValueError("metadata does not exactly match reconstructed analytical truth")
    media_result: dict[str, Any] = {"complete_decode": False}
    if deep_media:
        media_result = verify_decoded_media(path, bundle)
    return {
        "sample_id": scene.plan.sample_id,
        "candidate_index": candidate_index,
        "candidate_id": scene.plan.candidate_id,
        "seed": scene.plan.seed,
        "split": scene.plan.split,
        "fold_count": scene.plan.fold_count,
        "punch_count": scene.plan.punch_count,
        "terminal_fold_kind": scene.plan.terminal_fold_kind,
        "penetration_mode": scene.plan.penetration_mode,
        "palette": scene.plan.palette.name,
        "final_hole_count": len(scene.flat_holes),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "payload_bytes": sum((path / name).stat().st_size for name in CANONICAL_FILES),
        "file_sha256": {name: sha256_file(path / name) for name in sorted(CANONICAL_FILES)},
        "media": media_result,
    }


def generate_candidate(
    candidate_index: int,
    *,
    output_root: str | Path,
    commit: str,
    deep_media: bool = True,
) -> dict[str, Any]:
    encoder_identity()
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    expected_path = root / config.sample_id(candidate_index)
    if expected_path.exists():
        result = validate_generated_sample(
            expected_path,
            candidate_index=candidate_index,
            expected_commit=commit,
            deep_media=deep_media,
        )
        result["status"] = "validated-skip"
        return result

    _scene, bundle, metadata = reconstruct_candidate(candidate_index, commit=commit)
    with tempfile.TemporaryDirectory(prefix=f".{expected_path.name}.", dir=root) as temporary_text:
        staging = Path(temporary_text) / expected_path.name
        staging.mkdir()
        write_video(staging / "input_video.mp4", bundle.input_frames)
        write_video(staging / "target_video.mp4", bundle.target_frames)
        (staging / "prompt.txt").write_bytes(config.PROMPT.encode("utf-8"))
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_generated_sample(
            staging,
            candidate_index=candidate_index,
            expected_commit=commit,
            deep_media=deep_media,
        )
        atomic_publish(staging, expected_path)
    result = validate_generated_sample(
        expected_path,
        candidate_index=candidate_index,
        expected_commit=commit,
        deep_media=deep_media,
    )
    result["status"] = "generated"
    return result


def generate_candidates(
    candidate_indices: Sequence[int],
    *,
    output_root: str | Path,
    repository_root: str | Path,
    commit: str | None = None,
    allow_dirty: bool = False,
    deep_media: bool = True,
) -> dict[str, Any]:
    indices = list(candidate_indices)
    if not indices:
        raise ValueError("candidate selection must be non-empty")
    if indices != sorted(set(indices)):
        raise ValueError("candidate indices must be unique and in ascending order")
    if commit is None:
        commit = resolve_clean_commit(repository_root, allow_dirty=allow_dirty)
    if len(commit) != 40:
        raise ValueError("producing commit must be a full Git SHA")
    identity = encoder_identity(require_canonical=not allow_dirty)
    results = [
        generate_candidate(
            index,
            output_root=output_root,
            commit=commit,
            deep_media=deep_media,
        )
        for index in indices
    ]
    fingerprints = [item["sample_fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("generated selection contains duplicate logical fingerprints")
    inventory_rows = [
        {
            "sample_id": item["sample_id"],
            "file_sha256": item["file_sha256"],
            "payload_bytes": item["payload_bytes"],
        }
        for item in results
    ]
    strata = {
        "fold_count": dict(sorted(Counter(str(item["fold_count"]) for item in results).items())),
        "punch_count": dict(sorted(Counter(str(item["punch_count"]) for item in results).items())),
        "terminal_fold_kind": dict(
            sorted(Counter(str(item["terminal_fold_kind"]) for item in results).items())
        ),
        "penetration_mode": dict(
            sorted(Counter(str(item["penetration_mode"]) for item in results).items())
        ),
        "palette": dict(sorted(Counter(str(item["palette"]) for item in results).items())),
        "split": dict(sorted(Counter(str(item["split"]) for item in results).items())),
    }
    return {
        "schema": "task406-generation-report/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": commit,
        "candidate_indices": indices,
        "candidate_order": "ascending",
        "sample_count": len(results),
        "payload_object_count": len(results) * 4,
        "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
        "inventory_digest": sha256_bytes(canonical_json(inventory_rows)),
        "unique_fingerprint_count": len(set(fingerprints)),
        "status_counts": dict(sorted(Counter(str(item["status"]) for item in results).items())),
        "strata": strata,
        "runtime_encoder_identity": identity,
        "samples": results,
        "valid": True,
    }
