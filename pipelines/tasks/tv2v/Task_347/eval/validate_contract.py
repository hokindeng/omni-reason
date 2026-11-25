#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CAMERA_NAMES,
    CLASS_COLORS,
    EXPECTED_CANDIDATE_COUNT,
    OBSERVED_BACKGROUND,
    PIPELINE_VERSION,
    TARGET_PROVENANCE,
    WINDOW_STRIDE,
)
from src.pipeline.geometry import camera_frustum_mask, world_to_camera  # noqa: E402
from src.pipeline.media import (  # noqa: E402
    MediaAudit,
    _bev_frame,
    audit_round_trip,
    decode_frame_count,
    encode_rgb_frames,
)
from src.pipeline.pipeline import TaskPipeline  # noqa: E402
from src.pipeline.prompt import prompt_for_camera, prompt_sha256  # noqa: E402
from src.pipeline.source import Candidate, inventory  # noqa: E402


IDENTITY_POSE = {
    "heading": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
}


def test_geometry() -> None:
    points = np.array([[0.0, 0.0, 10.0], [20.0, 0.0, 10.0], [0.0, 0.0, -1.0]])
    observed = world_to_camera(points, IDENTITY_POSE)
    if not np.array_equal(points, observed):
        raise AssertionError("Identity pose must preserve coordinates")
    mask = camera_frustum_mask(
        points,
        IDENTITY_POSE,
        {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0},
        image_width=100,
        image_height=100,
    )
    if mask.tolist() != [True, False, False]:
        raise AssertionError(f"Unexpected frustum mask: {mask.tolist()}")


def test_prompt_contract() -> None:
    camera_labels = {
        "front_camera": "front camera",
        "front_left_camera": "front-left camera",
        "front_right_camera": "front-right camera",
    }
    for camera_name, camera_label in camera_labels.items():
        prompt = prompt_for_camera(camera_name)
        if not prompt.isascii():
            raise AssertionError("Canonical Prompt must be English/ASCII")
        required = (
            f"PandaSet {camera_label} driving video",
            "input-camera-observed static structure",
            "do not fill or infer unobserved regions",
            "Sidewalk cyan-blue",
            "no retained static observation in black",
            "vehicle forward pointing toward the top",
        )
        missing = [phrase for phrase in required if phrase not in prompt]
        if missing:
            raise AssertionError(f"Prompt scope drifted; missing phrases: {missing}")
        if len(prompt_sha256(camera_name)) != 64:
            raise AssertionError("Prompt digest must be SHA-256")


def test_bev_palette() -> None:
    points = np.array([[0.0, 0.0, 10.0], [2.0, 0.0, 10.0], [-2.0, 0.0, 10.0]])
    labels = np.array([7, 8, 42], dtype=np.int16)
    frame, observed, selected = _bev_frame(points, labels, IDENTITY_POSE)
    if observed <= selected or selected <= 0:
        raise AssertionError("Observed/selected BEV support is inconsistent")
    colors = {tuple(int(value) for value in row) for row in frame.reshape(-1, 3)}
    for expected in ((0, 0, 0), OBSERVED_BACKGROUND, CLASS_COLORS[7], CLASS_COLORS[8]):
        if expected not in colors:
            raise AssertionError(f"Missing required BEV color: {expected}")


def test_metadata_identity() -> None:
    metadata = {
        "schema_version": "1.2",
        "sample_id": "Task_347_temporal_road_structure_bev_reconstruction_000000001",
        "task": {
            "id": "Task_347",
            "name": "temporal_road_structure_bev_reconstruction",
            "modality": "v2v",
        },
        "source": {
            "dataset": "PandaSet",
            "split": "all",
            "sample_id": "001:front_camera:00-39",
            "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/example.zip#pandaset/001",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": 640,
                "height": 360,
                "fps": 10.0,
                "num_frames": 40,
            },
            "target": {
                "file": "target_video.mp4",
                "width": 512,
                "height": 512,
                "fps": 10.0,
                "num_frames": 40,
            },
        },
        "pipeline": {"name": "task347", "version": "0.1.0", "commit": "a" * 40},
        "optional": {"camera": "front_camera", "window_start": 0},
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, expected_commit="a" * 40, require_1_2=True)
    original = metadata["identity"]["sample_fingerprint"]
    metadata["pipeline"]["version"] = "9.9.9"
    metadata["pipeline"]["commit"] = "b" * 40
    if compute_sample_fingerprint(metadata) != original:
        raise AssertionError("Pipeline provenance must not alter logical identity")
    metadata["source"]["sample_id"] = "001:front_left_camera:00-39"
    if compute_sample_fingerprint(metadata) == original:
        raise AssertionError("Source-camera drift must alter logical identity")


def test_target_provenance_contract() -> None:
    pipeline = object.__new__(TaskPipeline)
    pipeline.generation_commit = "a" * 40
    candidate = Candidate(
        index=1,
        sequence_id="001",
        camera_name="front_camera",
        window_start=0,
        sequence_root=Path("unused"),
    )
    audit = MediaAudit(
        camera_to_lidar_indices=tuple(range(40)),
        camera_to_heading_indices=tuple(range(40)),
        max_time_delta_seconds=0.05,
        max_heading_time_delta_seconds=0.0,
        visible_point_count=100,
        selected_class_point_counts={class_id: 1 for class_id in CLASS_COLORS},
        observed_cell_fraction_final=0.1,
        selected_cell_fraction_final=0.05,
    )
    metadata = pipeline._metadata(candidate, audit)
    provenance = metadata["optional"].get("target_provenance")
    if provenance is not None:
        raise AssertionError(
            "Sample Metadata must not repeat task-wide target provenance"
        )
    inventory = TaskPipeline.inventory_report((candidate,))
    provenance = inventory.get("target_provenance")
    if provenance != TARGET_PROVENANCE:
        raise AssertionError("Task inventory target provenance drifted")
    if provenance["pair_type"] != "offline-derived-not-native":
        raise AssertionError("Target must not claim a native PandaSet pair")
    if provenance["dense_ground_truth"] or provenance["dynamic_occupancy_included"]:
        raise AssertionError(
            "Sparse static target must not claim dense or dynamic occupancy"
        )
    if metadata["pipeline"]["version"] != PIPELINE_VERSION:
        raise AssertionError(
            "Output-contract revision requires the current pipeline version"
        )


def test_media_round_trip(ffmpeg: str) -> None:
    input_frame = np.full((360, 640, 3), (90, 120, 150), dtype=np.uint8)
    target_frame = np.zeros((512, 512, 3), dtype=np.uint8)
    target_frame[100:400, 100:400] = OBSERVED_BACKGROUND
    target_frame[220:292, 250:262] = CLASS_COLORS[8]
    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "input.mp4"
        target_path = Path(directory) / "target.mp4"
        encode_rgb_frames([input_frame] * 2, input_path, ffmpeg=ffmpeg, crf=18)
        encode_rgb_frames([target_frame] * 2, target_path, ffmpeg=ffmpeg, crf=10)
        if decode_frame_count(input_path, ffmpeg=ffmpeg, width=640, height=360) != 2:
            raise AssertionError("Encoded frame count differs")
        psnr, mismatch = audit_round_trip(
            [input_frame] * 2,
            [target_frame] * 2,
            input_path,
            target_path,
            ffmpeg=ffmpeg,
        )
        if psnr < 30.0 or mismatch > 0.001:
            raise AssertionError("Media round-trip quality contract failed")


def test_selection_and_validation_prefix() -> None:
    candidates = tuple(
        Candidate(
            index=index,
            sequence_id="001",
            camera_name=camera_name,
            window_start=0,
            sequence_root=Path("unused"),
        )
        for index, camera_name in enumerate(CAMERA_NAMES, start=1)
    )
    first_two = TaskPipeline.select(
        candidates,
        num_samples=2,
        sample_indices=None,
        all_samples=False,
    )
    if [candidate.index for candidate in first_two] != [1, 2]:
        raise AssertionError("First-N selection drifted")
    chosen = TaskPipeline.select(
        candidates,
        num_samples=None,
        sample_indices=(1, 3),
        all_samples=False,
    )
    if [candidate.index for candidate in chosen] != [1, 3]:
        raise AssertionError("Explicit canonical selection drifted")
    run_id = "a" * 64
    bucket, prefix = TaskPipeline._parse_validation_uri(
        "s3://__OMNI_TV2V_BUCKET__/validation/Task_347_temporal_road_structure_bev_reconstruction/"
        f"runs/{run_id}/gate-b/",
        run_id,
    )
    if bucket != "__OMNI_TV2V_BUCKET__" or not prefix.endswith(f"runs/{run_id}/gate-b/"):
        raise AssertionError("Validation prefix parsing drifted")


def test_candidate_inventory() -> None:
    candidates = inventory(Path("unused"))
    if len(candidates) != EXPECTED_CANDIDATE_COUNT or EXPECTED_CANDIDATE_COUNT != 1_140:
        raise AssertionError(f"Expected 1,140 candidates, observed {len(candidates)}")
    if WINDOW_STRIDE != 10:
        raise AssertionError(f"Expected ten-frame stride, observed {WINDOW_STRIDE}")
    expected_prefix = [
        "001:front_camera:00-39",
        "001:front_left_camera:00-39",
        "001:front_right_camera:00-39",
        "001:front_camera:10-49",
    ]
    if [candidate.stable_key for candidate in candidates[:4]] != expected_prefix:
        raise AssertionError("Canonical multi-camera candidate order drifted")
    if candidates[-1].stable_key != "158:front_right_camera:40-79":
        raise AssertionError("Canonical final candidate drifted")
    report = TaskPipeline.inventory_report(candidates)
    if report["candidates_per_camera"] != {
        camera_name: 380 for camera_name in CAMERA_NAMES
    }:
        raise AssertionError("Per-camera candidate distribution drifted")


def main() -> int:
    import imageio_ffmpeg

    checks = {
        "geometry": test_geometry,
        "prompt-contract": test_prompt_contract,
        "bev-palette": test_bev_palette,
        "metadata-identity": test_metadata_identity,
        "target-provenance-contract": test_target_provenance_contract,
        "media-round-trip": lambda: test_media_round_trip(
            imageio_ffmpeg.get_ffmpeg_exe()
        ),
        "selection-validation-prefix": test_selection_and_validation_prefix,
        "candidate-inventory": test_candidate_inventory,
    }
    results: dict[str, str] = {}
    for name, check in checks.items():
        check()
        results[name] = "PASS"
    print(
        json.dumps(
            {"schema": "task347-contract-check/1", "checks": results}, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
