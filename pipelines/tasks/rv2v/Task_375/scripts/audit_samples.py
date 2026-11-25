#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterator

import imageio_ffmpeg
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import probe_video, sha256_file, validate_sample  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BASE_FPS,
    MAX_DURATION_SECONDS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    FAMILY_COUNTS,
    PROMPT,
    PROMPT_HEIGHT,
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    SCENE_HEIGHT,
    SOURCE_ARCHIVE_SHA256,
    STATUS_HEIGHT,
    VIMA_BENCH_COMMIT,
    VIMA_BENCH_ARCHIVE_SHA256,
    output_frame_rate,
    phase_labels,
)
from src.pipeline.pipeline import (  # noqa: E402
    load_eligible_population,
    load_population_inventory,
    load_selection,
    load_source_manifest,
)


def frames(path: Path) -> tuple[dict, Iterator[bytes]]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    return metadata, reader


def native_timeline_metrics(
    scenes: list[np.ndarray], selected_capture_indices: list[int]
) -> dict[str, int]:
    """Prove that every decoded frame maps one-to-one to a native capture."""

    frame_count = len(scenes)
    if selected_capture_indices != list(range(frame_count)):
        raise ValueError("selected capture index timeline is not complete and contiguous")
    return {
        "decoded_native_capture_count": frame_count,
        "decoded_artificial_repeat_slots": 0,
        "decoded_dropped_capture_slots": 0,
        "decoded_interpolated_slots": 0,
    }


def compare_media(
    input_path: Path,
    target_path: Path,
    *,
    selected_capture_indices: list[int],
) -> dict[str, float | int]:
    input_meta, input_frames = frames(input_path)
    target_meta, target_frames = frames(target_path)
    if input_meta["size"] != (OUTPUT_WIDTH, OUTPUT_HEIGHT):
        raise ValueError("Input geometry mismatch")
    if target_meta["size"] != (OUTPUT_WIDTH, OUTPUT_HEIGHT):
        raise ValueError("Target geometry mismatch")
    preserved_error = 0
    preserved_values = 0
    panel_difference = 0
    panel_values = 0
    scene_hashes: set[str] = set()
    scenes: list[np.ndarray] = []
    decoded = 0
    for input_bytes, target_bytes in zip(input_frames, target_frames):
        input_rgb = np.frombuffer(input_bytes, dtype=np.uint8).reshape(
            OUTPUT_HEIGHT, OUTPUT_WIDTH, 3
        )
        target_rgb = np.frombuffer(target_bytes, dtype=np.uint8).reshape(
            OUTPUT_HEIGHT, OUTPUT_WIDTH, 3
        )
        difference = np.abs(
            input_rgb[:SCENE_HEIGHT].astype(np.int16)
            - target_rgb[:SCENE_HEIGHT].astype(np.int16)
        )
        preserved_error += int(difference.sum())
        preserved_values += int(difference.size)
        panel = np.abs(
            input_rgb[-STATUS_HEIGHT:].astype(np.int16)
            - target_rgb[-STATUS_HEIGHT:].astype(np.int16)
        )
        panel_difference += int(panel.sum())
        panel_values += int(panel.size)
        scene = input_rgb[:SCENE_HEIGHT]
        scene_hashes.add(hashlib.sha256(scene.tobytes()).hexdigest())
        scenes.append(scene.copy())
        decoded += 1
    if decoded != len(selected_capture_indices):
        raise ValueError("decoded frame count mismatch")
    return {
        "decoded_frames": decoded,
        "decoded_unique_scene_frames": len(scene_hashes),
        "preserved_scene_mae": preserved_error / preserved_values,
        "bottom_panel_difference_mae": panel_difference / panel_values,
        **native_timeline_metrics(scenes, selected_capture_indices),
    }


def reference_image_pixel_sha256(path: Path) -> str:
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG" or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Reference must be a single RGB PNG image")
        if image.size != (REFERENCE_WIDTH, REFERENCE_HEIGHT):
            raise ValueError("Reference image geometry mismatch")
        return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Task 375 real VIMA-Data samples")
    parser.add_argument("sample_root", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=ROOT / "eval" / "2026-09-01_gate-b-selection.json",
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "source_manifests" / "2026-09-01_vima-data.json",
    )
    parser.add_argument(
        "--population-inventory",
        type=Path,
        default=ROOT / "source_manifests" / "2026-09-01_vima-data-population.json.gz",
    )
    parser.add_argument(
        "--eligible-population",
        type=Path,
        default=(
            ROOT
            / "source_manifests"
            / "2026-09-03_vima-data-fresh-replay-eligible.json.gz"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source_manifest = load_source_manifest(args.source_manifest)
    population_inventory = load_population_inventory(args.population_inventory)
    eligible_population = load_eligible_population(
        args.eligible_population,
        source_manifest=source_manifest,
        population_inventory=population_inventory,
    )
    selection = load_selection(
        args.selection_file,
        population_inventory,
        eligible_population,
    )
    entries = sorted(args.sample_root.iterdir(), key=lambda path: path.name)
    if any(not path.is_dir() for path in entries):
        raise ValueError("sample root contains an unexpected non-directory entry")
    directories = entries
    expected_ids = [record["sample_id"] for record in selection]
    if [directory.name for directory in directories] != expected_ids:
        raise ValueError("sample directory set/order does not match the frozen Gate B selection")

    records = []
    fingerprints: set[str] = set()
    for directory, selected in zip(directories, selection):
        metadata = validate_sample(directory, expected_commit=args.expected_commit)
        if metadata["task"] != {
            "id": "Task_375",
            "name": "prompt_conditioned_robot_subgoal_progress_visualization",
            "modality": "rv2v",
        }:
            raise ValueError("Task/modality mismatch")
        expected_source_id = f"{selected['family']}/{selected['trajectory_id']}"
        if metadata["source"]["sample_id"] != expected_source_id:
            raise ValueError("source pairing mismatch")
        optional = metadata["optional"]
        source_identity = optional["source_identity"]
        trajectory = optional["trajectory"]
        temporal = optional["temporal_mapping"]
        annotation = optional["annotation"]
        runtime = optional["replay_runtime"]
        if source_identity["archive_sha256"] != SOURCE_ARCHIVE_SHA256:
            raise ValueError("source archive identity mismatch")
        if (
            source_identity["eligible_population_inventory_sha256"]
            != source_manifest["eligibility_inventory"]["file_sha256"]
            or source_identity["eligible_population_inventory_digest"]
            != eligible_population["inventory_digest"]
        ):
            raise ValueError("eligible population identity mismatch")
        if trajectory["population_ordinal"] != selected["population_ordinal"]:
            raise ValueError("population ordinal mismatch")
        if trajectory["eligible_population_ordinal"] != selected[
            "eligible_population_ordinal"
        ]:
            raise ValueError("eligible population ordinal mismatch")
        if (
            not trajectory["oracle_replay_success"]
            or not trajectory["prompt_match"]
            or not trajectory["prompt_assets_match"]
            or not trajectory["scene_metadata_match"]
        ):
            raise ValueError("oracle replay, prompt assets, or scene metadata binding failed")
        if runtime["vima_bench_commit"] != VIMA_BENCH_COMMIT:
            raise ValueError("VimaBench runtime mismatch")
        if runtime["vima_bench_archive_sha256"] != VIMA_BENCH_ARCHIVE_SHA256:
            raise ValueError("VimaBench source archive mismatch")
        if not runtime["released_xyz_actions_preserved"]:
            raise ValueError("released actions were not preserved")
        if (
            runtime["source_prompt_assets_sha256"]
            != runtime["replay_prompt_assets_sha256"]
            or runtime["source_scene_metadata_sha256"]
            != runtime["replay_scene_metadata_sha256"]
        ):
            raise ValueError("source/replay semantic identity digest mismatch")
        if optional["gate_b_selection"] != {
            "oracle_action_count": selected["oracle_action_count"],
            "expected_restore_action_index": selected["expected_restore_action_index"],
            "strata": selected["strata"],
            "selection_reason": selected["selection_reason"],
        }:
            raise ValueError("selection evidence mismatch")
        expected_phase_labels = phase_labels(
            selected["family"],
            trajectory["oracle_action_count"],
            restore_action_index=annotation["restore_action_index"],
        )
        if annotation["phase_labels"] != list(expected_phase_labels):
            raise ValueError("phase-label mismatch")
        selected_phases = temporal["selected_phase_indices"]
        frame_count = temporal["raw_capture_count"]
        phase_count = len(expected_phase_labels)
        if len(selected_phases) != frame_count or selected_phases != sorted(selected_phases):
            raise ValueError("phase timeline is not a complete monotonic capture sequence")
        action_stages = annotation["action_stage_indices"]
        if (
            len(action_stages) != trajectory["oracle_action_count"]
            or action_stages != sorted(action_stages)
            or any(stage < 0 or stage >= phase_count for stage in action_stages)
        ):
            raise ValueError("action-to-semantic-stage mapping is invalid")
        expected_visible_phases = sorted(set(action_stages + [phase_count]))
        if sorted(set(selected_phases)) != expected_visible_phases:
            raise ValueError("phase timeline does not cover every observed semantic stage plus completion")
        if temporal["selected_frame_count"] != frame_count:
            raise ValueError("selection did not retain every native capture")
        selected_capture_indices = temporal["selected_capture_indices"]
        if selected_capture_indices != list(range(frame_count)):
            raise ValueError("selected capture index timeline is not complete and contiguous")
        if any(
            temporal[field] != 0
            for field in (
                "repeated_frame_slots",
                "dropped_frame_slots",
                "interpolated_frame_slots",
            )
        ):
            raise ValueError("native capture timeline contains an artificial edit")
        if sum(annotation["phase_frame_counts"].values()) != frame_count:
            raise ValueError("phase frame-count accounting mismatch")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError("Prompt bytes drifted")

        reference_path = directory / "reference" / "reference_image.png"
        input_media = probe_video(directory / "input_video.mp4")
        target_media = probe_video(directory / "target_video.mp4")
        expected_fps = float(output_frame_rate(frame_count))
        expected_media = {
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": expected_fps,
            "num_frames": frame_count,
        }
        for observed_media in (input_media, target_media):
            if (
                observed_media["width"] != expected_media["width"]
                or observed_media["height"] != expected_media["height"]
                or observed_media["num_frames"] != expected_media["num_frames"]
                or abs(observed_media["fps"] - expected_media["fps"]) > 1e-6
            ):
                raise ValueError("media geometry/timing mismatch")
        if metadata["media"]["input"] != {"file": "input_video.mp4", **expected_media}:
            raise ValueError("Input metadata geometry/timing mismatch")
        if metadata["media"]["target"] != {"file": "target_video.mp4", **expected_media}:
            raise ValueError("Target metadata geometry/timing mismatch")
        if frame_count / expected_fps > MAX_DURATION_SECONDS + 1e-9:
            raise ValueError("media exceeds the ten-second playback cap")
        if expected_fps < BASE_FPS:
            raise ValueError("media geometry/timing mismatch")
        expected_reference = {
            "width": REFERENCE_WIDTH,
            "height": REFERENCE_HEIGHT,
        }
        reference_pixel_sha256 = reference_image_pixel_sha256(reference_path)
        rendering = optional["rendering"]
        if reference_pixel_sha256 != rendering["reference_image_pixel_sha256"]:
            raise ValueError("Reference image pixels disagree with generation metadata")
        if reference_pixel_sha256 != rendering["prompt_panel_pixel_sha256"]:
            raise ValueError("Reference image does not equal the resolved prompt panel")
        reference_metadata = metadata["reference"]["assets"]
        if reference_metadata != [
            {
                "path": "reference/reference_image.png",
                "mime_type": "image/png",
                "bytes": reference_path.stat().st_size,
                "sha256": sha256_file(reference_path),
                "properties": expected_reference,
            }
        ]:
            raise ValueError("Reference inventory or identity mismatch")
        media_comparison = compare_media(
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            selected_capture_indices=selected_capture_indices,
        )
        if media_comparison["preserved_scene_mae"] > 5.0:
            raise ValueError("Target changed the robot scene")
        if media_comparison["bottom_panel_difference_mae"] < 0.5:
            raise ValueError("Target bottom status annotation is not materially visible")
        if media_comparison["decoded_native_capture_count"] != frame_count:
            raise ValueError("decoded native capture count disagrees with metadata")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        fingerprints.add(fingerprint)
        records.append(
            {
                "sample_id": directory.name,
                "source_sample_id": expected_source_id,
                "population_ordinal": selected["population_ordinal"],
                "strata": selected["strata"],
                "seed": trajectory["seed"],
                "oracle_action_count": trajectory["oracle_action_count"],
                "input_sha256": sha256_file(directory / "input_video.mp4"),
                "target_sha256": sha256_file(directory / "target_video.mp4"),
                "reference_sha256": sha256_file(reference_path),
                "reference_image_pixel_sha256": reference_pixel_sha256,
                "sample_fingerprint": fingerprint,
                "raw_capture_count": temporal["raw_capture_count"],
                "unique_scene_count": temporal["unique_scene_count"],
                "phase_aware_unique_state_count": temporal[
                    "phase_aware_unique_state_count"
                ],
                "selected_unique_scene_count": temporal["selected_unique_scene_count"],
                "selected_unique_annotated_state_count": temporal[
                    "selected_unique_annotated_state_count"
                ],
                "repeated_frame_slots": temporal["repeated_frame_slots"],
                "naturally_repeated_scene_slots": temporal[
                    "naturally_repeated_scene_slots"
                ],
                "fps": expected_fps,
                "duration_seconds": frame_count / expected_fps,
                **media_comparison,
            }
        )

    result = {
        "schema": "task375-formal-validation-audit/5",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "payload_object_count": len(records) * 5,
        "frame_count_range": [
            min(record["raw_capture_count"] for record in records),
            max(record["raw_capture_count"] for record in records),
        ],
        "duration_seconds_range": [
            min(record["duration_seconds"] for record in records),
            max(record["duration_seconds"] for record in records),
        ],
        "all_main_frame_slots_used": True,
        "native_timeline_policy": "all replay captures retained one-to-one; no drop, artificial repeat, reorder, or interpolation; playback capped at ten seconds by frame rate",
        "reference_policy": "the resolved multimodal prompt is stored once as a lossless RGB PNG image independent of the variable-length Input and Target streams",
        "family_counts": {
            family: sum(record["source_sample_id"].startswith(family + "/") for record in records)
            for family in FAMILY_COUNTS
        },
        "records": records,
        "valid": True,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        payload = rendered.encode("utf-8")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            if args.output.read_bytes() != payload:
                raise FileExistsError(
                    f"refusing to overwrite a different audit: {args.output}"
                )
        else:
            try:
                with args.output.open("xb") as stream:
                    stream.write(payload)
            except FileExistsError:
                if args.output.read_bytes() != payload:
                    raise
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
