from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from core.base import validate_sample_directory
from src.pipeline.cardiac import analyze_masks
from src.pipeline.config import INPUT_SIZE, REFERENCE_PATH, TASK_ID, TASK_NAME
from src.pipeline.inference import SegmentationResult
from src.pipeline.media import inspect_video, sha256_file
from src.pipeline.pipeline import generate_sample
from src.pipeline.render import build_input_frames, build_reference_frames, build_target_frames
from src.pipeline.source import (
    Candidate,
    accepted_candidates,
    canonical_json_sha256,
    interpret_publisher_geometry,
    load_feasibility_census,
    select_candidates,
)

COMMIT = "a" * 40


def synthetic_frames() -> np.ndarray:
    frames = np.zeros((192, 112, 112, 3), dtype=np.uint8)
    y, x = np.mgrid[:112, :112]
    for index in range(192):
        radius = 25 + 6 * np.cos(2 * np.pi * index / 32)
        echo = np.clip(24 + 150 * np.exp(-((x - 56) ** 2 + (y - 56) ** 2) / (2 * radius**2)), 0, 255)
        frames[index] = np.repeat(echo[:, :, None], 3, axis=2).astype(np.uint8)
    return frames


def synthetic_masks() -> np.ndarray:
    masks = np.zeros((192, 112, 112), dtype=bool)
    y, x = np.mgrid[:112, :112]
    for index in range(192):
        radius = 23 + 7 * np.cos(2 * np.pi * index / 32)
        masks[index] = (x - 56) ** 2 + (y - 56) ** 2 <= radius**2
    return masks


def write_avi(path: Path, frames: np.ndarray) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (112, 112)
    )
    if not writer.isOpened():
        raise RuntimeError("cannot create synthetic AVI")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def candidate(ordinal: int = 0, ef: float = 42.0) -> Candidate:
    return Candidate(
        ordinal=ordinal,
        file_name=f"sample_{ordinal:06d}.avi",
        ef=ef,
        split="TRAIN",
        frame_height=112,
        frame_width=112,
        declared_fps=32.0,
        declared_frames=192,
    )


class Task616Tests(unittest.TestCase):
    def test_published_geometry_discrepancy_is_narrowly_interpreted(self) -> None:
        row = {"FrameHeight": "192", "FrameWidth": "112", "NumberOfFrames": "8"}
        self.assertEqual(interpret_publisher_geometry(row), (112, 112, 192))
        corrected = {
            "FrameHeight": "112",
            "FrameWidth": "112",
            "NumberOfFrames": "192",
        }
        self.assertEqual(interpret_publisher_geometry(corrected), (112, 112, 192))

    def test_all_rendered_roles_have_one_geometry_and_reference_has_no_labels(self) -> None:
        frames = synthetic_frames()
        masks = synthetic_masks()
        analysis = analyze_masks(masks, np.full(192, 0.96, np.float32))
        input_frames = build_input_frames(frames)
        reference_frames = build_reference_frames(frames)
        target_frames = build_target_frames(frames, masks, analysis, 42.0)
        expected = (192, INPUT_SIZE, INPUT_SIZE, 3)
        self.assertEqual(input_frames.shape, expected)
        self.assertEqual(reference_frames.shape, expected)
        self.assertEqual(target_frames.shape, expected)
        self.assertTrue(np.array_equal(reference_frames, build_reference_frames(frames)))

    def test_cycle_analysis_labels_every_frame_and_finds_extrema(self) -> None:
        result = analyze_masks(synthetic_masks(), np.full(192, 0.96, np.float32))
        self.assertEqual(len(result.phases), 192)
        self.assertGreaterEqual(len(result.ed_frames), 5)
        self.assertGreaterEqual(len(result.es_frames), 5)
        self.assertEqual(set(result.phases), {"systole", "diastole"})
        self.assertAlmostEqual(float(result.normalized_volume.min()), 0.0)
        self.assertAlmostEqual(float(result.normalized_volume.max()), 1.0)

    def test_first_n_is_deterministic_and_task_bound(self) -> None:
        candidates = [candidate(index, 40 + index) for index in range(12)]
        selected = select_candidates(candidates, num_samples=3)
        self.assertEqual([item.ordinal for item in selected], [0, 1, 2])
        self.assertEqual(
            selected[0].sample_id,
            f"{TASK_ID}_{TASK_NAME}_000000000",
        )

    def test_feasibility_census_excludes_failures_without_renumbering(self) -> None:
        candidates = [candidate(index, 40 + index) for index in range(5)]
        rejected = {
            "ordinal": 1,
            "sample_id": candidates[1].sample_id,
            "source_file": candidates[1].file_name,
            "split": candidates[1].split,
            "ef": candidates[1].ef,
            "status": "FAIL",
            "error": "insufficient cardiac extrema: ED=2, ES=1",
            "failure_category": "insufficient-cardiac-extrema",
        }
        value = {
            "schema_version": "task616-generation-feasibility-census/1",
            "status": "PASS",
            "resolution": "exclude-all-failed-from-accepted-full",
            "source_census_sha256": "b" * 64,
            "segmentation_model_sha256": "c" * 64,
            "scanned_source_units": 5,
            "accepted_full_units": 4,
            "rejected_units": 1,
            "source_split_counts": {"TRAIN": 5},
            "accepted_split_counts": {"TRAIN": 4},
            "rejected_split_counts": {"TRAIN": 1},
            "failure_category_counts": {"insufficient-cardiac-extrema": 1},
            "rejected": [rejected],
            "audit": {
                "s3_uri": "s3://__OMNI_RV2V_BUCKET__/evidence/Task_616/audit.json",
                "version_id": "version-1",
                "evaluated_count": 5,
                "passed_count": 4,
                "failed_count": 1,
                "readback": "PASS",
            },
        }
        value["feasibility_census_sha256"] = canonical_json_sha256(value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feasibility.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            loaded = load_feasibility_census(
                path,
                source_census_sha256="b" * 64,
                segmentation_model_sha256="c" * 64,
                candidates=candidates,
            )
        accepted = accepted_candidates(candidates, loaded)
        self.assertEqual([item.ordinal for item in accepted], [0, 2, 3, 4])
        self.assertEqual(
            [item.ordinal for item in select_candidates(accepted, ordinals=[2, 4])],
            [2, 4],
        )
        with self.assertRaisesRegex(ValueError, "accepted generation census"):
            select_candidates(accepted, ordinals=[1])

    def test_generation_is_canonical_resumable_and_tamper_closed(self) -> None:
        frames = synthetic_frames()
        masks = synthetic_masks()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_root = root / "dynamic"
            videos = source_root / "Videos"
            videos.mkdir(parents=True)
            source_path = videos / "sample_000000.avi"
            write_avi(source_path, frames)
            filelist = source_root / "FileList.csv"
            filelist.write_text(
                "FileName,EF,FrameHeight,FrameWidth,FPS,NumberOfFrames,Split\n"
                "sample_000000,42,112,112,32,192,TRAIN\n",
                encoding="utf-8",
            )
            weights = root / "weights.pt"
            weights.write_bytes(b"fixed-test-weights")
            model_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
            report = {
                "source": {"filelist_sha256": sha256_file(filelist)},
                "normalization": {
                    "mean_rgb": [50.0, 50.0, 50.0],
                    "std_rgb": [40.0, 40.0, 40.0],
                },
                "segmentation_model": {"sha256": model_sha},
                "videos": {
                    "sample_000000.avi": {
                        "sha256": sha256_file(source_path),
                        "decoded_shape": [192, 112, 112, 3],
                        "container_fps": 30.0,
                    }
                },
            }

            def fake_segmenter(*_args, **_kwargs):
                return SegmentationResult(
                    masks=masks,
                    frame_confidence=np.full(192, 0.96, np.float32),
                    model_sha256=model_sha,
                )

            with mock.patch("src.pipeline.pipeline.SEGMENTATION_BYTES", weights.stat().st_size):
                destination, resumed = generate_sample(
                    candidate(),
                    source_root=source_root,
                    source_report=report,
                    weights_path=weights,
                    output_root=root / "output",
                    commit=COMMIT,
                    feasibility_census_sha256="d" * 64,
                    device="cpu",
                    segmenter=fake_segmenter,
                )
                self.assertFalse(resumed)
                self.assertEqual(
                    validate_sample_directory(destination, expected_commit=COMMIT)[
                        "payload_object_count"
                    ],
                    5,
                )
                metadata = json.loads((destination / "metadata.json").read_text())
                self.assertEqual(
                    metadata["optional"][
                        "generation_feasibility_census_sha256"
                    ],
                    "d" * 64,
                )
                self.assertEqual(metadata["reference"]["assets"][0]["path"], REFERENCE_PATH)
                self.assertEqual(metadata["reference"]["assets"][0]["mime_type"], "video/mp4")
                self.assertEqual(
                    metadata["media"]["input"]["width"],
                    metadata["media"]["target"]["width"],
                )
                self.assertEqual(
                    metadata["media"]["input"]["height"],
                    metadata["media"]["target"]["height"],
                )
                reference_info = inspect_video(destination / REFERENCE_PATH)
                self.assertEqual(
                    (reference_info.width, reference_info.height, reference_info.num_frames),
                    (INPUT_SIZE, INPUT_SIZE, 192),
                )
                self.assertEqual(reference_info.fps, metadata["media"]["input"]["fps"])
                _, resumed = generate_sample(
                    candidate(),
                    source_root=source_root,
                    source_report=report,
                    weights_path=weights,
                    output_root=root / "output",
                    commit=COMMIT,
                    feasibility_census_sha256="d" * 64,
                    device="cpu",
                    segmenter=fake_segmenter,
                )
                self.assertTrue(resumed)
                with (destination / "target_video.mp4").open("ab") as handle:
                    handle.write(b"tamper")
                with self.assertRaisesRegex(ValueError, "target_video_sha256"):
                    generate_sample(
                        candidate(),
                        source_root=source_root,
                        source_report=report,
                        weights_path=weights,
                        output_root=root / "output",
                        commit=COMMIT,
                        feasibility_census_sha256="d" * 64,
                        device="cpu",
                        segmenter=fake_segmenter,
                    )


if __name__ == "__main__":
    unittest.main()
