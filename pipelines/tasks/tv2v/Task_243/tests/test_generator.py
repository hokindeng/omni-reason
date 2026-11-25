from __future__ import annotations

import hashlib
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import build_metadata, validate_metadata, validate_sample  # noqa: E402
from scripts.generate import generate_candidates, render_scene, worker_count, write_manifest  # noqa: E402
from src.generator.audit import build_render_audit, validate_render_audit  # noqa: E402
from src.generator.config import PROMPT  # noqa: E402
from src.generator.procedural import (EXPECTED_UNITS, candidate_for_index,
                                      enumerate_candidates, scene_for_candidate)  # noqa: E402
from src.generator.render import (HEIGHT, OBSERVED_FLOOR_COLOR, WIDTH, headings,
                                  plan_path, render_input, render_target,
                                  transform_for, update_observed, view_angles)  # noqa: E402


COMMIT = "a" * 40
PROBE = {"width": WIDTH, "height": HEIGHT, "fps": 12.0, "num_frames": 120}


def metadata_optional(index: int = 0) -> dict:
    candidate = candidate_for_index(index)
    scene = scene_for_candidate(candidate)
    return {
        "candidate_index": index,
        "candidate_config_sha256": candidate.config_sha256,
        "renderer": "deterministic-2.5d-cpu-raycaster",
        "renderer_resolution": [WIDTH, HEIGHT],
        "fps": 12,
        "path_policy": "room-centroid-nearest-neighbor-a-star-100mm-grid",
        "observation_policy": "cumulative-horizontal-field-of-view-until-first-wall",
        "horizontal_fov_degrees": 78.0,
        "room_count": len(scene.rooms),
        "door_count": len(scene.doors),
        "window_count": len(scene.windows),
        "frame_count": 120,
    }


class GeneratorTests(unittest.TestCase):
    def test_worker_count_is_bounded(self) -> None:
        self.assertEqual(worker_count(1), 1)
        self.assertEqual(worker_count(16), 16)
        for invalid in (0, 17):
            with self.assertRaisesRegex(ValueError, "workers must be between"):
                worker_count(invalid)

    def test_single_worker_preserves_candidate_order(self) -> None:
        candidates = enumerate_candidates(3)
        with mock.patch("scripts.generate.render_scene", side_effect=lambda candidate, **_: candidate.candidate_id):
            results = generate_candidates(
                candidates, Path("output"), Path("audits"), COMMIT, "ffmpeg", workers=1,
            )
        self.assertEqual(results, [candidate.candidate_id for candidate in candidates])

    def test_staged_data_unit_uses_the_stable_sample_directory_name(self) -> None:
        source = inspect.getsource(render_scene)
        self.assertIn("unit = staging / sample_id", source)
        self.assertNotIn('staging / "unit"', source)

    def test_manifest_is_finite_unique_and_first_n_stable(self) -> None:
        candidates = enumerate_candidates()
        self.assertEqual(len(candidates), EXPECTED_UNITS)
        self.assertEqual(candidates[:8], enumerate_candidates(8))
        self.assertEqual(len({item.candidate_id for item in candidates}), EXPECTED_UNITS)
        self.assertEqual(len({item.config_sha256 for item in candidates}), EXPECTED_UNITS)
        self.assertEqual(candidates[2999].split, "train")
        self.assertEqual(candidates[3000].split, "validation")
        self.assertEqual(candidates[3250].split, "test")

    def test_procedural_house_has_connected_rooms_doors_and_windows(self) -> None:
        for index in range(8):
            candidate = candidate_for_index(index)
            scene = scene_for_candidate(candidate)
            self.assertEqual(len(scene.rooms), candidate.rows * candidate.columns)
            self.assertEqual(len(scene.doors), len(scene.rooms) - 1)
            self.assertGreaterEqual(len(scene.windows), 4)
            self.assertEqual(scene.source_digest, candidate.config_sha256)
            path = plan_path(scene)
            self.assertGreaterEqual(len(path), 120)
            self.assertLessEqual(len(path), 300)
            self.assertLessEqual(float(np.linalg.norm(np.diff(path, axis=0), axis=1).max(initial=0)), 350.0)

    def test_house_geometry_is_unique_and_deterministic(self) -> None:
        first = candidate_for_index(243)
        second = candidate_for_index(243)
        self.assertEqual(first, second)
        scene_a, scene_b = scene_for_candidate(first), scene_for_candidate(second)
        for room_a, room_b in zip(scene_a.rooms, scene_b.rooms):
            np.testing.assert_array_equal(room_a.vertices, room_b.vertices)
        self.assertNotEqual(first.config_sha256, candidate_for_index(244).config_sha256)

    def test_path_and_pixels_are_deterministic_and_map_is_monotonic(self) -> None:
        scene = scene_for_candidate(candidate_for_index(0))
        path_a, path_b = plan_path(scene), plan_path(scene)
        np.testing.assert_array_equal(path_a, path_b)
        angle = headings(path_a)
        selected = np.linspace(0, len(path_a) - 1, 16, dtype=int)
        transform = transform_for(scene)
        observed = np.zeros((HEIGHT, WIDTH), np.uint8)
        counts = []
        input_digest = hashlib.sha256()
        target_digest = hashlib.sha256()
        for position, heading in zip(path_a[selected], angle[selected]):
            input_frame, distances = render_input(scene, position, float(heading))
            update_observed(observed, transform, position, float(heading), distances)
            target_frame = render_target(scene, transform, observed)
            counts.append(int(np.count_nonzero(observed)))
            input_digest.update(input_frame.tobytes())
            target_digest.update(target_frame.tobytes())
        self.assertTrue(np.all(np.diff(counts) >= 0))
        self.assertGreater(counts[-1], counts[0])
        self.assertNotEqual(input_digest.hexdigest(), target_digest.hexdigest())

    def test_first_person_and_top_down_views_preserve_left_right_handedness(self) -> None:
        scene = scene_for_candidate(candidate_for_index(0))
        transform = transform_for(scene)
        heading = 0.0
        angles = view_angles(heading, WIDTH)
        self.assertGreater(float(angles[0]), heading)
        self.assertLess(float(angles[-1]), heading)
        np.testing.assert_allclose(angles - heading, -(angles[::-1] - heading))

        position = np.asarray(scene.rooms[0].vertices, dtype=float).mean(axis=0)
        endpoints = position + np.column_stack([np.cos(angles[[0, -1]]), np.sin(angles[[0, -1]])]) * 1000
        top_down = transform.points(endpoints)
        self.assertLess(top_down[0, 1], top_down[1, 1])

    def test_target_is_only_the_floorplan_without_text_overlays(self) -> None:
        scene = scene_for_candidate(candidate_for_index(0))
        observed = np.full((HEIGHT, WIDTH), 255, np.uint8)
        with mock.patch("src.generator.render.cv2.putText") as put_text:
            frame = render_target(scene, transform_for(scene), observed)
        put_text.assert_not_called()
        self.assertEqual(frame.shape, (HEIGHT, WIDTH, 3))

    def test_target_uses_one_declared_observed_floor_color(self) -> None:
        scene = scene_for_candidate(candidate_for_index(0))
        transform = transform_for(scene)
        observed = np.full((HEIGHT, WIDTH), 255, np.uint8)
        frame = render_target(scene, transform, observed)
        for room in scene.rooms:
            centroid = transform.points(room.vertices.mean(axis=0))
            pixel = tuple(int(value) for value in frame[centroid[1], centroid[0]])
            self.assertEqual(pixel, OBSERVED_FLOOR_COLOR)

    def test_external_render_audit_binds_path_observation_and_media(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = scene_for_candidate(candidate_for_index(0))
            path = plan_path(scene)
            input_video, target_video = root / "input.mp4", root / "target.mp4"
            input_video.write_bytes(b"encoded-input")
            target_video.write_bytes(b"encoded-target")
            counts = [1000 + index for index in range(len(path))]
            audit = build_render_audit(
                sample_id=candidate_for_index(0).sample_id,
                scene=scene, path=path, observed_pixels=counts,
                input_video=input_video, target_video=target_video,
            )
            result = validate_render_audit(
                audit, sample_id=audit["sample_id"], source_digest=scene.source_digest,
                input_video=input_video, target_video=target_video,
            )
            self.assertTrue(result["valid"])
            target_video.write_bytes(b"changed-target")
            with self.assertRaisesRegex(ValueError, "target video digest"):
                validate_render_audit(
                    audit, sample_id=audit["sample_id"], source_digest=scene.source_digest,
                    input_video=input_video, target_video=target_video,
                )

    def test_render_audit_rejects_non_monotonic_or_static_revelation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = scene_for_candidate(candidate_for_index(0))
            path = plan_path(scene)
            input_video, target_video = root / "input.mp4", root / "target.mp4"
            input_video.write_bytes(b"encoded-input")
            target_video.write_bytes(b"encoded-target")
            with self.assertRaisesRegex(ValueError, "enough new map area"):
                build_render_audit(
                    sample_id=candidate_for_index(0).sample_id, scene=scene, path=path,
                    observed_pixels=[1000] * len(path), input_video=input_video,
                    target_video=target_video,
                )
            counts = [1000 + index for index in range(len(path))]
            counts[len(counts) // 2] = 1
            with self.assertRaisesRegex(ValueError, "monotonic"):
                build_render_audit(
                    sample_id=candidate_for_index(0).sample_id, scene=scene, path=path,
                    observed_pixels=counts, input_video=input_video, target_video=target_video,
                )

    def test_manifest_cli_payload_has_generator_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "manifest.json"
            write_manifest(output, 8)
            payload = json.loads(output.read_text())
            self.assertEqual(payload["schema"], "task243-candidate-manifest/2")
            self.assertEqual(payload["expected_full_units"], 3500)
            self.assertEqual(payload["selected_units"], 8)
            self.assertTrue(all(item["source_uri"].startswith("generator://") for item in payload["candidates"]))

    def test_prompt_defines_online_mapping_and_explicit_non_tasks(self) -> None:
        lowered = PROMPT.lower()
        for phrase in ("incremental spatial-mapping", "not-yet-observed", "wall", "doors", "windows",
                       "uniform muted-green fill", "does not encode room identity, semantics, or time",
                       "thin near-white lines", "thick blue lines", "thick yellow lines",
                       "left-right handedness", "never mirror", "title", "legend", "labels",
                       "camera path", "depth map", "surface-normal"):
            self.assertIn(phrase, lowered)
        self.assertGreater(len(PROMPT), 400)

    def test_metadata_is_1_2_frame_aligned_and_fingerprinted(self) -> None:
        candidate = candidate_for_index(0)
        metadata = build_metadata(
            sample_id=candidate.sample_id, split=candidate.split,
            candidate_id=candidate.candidate_id,
            source_uri=f"generator://task-243/procedural-house-layout/{candidate.candidate_id}",
            input_probe=PROBE, target_probe=PROBE, pipeline_commit=COMMIT,
            optional=metadata_optional(),
        )
        validate_metadata(metadata, sample_id=metadata["sample_id"], expected_commit=COMMIT)
        self.assertEqual(metadata["schema_version"], "1.2")
        self.assertRegex(metadata["identity"]["sample_fingerprint"], r"^[0-9a-f]{64}$")
        metadata["media"]["target"]["num_frames"] -= 1
        with self.assertRaisesRegex(ValueError, "frame-aligned"):
            validate_metadata(metadata, sample_id=metadata["sample_id"], expected_commit=COMMIT)

    def test_metadata_rejects_retained_or_wrong_candidate_source(self) -> None:
        candidate = candidate_for_index(0)
        metadata = build_metadata(
            sample_id=candidate.sample_id, split=candidate.split,
            candidate_id=candidate.candidate_id, source_uri="s3://bucket/raw/scene_00000",
            input_probe=PROBE, target_probe=PROBE, pipeline_commit=COMMIT,
            optional=metadata_optional(),
        )
        with self.assertRaisesRegex(ValueError, "generator URI"):
            validate_metadata(metadata, sample_id=metadata["sample_id"], expected_commit=COMMIT)

    def test_exact_four_file_validator_rejects_debug_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            candidate = candidate_for_index(0)
            sample = Path(directory) / candidate.sample_id
            sample.mkdir()
            for name in ("input_video.mp4", "target_video.mp4"):
                (sample / name).write_bytes(b"placeholder")
            (sample / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            metadata = build_metadata(
                sample_id=candidate.sample_id, split=candidate.split,
                candidate_id=candidate.candidate_id,
                source_uri=f"generator://task-243/procedural-house-layout/{candidate.candidate_id}",
                input_probe=PROBE, target_probe=PROBE, pipeline_commit=COMMIT,
                optional=metadata_optional(),
            )
            (sample / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            (sample / "debug.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly four"):
                validate_sample(sample, expected_commit=COMMIT, probe_media=False)

    def test_resume_validates_existing_unit_and_audit_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = candidate_for_index(0)
            output, audits = root / "output", root / "audits"
            (output / candidate.sample_id).mkdir(parents=True)
            audits.mkdir()
            (audits / f"{candidate.sample_id}.json").write_text("{}", encoding="utf-8")
            with mock.patch("scripts.generate.validate_sample", return_value={"valid": True}) as sample_check:
                with mock.patch("scripts.generate.read_render_audit", return_value={"valid": True}) as audit_check:
                    result = render_scene(candidate, output, audits, COMMIT, "unused")
            self.assertTrue(result["valid"])
            sample_check.assert_called_once()
            audit_check.assert_called_once()

    def test_orphan_audit_fails_instead_of_regenerating(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = candidate_for_index(0)
            output, audits = root / "output", root / "audits"
            output.mkdir()
            audits.mkdir()
            (audits / f"{candidate.sample_id}.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "without its Data Unit"):
                render_scene(candidate, output, audits, COMMIT, "unused")


if __name__ == "__main__":
    unittest.main()
