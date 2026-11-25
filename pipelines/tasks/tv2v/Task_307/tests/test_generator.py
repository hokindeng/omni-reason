from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PIL import Image


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.generator import config  # noqa: E402
from scripts.audit import audit  # noqa: E402
from scripts.generate import _validate_release_indices  # noqa: E402
from scripts.source_inventory import build_source_inventory  # noqa: E402
from src.generator.generator import (  # noqa: E402
    _metadata,
    build_sample_from_bundle,
    encode_frames,
    validate_sample,
)
from src.generator.models import PointTrack, SceneBundle  # noqa: E402
from src.generator.overlay import (  # noqa: E402
    raster_center,
    render_frame,
    render_overlay_sequences,
    verify_overlay_sequences,
)


COMMIT = "a" * 40


def make_tracks() -> tuple[PointTrack, ...]:
    tracks = []
    for point_id in range(config.NUM_QUERY_POINTS):
        positions = tuple(
            (30.0 + point_id * 14.0 + frame, 40.0 + point_id * 8.0)
            for frame in range(config.NUM_FRAMES)
        )
        occluded = [False] * config.NUM_FRAMES
        if point_id < config.REQUIRED_REAPPEARING_TRACKS:
            occluded[8:11] = [True, True, True]
        tracks.append(
            PointTrack(
                point_id=point_id,
                object_name=f"object-{point_id // 2}",
                object_segmentation_id=point_id // 2 + 1,
                query_xy=positions[0],
                positions_xy=positions,
                occluded=tuple(occluded),
            )
        )
    return tuple(tracks)


def make_bundle(root: Path, candidate_index: int = 0) -> SceneBundle:
    return SceneBundle(
        root=root,
        candidate_id=config.candidate_id(candidate_index),
        seed=config.candidate_seed(candidate_index),
        scene_config=dict(config.canonical_configuration()),
        tracks=make_tracks(),
    )


class ConfigTests(unittest.TestCase):
    def test_pipeline_version_and_overlay_layer_order_are_frozen(self):
        self.assertEqual(config.PIPELINE_VERSION, "0.2.0")
        self.assertEqual(config.EXPECTED_FULL_SAMPLES, 10_000)
        self.assertEqual(
            config.canonical_configuration()["overlay_layer_order"],
            "all-visible-trails-then-all-current-markers",
        )

    def test_candidate_and_sample_mapping_is_exact(self):
        self.assertEqual(config.candidate_seed(0), 307_000_000)
        self.assertEqual(config.candidate_id(999), "kubric-seed-000307000999")
        self.assertEqual(config.candidate_seed(9_999), 307_009_999)
        self.assertEqual(config.candidate_id(9_999), "kubric-seed-000307009999")
        self.assertEqual(
            config.sample_id(999),
            "Task_307_point_trajectory_tracking_visualization_000000999",
        )
        self.assertEqual(
            config.sample_id(9_999),
            "Task_307_point_trajectory_tracking_visualization_000009999",
        )
        with self.assertRaises(ValueError):
            config.candidate_id(-1)
        with self.assertRaises(ValueError):
            config.candidate_id(10_000)
        with self.assertRaises(ValueError):
            config.sample_id(10_000)

    def test_cli_release_range_is_validated_before_generation(self):
        _validate_release_indices([0, 999, 9_999])
        with self.assertRaisesRegex(ValueError, "frozen release range"):
            _validate_release_indices([0, 10_000])

    def test_finite_source_inventory_covers_exact_release(self):
        inventory = build_source_inventory()
        self.assertEqual(inventory["candidate_count"], 10_000)
        self.assertEqual(inventory["candidate_index_range"], [0, 9_999])
        self.assertEqual(inventory["seed_range"], [307_000_000, 307_009_999])
        self.assertEqual(inventory["candidates"][0]["candidate_index"], 0)
        self.assertEqual(inventory["candidates"][-1]["candidate_index"], 9_999)
        self.assertEqual(
            len({item["sample_id"] for item in inventory["candidates"]}),
            10_000,
        )
        self.assertEqual(
            inventory["inventory_digest_sha256"],
            "aef9633e3ccb2d3ec7e0bbf6a435e69cfc0705c832054696c322a585821907e3",
        )

    def test_prompt_is_exact_owner_text(self):
        expected = (
            "Track the query points marked at the beginning of the video through the whole clip. "
            "Draw each point as a solid colored dot with a fading trail while it is visible, switch "
            "it to a hollow circle at its true position while it is occluded, and keep each point's "
            "color constant so its identity never changes. Keep everything else in the video unchanged."
        )
        self.assertEqual(config.PROMPT, expected)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.clean = Image.new("RGB", (config.WIDTH, config.HEIGHT), (12, 18, 24))
        self.tracks = make_tracks()

    def test_half_up_coordinate_rule(self):
        self.assertEqual(raster_center((10.49, 20.5)), (10, 21))

    def test_input_markers_exist_only_in_first_five_frames(self):
        center0 = raster_center(self.tracks[0].positions_xy[0])
        first = render_frame(self.clean, self.tracks, 0, role="input")
        later = render_frame(self.clean, self.tracks, config.QUERY_FRAMES, role="input")
        self.assertEqual(first.getpixel(center0), config.POINT_COLORS[0])
        self.assertEqual(later.tobytes(), self.clean.tobytes())

    def test_target_visible_is_solid_and_occluded_is_hollow(self):
        visible_index = 7
        visible_center = raster_center(self.tracks[0].positions_xy[visible_index])
        visible = render_frame(self.clean, self.tracks, visible_index, role="target")
        self.assertEqual(visible.getpixel(visible_center), config.POINT_COLORS[0])

        occluded_index = 8
        occluded_center = raster_center(self.tracks[0].positions_xy[occluded_index])
        occluded = render_frame(self.clean, self.tracks, occluded_index, role="target")
        self.assertEqual(
            occluded.getpixel(occluded_center), self.clean.getpixel(occluded_center)
        )
        ring_pixel = (occluded_center[0] + config.HOLLOW_RADIUS, occluded_center[1])
        self.assertEqual(occluded.getpixel(ring_pixel), config.POINT_COLORS[0])

    def test_each_identity_uses_its_own_fixed_color(self):
        frame = render_frame(self.clean, self.tracks, 0, role="target")
        for track in self.tracks:
            self.assertEqual(
                frame.getpixel(raster_center(track.positions_xy[0])),
                config.POINT_COLORS[track.point_id],
            )

    def test_later_track_trail_cannot_cover_earlier_current_marker(self):
        frame_index = 6
        first_positions = tuple((50.0, 50.0) for _ in range(config.NUM_FRAMES))
        later_positions = tuple(
            (50.0, 50.0) if index < frame_index else (90.0, 90.0)
            for index in range(config.NUM_FRAMES)
        )
        tracks = (
            PointTrack(
                point_id=0,
                object_name="first",
                object_segmentation_id=1,
                query_xy=first_positions[0],
                positions_xy=first_positions,
                occluded=(False,) * config.NUM_FRAMES,
            ),
            PointTrack(
                point_id=1,
                object_name="later",
                object_segmentation_id=2,
                query_xy=later_positions[0],
                positions_xy=later_positions,
                occluded=(False,) * config.NUM_FRAMES,
            ),
        )
        frame = render_frame(self.clean, tracks, frame_index, role="target")
        self.assertEqual(frame.getpixel((50, 50)), config.POINT_COLORS[0])

    def test_preencode_audit_binds_every_draw_center_to_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb_root = root / "rgb"
            rgb_root.mkdir()
            for frame_index in range(config.NUM_FRAMES):
                self.clean.save(rgb_root / f"frame_{frame_index:05d}.png")
            bundle = SceneBundle(
                root=root,
                candidate_id=config.candidate_id(0),
                seed=config.candidate_seed(0),
                scene_config=dict(config.canonical_configuration()),
                tracks=self.tracks,
            )
            input_root = root / "input"
            target_root = root / "target"
            render_result = render_overlay_sequences(bundle, input_root, target_root)
            result = verify_overlay_sequences(
                bundle, input_root, target_root, render_result
            )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(
                result["strict_gt_center_checks"],
                config.NUM_FRAMES * config.NUM_QUERY_POINTS,
            )
            render_result["drawing_records"][0]["centers_xy"][0][0] += 1
            with self.assertRaisesRegex(ValueError, "does not equal GT"):
                verify_overlay_sequences(bundle, input_root, target_root, render_result)


class MetadataAndResumeTests(unittest.TestCase):
    def test_scene_bundle_rejects_overlapping_identity_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb_root = root / "rgb"
            rgb_root.mkdir()
            for frame_index in range(config.NUM_FRAMES):
                Image.new("RGB", (config.WIDTH, config.HEIGHT)).save(
                    rgb_root / f"frame_{frame_index:05d}.png"
                )
            tracks = list(make_tracks())
            tracks[1] = replace(
                tracks[1],
                query_xy=tracks[0].query_xy,
                positions_xy=tracks[0].positions_xy,
            )
            (root / "tracks.json").write_text(
                json.dumps(
                    {
                        "candidate_id": config.candidate_id(0),
                        "seed": config.candidate_seed(0),
                        "scene_config": dict(config.canonical_configuration()),
                        "tracks": [track.as_json() for track in tracks],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "overlapping identity markers"):
                SceneBundle.load(root)

    def test_metadata_1_2_and_fingerprint_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = make_bundle(Path(directory))
            first = _metadata(bundle, candidate_index=0, commit=COMMIT)
            second = _metadata(bundle, candidate_index=0, commit="b" * 40)
            validate_metadata(
                first, sample_id=config.sample_id(0), expected_commit=COMMIT
            )
            self.assertEqual(first["schema_version"], "1.2")
            self.assertEqual(
                first["source"]["uri"],
                f"generator://{config.TASK_ID}/{config.candidate_id(0)}",
            )
            self.assertEqual(
                first["identity"]["sample_fingerprint"],
                compute_sample_fingerprint(first),
            )
            self.assertEqual(
                first["identity"]["sample_fingerprint"],
                second["identity"]["sample_fingerprint"],
            )

    def test_existing_sample_is_validated_and_prompt_tamper_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            sample_root = Path(directory) / config.sample_id(0)
            sample_root.mkdir()
            bundle = make_bundle(Path(directory))
            for role in ("input", "target"):
                frames_root = Path(directory) / f"{role}_frames"
                frames_root.mkdir()
                for frame_index in range(config.NUM_FRAMES):
                    Image.new(
                        "RGB",
                        (config.WIDTH, config.HEIGHT),
                        (12, 18, 24),
                    ).save(frames_root / f"frame_{frame_index:05d}.png")
                encode_frames(frames_root, sample_root / f"{role}_video.mp4")
            (sample_root / "prompt.txt").write_text(
                config.PROMPT + "\n", encoding="utf-8"
            )
            (sample_root / "metadata.json").write_text(
                json.dumps(
                    _metadata(bundle, candidate_index=0, commit=COMMIT), indent=2
                )
                + "\n",
                encoding="utf-8",
            )
            validate_sample(sample_root, commit=COMMIT, candidate_index=0)
            (sample_root / "prompt.txt").write_text("changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt bytes"):
                validate_sample(sample_root, commit=COMMIT, candidate_index=0)
            (sample_root / "prompt.txt").write_text(
                config.PROMPT + "\n", encoding="utf-8"
            )
            (sample_root / "input_video.mp4").write_bytes(b"truncated")
            with self.assertRaises(subprocess.CalledProcessError):
                validate_sample(sample_root, commit=COMMIT, candidate_index=0)

    def test_packaged_videos_pass_independent_decode_and_overlay_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle_root = root / "bundle"
            rgb_root = bundle_root / "rgb"
            rgb_root.mkdir(parents=True)
            for frame_index in range(config.NUM_FRAMES):
                Image.new(
                    "RGB",
                    (config.WIDTH, config.HEIGHT),
                    (12 + frame_index, 18, 24),
                ).save(rgb_root / f"frame_{frame_index:05d}.png")
            tracks = make_tracks()
            payload = {
                "schema": "task307-kubric-scene-bundle/1",
                "candidate_id": config.candidate_id(0),
                "seed": config.candidate_seed(0),
                "scene_config": dict(config.canonical_configuration()),
                "tracks": [track.as_json() for track in tracks],
            }
            (bundle_root / "tracks.json").write_text(
                json.dumps(payload, indent=2) + "\n",
                encoding="utf-8",
            )
            output_root = root / "output"
            build_sample_from_bundle(
                bundle_root,
                output_root,
                candidate_index=0,
                commit=COMMIT,
            )
            result = audit(output_root, COMMIT)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["sample_count"], 1)
            decoded = result["inventory"][0]["decoded_overlay_audit"]
            self.assertEqual(decoded["marker_color_position_checks"], 232)


if __name__ == "__main__":
    unittest.main()
