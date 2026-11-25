from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import (
    canonical_fingerprint,
    canonical_metadata_validator,
    declares_identity_target_negative,
)
from scripts.analyze_candidates import analyze_candidate
from src.pipeline.annotations import (
    ProjectedBox,
    RenderAnnotation,
    finite_difference_speeds,
    render_annotations,
    resolve_and_smooth_track_speeds,
    round_kmh,
    speed_label_font,
)
from src.pipeline.config import (
    EXPECTED_FINAL_OBJECTS,
    EXPECTED_SOURCE_SCENES,
    MIN_RENDERED_VEHICLE_BOX_AREA_RATIO,
    MOVING_RGB,
    OFFICIAL_GCS_BUCKET,
    OFFICIAL_GCS_PREFIX,
    PROJECTED_OVERLAP_SUPPRESSION_RATIO,
    PROMPT,
    PROMPT_BYTES,
    SPLIT_SCOPE,
    STATIONARY_RGB,
    STATIONARY_THRESHOLD_MPS,
    TEXT_FONT_FAMILY,
    TEXT_FONT_SIZE_PX,
    TEXT_FONT_STYLE,
    WAYMO_RELEASE,
)
from src.pipeline.inventory import (
    INVENTORY_SCHEMA,
    Candidate,
    inventory_digest,
    load_inventory,
    segment_id_from_object,
)
from src.pipeline.pipeline import _selected_candidates, generate, sample_id
from src.pipeline.waymo_reader import (
    SceneAnalysis,
    VisibleFact,
    base_track_id_from_projected_id,
    camera_distance_meters,
    is_nearby_vehicle_projection,
    nonvehicle_type_name,
    projected_box_overlap_ratio,
    suppress_overlapping_vehicle_projections,
)

FROZEN_PROMPT = (
    "Annotate the motion state of nearby visible vehicles in this driving video. "
    "In every frame, draw a bounding box around each vehicle whose projected "
    "bounding box covers more than 0.1% of the full image area, color the box red "
    "if the vehicle is stationary and green if it is moving, and display its "
    "current speed in km/h above the box. If eligible vehicle boxes overlap by at "
    "least 15% of the smaller box area, annotate only the nearer vehicle. Ignore "
    "smaller, distant, or materially overlapping farther vehicles. Do not annotate "
    "pedestrians, cyclists, or any non-vehicle object, and keep everything else in "
    "the video unchanged."
)


def candidate(ordinal: int) -> Candidate:
    segment = f"candidate-{ordinal}"
    name = f"segment-{segment}_with_camera_labels.tfrecord"
    return Candidate(
        ordinal=ordinal,
        split="training",
        object_name=f"individual_files/training/{name}",
        relative_path=f"individual_files/training/{name}",
        size=ordinal + 1,
        sha256="0" * 64,
        segment_id=segment,
    )


class PipelineTests(unittest.TestCase):
    def test_complete_public_gt_waymo_scope_is_frozen(self) -> None:
        self.assertEqual(SPLIT_SCOPE, (("training", 798), ("validation", 202)))
        self.assertEqual(EXPECTED_SOURCE_SCENES, 1000)
        self.assertEqual(EXPECTED_FINAL_OBJECTS, 4000)

    def test_complete_inventory_requires_all_1000_public_gt_scenes(self) -> None:
        items = []
        for split, count in SPLIT_SCOPE:
            for index in range(count):
                name = f"segment-{split}-{index}_with_camera_labels.tfrecord"
                items.append(
                    {
                        "ordinal": len(items),
                        "split": split,
                        "object_name": f"{OFFICIAL_GCS_PREFIX}/{split}/{name}",
                        "relative_path": f"individual_files/{split}/{name}",
                        "size": index + 1,
                        "sha256": "0" * 64,
                        "segment_id": f"{split}-{index}",
                    }
                )
        payload = {
            "schema_version": INVENTORY_SCHEMA,
            "dataset_release": WAYMO_RELEASE,
            "official_gcs_bucket": OFFICIAL_GCS_BUCKET,
            "official_gcs_prefix": OFFICIAL_GCS_PREFIX,
            "selection": [
                {"split": split, "first_n": count}
                for split, count in SPLIT_SCOPE
            ],
            "items": items,
            "inventory_sha256": "",
        }
        payload["inventory_sha256"] = inventory_digest(payload)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inventory.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            observed = load_inventory(path, require_complete_scope=True)
            self.assertEqual(len(observed), 1000)
            self.assertEqual(observed[797].split, "training")
            self.assertEqual(observed[798].split, "validation")

            payload["items"] = payload["items"][:-1]
            payload["inventory_sha256"] = inventory_digest(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_inventory(path, require_complete_scope=True)

    def test_prompt_is_byte_exact(self) -> None:
        self.assertEqual(PROMPT, FROZEN_PROMPT)
        self.assertEqual(PROMPT_BYTES, FROZEN_PROMPT.encode("utf-8") + b"\n")

    def test_canonical_metadata_contract_is_available(self) -> None:
        self.assertTrue(callable(canonical_metadata_validator()))

    def test_fingerprint_is_order_invariant_and_logically_sensitive(self) -> None:
        task = {"id": "Task_252", "name": "vehicle_motion_state_annotation"}
        source = {"dataset": "Waymo", "sample_id": "scene-a"}
        optional = {"window": {"first": 0, "last": 198}}
        baseline = canonical_fingerprint(task, source, optional)
        self.assertEqual(
            baseline,
            canonical_fingerprint(
                dict(reversed(list(task.items()))),
                dict(reversed(list(source.items()))),
                {"window": {"last": 198, "first": 0}},
            ),
        )
        self.assertNotEqual(
            baseline,
            canonical_fingerprint(
                task, {"dataset": "Waymo", "sample_id": "scene-b"}, optional
            ),
        )
        self.assertNotEqual(
            baseline,
            canonical_fingerprint(
                task, source, {"window": {"first": 1, "last": 198}}
            ),
        )

    def test_sample_ids_and_selection_are_deterministic(self) -> None:
        candidates = [candidate(value) for value in range(5)]
        self.assertEqual(
            sample_id(3), "Task_252_vehicle_motion_state_annotation_000000003"
        )
        self.assertEqual(_selected_candidates(candidates, 2, None), candidates[:2])
        self.assertEqual(
            _selected_candidates(candidates, None, [4, 1]),
            [candidates[4], candidates[1]],
        )
        with self.assertRaises(ValueError):
            _selected_candidates(candidates, 1, [0])
        with self.assertRaises(ValueError):
            _selected_candidates(candidates, None, [1, 1])
        with self.assertRaises(ValueError):
            _selected_candidates(candidates, None, [5])

    def test_worker_bounds_and_empty_parallel_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory = root / "inventory.json"
            inventory.write_text("{}", encoding="utf-8")
            with (
                patch(
                    "src.pipeline.pipeline.load_inventory",
                    return_value=[candidate(0)],
                ),
                patch(
                    "src.pipeline.pipeline.inventory_digest",
                    return_value="1" * 64,
                ),
            ):
                result = generate(
                    raw_root=root,
                    source_inventory=inventory,
                    output_root=root / "output",
                    commit="a" * 40,
                    num_samples=0,
                    workers=2,
                )
                self.assertEqual(result["selected_count"], 0)
                self.assertEqual(result["results"], [])
                with self.assertRaises(ValueError):
                    generate(
                        raw_root=root,
                        source_inventory=inventory,
                        output_root=root / "invalid",
                        commit="a" * 40,
                        num_samples=0,
                        workers=0,
                    )

    def test_speed_rounding_and_stationary_boundary(self) -> None:
        self.assertEqual(round_kmh(0.0), 0)
        self.assertEqual(round_kmh(1.25), 5)  # 4.5 km/h, halves round up.
        with self.assertRaises(ValueError):
            round_kmh(-0.01)
        box = ProjectedBox(20.0, 20.0, 10.0, 10.0)
        self.assertFalse(
            RenderAnnotation("below", box, STATIONARY_THRESHOLD_MPS - 1e-6).moving
        )
        self.assertTrue(
            RenderAnnotation("at", box, STATIONARY_THRESHOLD_MPS).moving
        )

    def test_finite_difference_requires_consecutive_frames(self) -> None:
        speeds = finite_difference_speeds(
            {
                0: np.array([0.0, 0.0, 0.0]),
                1: np.array([0.3, 0.4, 0.0]),
                3: np.array([100.0, 100.0, 0.0]),
            }
        )
        self.assertEqual(speeds, {0: 5.0, 1: 5.0})

    def test_metadata_preference_fallback_and_three_frame_median(self) -> None:
        speeds, sources = resolve_and_smooth_track_speeds(
            {0: 1.0, 1: None, 2: 3.0},
            {
                0: np.array([0.0, 0.0, 0.0]),
                1: np.array([1.0, 0.0, 0.0]),
                2: np.array([2.0, 0.0, 0.0]),
            },
        )
        self.assertEqual(sources[0], "waymo-label-metadata")
        self.assertEqual(sources[1], "official-box-center-finite-difference")
        self.assertEqual(sources[2], "waymo-label-metadata")
        self.assertEqual(speeds, {0: 5.5, 1: 3.0, 2: 6.5})

    def test_front_projection_suffix_is_exact(self) -> None:
        self.assertEqual(base_track_id_from_projected_id("abc_FRONT"), "abc")
        with self.assertRaises(ValueError):
            base_track_id_from_projected_id("abc_FRONT_extra")
        with self.assertRaises(ValueError):
            base_track_id_from_projected_id("_FRONT")

    def test_distant_vehicle_projection_threshold_is_strict(self) -> None:
        self.assertEqual(MIN_RENDERED_VEHICLE_BOX_AREA_RATIO, 0.001)
        at_threshold = ProjectedBox(50.0, 50.0, 2.0, 5.0)
        above_threshold = ProjectedBox(50.0, 50.0, 2.01, 5.0)
        self.assertFalse(is_nearby_vehicle_projection(at_threshold, 100, 100))
        self.assertTrue(is_nearby_vehicle_projection(above_threshold, 100, 100))
        with self.assertRaises(ValueError):
            is_nearby_vehicle_projection(above_threshold, 0, 100)

    def test_overlap_ratio_uses_smaller_box_and_inclusive_threshold(self) -> None:
        self.assertEqual(PROJECTED_OVERLAP_SUPPRESSION_RATIO, 0.15)
        large = ProjectedBox(50.0, 50.0, 40.0, 40.0)
        exactly_fifteen_percent = ProjectedBox(73.5, 50.0, 10.0, 10.0)
        just_below = ProjectedBox(73.5001, 50.0, 10.0, 10.0)
        self.assertAlmostEqual(
            projected_box_overlap_ratio(large, exactly_fifteen_percent), 0.15
        )
        self.assertLess(projected_box_overlap_ratio(large, just_below), 0.15)
        self.assertEqual(
            projected_box_overlap_ratio(
                large, ProjectedBox(100.0, 100.0, 10.0, 10.0)
            ),
            0.0,
        )
        exact_kept, exact_suppressed = suppress_overlapping_vehicle_projections(
            [
                VisibleFact("near", large, 5.0),
                VisibleFact("exact", exactly_fifteen_percent, 10.0),
            ]
        )
        below_kept, below_suppressed = suppress_overlapping_vehicle_projections(
            [
                VisibleFact("near", large, 5.0),
                VisibleFact("below", just_below, 10.0),
            ]
        )
        self.assertEqual([item.track_id for item in exact_kept], ["near"])
        self.assertEqual(exact_suppressed, 1)
        self.assertEqual([item.track_id for item in below_kept], ["near", "below"])
        self.assertEqual(below_suppressed, 0)

    def test_overlap_suppression_keeps_nearest_not_largest_projection(self) -> None:
        near = VisibleFact(
            track_id="near",
            box=ProjectedBox(50.0, 50.0, 10.0, 10.0),
            camera_distance_meters=8.0,
        )
        farther_but_larger = VisibleFact(
            track_id="far",
            box=ProjectedBox(50.0, 50.0, 40.0, 40.0),
            camera_distance_meters=20.0,
        )
        unrelated = VisibleFact(
            track_id="other",
            box=ProjectedBox(100.0, 100.0, 10.0, 10.0),
            camera_distance_meters=30.0,
        )
        kept, suppressed = suppress_overlapping_vehicle_projections(
            [farther_but_larger, unrelated, near]
        )
        self.assertEqual([item.track_id for item in kept], ["near", "other"])
        self.assertEqual(suppressed, 1)
        self.assertAlmostEqual(
            camera_distance_meters(
                np.array([3.0, 4.0, 12.0]), np.array([0.0, 0.0, 0.0])
            ),
            13.0,
        )

    def test_nonvehicle_types_remain_distinguishable(self) -> None:
        self.assertEqual(nonvehicle_type_name(0), "unknown")
        self.assertEqual(nonvehicle_type_name(2), "pedestrian")
        self.assertEqual(nonvehicle_type_name(3), "sign")
        self.assertEqual(nonvehicle_type_name(4), "cyclist")
        with self.assertRaises(ValueError):
            nonvehicle_type_name(1)

    def test_no_rendered_vehicle_scene_is_a_valid_negative_candidate(self) -> None:
        item = candidate(69)
        empty_digest = hashlib.sha256(b"[]").hexdigest()
        analysis = SceneAnalysis(
            context_name=item.segment_id,
            width=1920,
            height=1280,
            frame_count=198,
            first_timestamp_micros=1,
            last_timestamp_micros=198,
            annotations_by_frame=tuple(() for _ in range(198)),
            unique_vehicle_tracks=0,
            annotated_vehicle_frames=0,
            stationary_annotations=0,
            moving_annotations=0,
            official_vehicle_projections=0,
            ignored_distant_vehicle_projections=0,
            ignored_overlapping_vehicle_projections=0,
            ignored_nonvehicle_projections=415,
            ignored_nonvehicle_type_counts={
                "cyclist": 14,
                "pedestrian": 68,
                "sign": 333,
            },
            speed_source_counts={},
            annotation_digest=empty_digest,
        )
        with (
            patch(
                "scripts.analyze_candidates.verify_local_source",
                return_value=Path("/raw/negative.tfrecord"),
            ),
            patch("scripts.analyze_candidates.analyze_segment", return_value=analysis),
        ):
            record = analyze_candidate((Path("/raw"), item))
        self.assertFalse(record["has_rendered_vehicle_annotations"])
        self.assertEqual(record["annotated_vehicle_frames"], 0)
        self.assertIsNone(record["stationary_fraction"])
        self.assertIsNone(record["minimum_rendered_projected_box_area_px2"])
        self.assertEqual(record["official_vehicle_projections"], 0)
        self.assertEqual(record["ignored_distant_vehicle_projections"], 0)
        self.assertEqual(record["ignored_overlapping_vehicle_projections"], 0)
        self.assertEqual(record["ignored_nonvehicle_projections"], 415)

        summary = {
            "has_rendered_vehicle_annotations": False,
            "unique_vehicle_tracks": 0,
            "annotated_vehicle_frames": 0,
            "stationary_annotations": 0,
            "moving_annotations": 0,
            "official_vehicle_projections": 1,
            "ignored_distant_vehicle_projections": 1,
            "ignored_overlapping_vehicle_projections": 0,
            "speed_source_counts": {},
            "annotation_sha256": empty_digest,
            "overlay_pixels": 0,
        }
        self.assertTrue(
            declares_identity_target_negative(
                {"optional": {"annotation_summary": summary}}
            )
        )
        summary["annotated_vehicle_frames"] = 1
        self.assertFalse(
            declares_identity_target_negative(
                {"optional": {"annotation_summary": summary}}
            )
        )
        summary["annotated_vehicle_frames"] = 0
        summary["ignored_distant_vehicle_projections"] = 0
        self.assertFalse(
            declares_identity_target_negative(
                {"optional": {"annotation_summary": summary}}
            )
        )
        summary["ignored_overlapping_vehicle_projections"] = 1
        self.assertTrue(
            declares_identity_target_negative(
                {"optional": {"annotation_summary": summary}}
            )
        )

    def test_segment_filename_contract(self) -> None:
        self.assertEqual(
            segment_id_from_object(
                "individual_files/training/"
                "segment-123_000_456_with_camera_labels.tfrecord"
            ),
            "123_000_456",
        )
        with self.assertRaises(ValueError):
            segment_id_from_object("segment-123.tfrecord")

    def test_overlay_colors_text_and_background_identity(self) -> None:
        font = speed_label_font()
        self.assertEqual(font.getname(), (TEXT_FONT_FAMILY, TEXT_FONT_STYLE))
        self.assertGreaterEqual(TEXT_FONT_SIZE_PX, 48)
        label_bounds = font.getbbox("120 km/h")
        self.assertGreaterEqual(label_bounds[3] - label_bounds[1], 32)

        frame = np.full((160, 240, 3), (17, 31, 47), dtype=np.uint8)
        target, mask = render_annotations(
            frame,
            [
                RenderAnnotation(
                    "stationary",
                    ProjectedBox(60.0, 90.0, 40.0, 30.0),
                    0.1,
                ),
                RenderAnnotation(
                    "moving",
                    ProjectedBox(180.0, 90.0, 40.0, 30.0),
                    2.0,
                ),
            ],
        )
        self.assertTrue(mask.any())
        self.assertTrue(np.array_equal(frame[~mask], target[~mask]))
        self.assertTrue(np.any(np.all(target == STATIONARY_RGB, axis=2)))
        self.assertTrue(np.any(np.all(target == MOVING_RGB, axis=2)))
        self.assertTrue(np.any(np.all(target == (255, 255, 255), axis=2)))

        negative_target, negative_mask = render_annotations(frame, [])
        self.assertFalse(negative_mask.any())
        self.assertTrue(np.array_equal(frame, negative_target))


if __name__ == "__main__":
    unittest.main()
