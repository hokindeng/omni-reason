from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PIPELINE_ROOT / "src" / "pipeline" / "config.py"

config_spec = importlib.util.spec_from_file_location("task356_config", CONFIG_PATH)
assert config_spec is not None and config_spec.loader is not None
config = importlib.util.module_from_spec(config_spec)
config_spec.loader.exec_module(config)

MEDIA_DEPENDENCIES = ("boto3", "imageio", "imageio_ffmpeg", "numpy", "PIL")
HAS_MEDIA_DEPENDENCIES = all(
    importlib.util.find_spec(name) is not None for name in MEDIA_DEPENDENCIES
)


class RV2VContractTests(unittest.TestCase):
    def test_frozen_pipeline_reference_prompt_and_review_fps(self):
        self.assertEqual(config.PIPELINE_VERSION, "1.2.0")
        self.assertEqual(config.REFERENCE_PATH, "reference/object_tracks.json")
        self.assertIn("reference/object_tracks.json", config.PROMPT)
        self.assertIn("draw every current official person box", config.PROMPT)
        self.assertIn("Oxx object box", config.PROMPT)
        self.assertIn("person:relation:Oxx", config.PROMPT)
        self.assertIn("top panel", config.PROMPT)
        self.assertEqual(config.OUTPUT_FPS, 12.0)
        self.assertGreaterEqual(config.OUTPUT_FPS, 10.0)
        self.assertLessEqual(config.OUTPUT_FPS, 15.0)

    @unittest.skipUnless(HAS_MEDIA_DEPENDENCIES, "Task_356 dependencies are required")
    def test_reference_binds_oxx_to_class_and_frame_local_bbox_without_relations(self):
        sys.path.insert(0, str(PIPELINE_ROOT))
        try:
            from src.pipeline.models import (
                Box,
                FrameAnnotation,
                ObjectObservation,
                TrackedFrame,
                TrackedObservation,
            )
            from src.pipeline.rendering import build_object_tracks_reference

            observation = ObjectObservation(
                class_name="cup",
                bbox=Box(10.0, 20.0, 30.0, 40.0),
                visible=True,
                attention=("looking_at",),
                spatial=("in_front_of",),
                contact=("holding",),
            )
            frame = TrackedFrame(
                source=FrameAnnotation(
                    frame_path="ABC/000123.png",
                    frame_number=123,
                    objects=(observation,),
                    person_boxes=(Box(100.0, 30.0, 50.0, 100.0),),
                ),
                objects=(TrackedObservation(track_id=1, source=observation),),
            )
            tracking = {
                "method": config.TRACKING_METHOD,
                "maximum_annotated_frame_gap": config.MAX_TRACK_GAP,
                "maximum_normalized_center_distance": config.MAX_NORMALIZED_CENTER_DISTANCE,
                "track_count": 1,
                "track_classes": {"1": "cup"},
                "assignment_sha256": "a" * 64,
            }
            reference = build_object_tracks_reference(
                [frame], tracking, width=320, height=240
            )
            self.assertEqual(reference["display_tracks"][0]["display_id"], "O01")
            self.assertEqual(reference["display_tracks"][0]["class_name"], "cup")
            self.assertEqual(
                reference["display_tracks"][0]["display_color_rgb"],
                list(config.TRACK_COLORS[0]),
            )
            self.assertEqual(
                reference["display_tracks"][0]["observations"][0]["bbox_xywh"],
                [10.0, 20.0, 30.0, 40.0],
            )
            self.assertEqual(reference["person_display"]["display_id"], "person")
            self.assertEqual(
                reference["person_display"]["display_color_rgb"],
                list(config.PERSON_COLOR),
            )
            self.assertEqual(
                reference["person_display"]["observations"][0]["bbox_xywh"],
                [100.0, 30.0, 50.0, 100.0],
            )
            payload = json.dumps(reference, sort_keys=True)
            self.assertNotIn("looking_at", payload)
            self.assertNotIn("in_front_of", payload)
            self.assertNotIn("holding", payload)
        finally:
            sys.path.remove(str(PIPELINE_ROOT))

    @unittest.skipUnless(HAS_MEDIA_DEPENDENCIES, "Task_356 dependencies are required")
    def test_reference_leakage_audit_checks_fields_not_relation_substrings(self):
        repository_root = PIPELINE_ROOT.parents[2]
        sys.path.insert(0, str(repository_root))
        sys.path.insert(0, str(PIPELINE_ROOT))
        try:
            audit_path = PIPELINE_ROOT / "scripts" / "audit_validation.py"
            audit_spec = importlib.util.spec_from_file_location(
                "task356_audit_validation", audit_path
            )
            assert audit_spec is not None and audit_spec.loader is not None
            audit = importlib.util.module_from_spec(audit_spec)
            audit_spec.loader.exec_module(audit)
            reference = {
                "schema_version": config.REFERENCE_SCHEMA,
                "coordinate_system": {
                    "space": "input-video-source-pixels",
                    "origin": "top-left",
                    "bbox_format": "xywh",
                    "width": 320,
                    "height": 240,
                },
                "frame_order": [{"frame_ordinal": 0, "source_frame_number": 1}],
                "person_display": {
                    "display_id": "person",
                    "class_name": "person",
                    "display_color_rgb": list(config.PERSON_COLOR),
                    "observations": [],
                },
                "tracking": {
                    "identity_kind": "deterministic-display-track-not-upstream-instance-id",
                    "method": config.TRACKING_METHOD,
                    "maximum_annotated_frame_gap": config.MAX_TRACK_GAP,
                    "maximum_normalized_center_distance": config.MAX_NORMALIZED_CENTER_DISTANCE,
                    "track_count": 1,
                    "assignment_sha256": "a" * 64,
                },
                "display_tracks": [
                    {
                        "display_id": "O01",
                        "class_name": "monitor",
                        "display_color_rgb": list(config.TRACK_COLORS[0]),
                        "observations": [
                            {
                                "frame_ordinal": 0,
                                "source_frame_number": 1,
                                "bbox_xywh": [1.0, 2.0, 3.0, 4.0],
                            }
                        ],
                    }
                ],
                "target_information_excluded": [
                    "attention_relations",
                    "spatial_relations",
                    "contact_relations",
                ],
            }
            # "on" is a relation label and a substring of "monitor"; that is not leakage.
            audit._validate_reference_structure(reference, "sample")
            leaked = copy.deepcopy(reference)
            leaked["display_tracks"][0]["observations"][0]["attention"] = ["on"]
            with self.assertRaisesRegex(ValueError, "observation fields differ"):
                audit._validate_reference_structure(leaked, "sample")
        finally:
            sys.path.remove(str(PIPELINE_ROOT))
            sys.path.remove(str(repository_root))

    @unittest.skipUnless(HAS_MEDIA_DEPENDENCIES, "Task_356 dependencies are required")
    def test_top_relation_panel_and_reference_grounded_boxes_do_not_overlap(self):
        sys.path.insert(0, str(PIPELINE_ROOT))
        try:
            from PIL import Image
            from src.pipeline.models import (
                Box,
                FrameAnnotation,
                ObjectObservation,
                TrackedFrame,
                TrackedObservation,
            )
            from src.pipeline.rendering import render_target

            with tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                source_path = root / "source.png"
                target_path = root / "target.png"
                source = Image.new("RGB", (320, 240), (33, 77, 121))
                source.save(source_path)
                observation = ObjectObservation(
                    class_name="cup",
                    bbox=Box(40.0, 50.0, 80.0, 90.0),
                    visible=True,
                    attention=("looking_at",),
                    spatial=("in_front_of",),
                    contact=("holding",),
                )
                frame = TrackedFrame(
                    source=FrameAnnotation(
                        frame_path="ABC/000123.png",
                        frame_number=123,
                        objects=(observation,),
                        person_boxes=(Box(180.0, 30.0, 50.0, 120.0),),
                    ),
                    objects=(TrackedObservation(track_id=1, source=observation),),
                )
                report = render_target(source_path, frame, target_path)
                self.assertTrue(report["source_geometry_preserved"])
                self.assertTrue(report["bounding_boxes_drawn"])
                self.assertEqual(report["visible_person_count"], 1)
                with Image.open(target_path) as rendered:
                    self.assertEqual(
                        rendered.size,
                        (320, 240 + config.RELATION_PANEL_HEIGHT),
                    )
                    rendered_rgb = rendered.convert("RGB")
                    self.assertEqual(
                        rendered_rgb.getpixel((0, config.RELATION_PANEL_HEIGHT)),
                        source.getpixel((0, 0)),
                    )
                    self.assertEqual(
                        rendered_rgb.getpixel((40, config.RELATION_PANEL_HEIGHT + 50)),
                        config.TRACK_COLORS[0],
                    )
                    self.assertEqual(
                        rendered_rgb.getpixel((180, config.RELATION_PANEL_HEIGHT + 30)),
                        config.PERSON_COLOR,
                    )
        finally:
            sys.path.remove(str(PIPELINE_ROOT))

    @unittest.skipUnless(HAS_MEDIA_DEPENDENCIES, "Task_356 dependencies are required")
    def test_encoded_input_and_taller_target_are_aligned_at_twelve_fps(self):
        sys.path.insert(0, str(PIPELINE_ROOT))
        try:
            from PIL import Image
            from src.pipeline.media import encode_frames, validate_media_pair

            with tempfile.TemporaryDirectory() as temporary_directory:
                root = Path(temporary_directory)
                input_frames = root / "input_frames"
                target_frames = root / "target_frames"
                input_frames.mkdir()
                target_frames.mkdir()
                frame_count = 12
                for index in range(frame_count):
                    color = (index * 17 % 256, index * 31 % 256, index * 47 % 256)
                    Image.new("RGB", (64, 48), color).save(
                        input_frames / f"{index:06d}.png"
                    )
                    Image.new(
                        "RGB",
                        (64, 48 + config.RELATION_PANEL_HEIGHT),
                        color,
                    ).save(target_frames / f"{index:06d}.png")
                input_video = root / "input_video.mp4"
                target_video = root / "target_video.mp4"
                encode_frames(sorted(input_frames.glob("*.png")), input_video)
                encode_frames(sorted(target_frames.glob("*.png")), target_video)
                media = validate_media_pair(input_video, target_video, frame_count)
                self.assertEqual(media["input"]["fps"], 12.0)
                self.assertEqual(media["target"]["fps"], 12.0)
                self.assertEqual(media["input"]["num_frames"], frame_count)
                self.assertEqual(media["target"]["width"], 64)
                self.assertEqual(
                    media["target"]["height"], 48 + config.RELATION_PANEL_HEIGHT
                )
        finally:
            sys.path.remove(str(PIPELINE_ROOT))


if __name__ == "__main__":
    unittest.main()
