"""Regression checks for the two IndEgo VIA label encodings."""

import unittest

from src.pipeline.pipeline import manifest_entry_from_metadata, parse_steps


class AnnotationParsingTest(unittest.TestCase):
    def test_parse_option_id_label(self) -> None:
        annotation = {
            "attribute": {"1": {"options": {"4": "04_attach_camera_and_plate"}}},
            "metadata": {"segment": {"z": [1.0, 2.0], "av": {"1": "4"}}},
        }
        self.assertEqual(
            parse_steps(annotation)[0].label,
            "04_attach_camera_and_plate",
        )

    def test_parse_literal_label(self) -> None:
        annotation = {
            "attribute": {"1": {"options": {"4": "04_attach_camera_and_plate"}}},
            "metadata": {
                "segment": {
                    "z": [1.0, 2.0],
                    "av": {"1": "04_attach_camera_and_plate"},
                }
            },
        }
        self.assertEqual(
            parse_steps(annotation)[0].label,
            "04_attach_camera_and_plate",
        )

    def test_resume_manifest_entry_matches_fresh_summary(self) -> None:
        metadata = {
            "sample_id": "Task_490_industrial_procedure_keystep_timeline_overlay_000000001",
            "source": {
                "sample_id": "User_17_412_2110_3",
            },
            "media": {
                "input": {
                    "num_frames": 725,
                },
            },
            "optional": {
                "source_video": "User_17_412_2110_3_480.mp4",
                "source_annotation": "AS_User_17_412_2110_3.json",
                "covered_step_labels": ["01_connect_base"],
            },
        }
        self.assertEqual(
            manifest_entry_from_metadata(metadata),
            {
                "sample_id": "Task_490_industrial_procedure_keystep_timeline_overlay_000000001",
                "source_sample_id": "User_17_412_2110_3",
                "source_video": "User_17_412_2110_3_480.mp4",
                "source_annotation": "AS_User_17_412_2110_3.json",
                "frame_count": 725,
                "covered_step_labels": ["01_connect_base"],
            },
        )


if __name__ == "__main__":
    unittest.main()
