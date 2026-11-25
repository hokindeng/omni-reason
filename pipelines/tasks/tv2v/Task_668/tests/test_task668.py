from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from src.pipeline import config
from src.pipeline.pipeline import generate, prompt_for_scene, select_candidates
from src.pipeline.render import identity_color, overlay_frame
from src.pipeline.segmentation import plan_mode_b, validate_complete_coverage
from src.pipeline.sources import select_gate_b


class Task668ContractTests(unittest.TestCase):
    def test_gate_b_contract_is_diverse_and_frozen(self) -> None:
        scenes = config.GATE_B_SCENES
        self.assertEqual(len(scenes), 8)
        self.assertEqual(len({scene["scene_id"] for scene in scenes}), len(scenes))
        self.assertEqual(len({scene["stratum"] for scene in scenes}), len(scenes))
        self.assertTrue(all(scene["camera"] == "CineCamera_0" for scene in scenes))

    def test_identity_colors_are_valid_and_unique_for_publisher_ids(self) -> None:
        colors = [identity_color(label) for label in range(128, 256)]
        self.assertEqual(len(colors), len(set(colors)))
        self.assertTrue(all(all(64 <= channel <= 255 for channel in color) for color in colors))

    def test_static_ids_do_not_receive_colors(self) -> None:
        for label in (0, 1, 127):
            with self.subTest(label=label), self.assertRaises(ValueError):
                identity_color(label)

    def test_overlay_preserves_true_background_and_colors_objects(self) -> None:
        rgb = np.full((9, 9, 3), 100, dtype=np.uint8)
        seg = np.zeros((9, 9), dtype=np.int16)
        seg[3:6, 3:6] = 128

        overlay = overlay_frame(rgb, seg)

        self.assertTrue(np.array_equal(overlay[0, 0], rgb[0, 0]))
        self.assertTrue(
            np.array_equal(overlay[4, 4], np.asarray(identity_color(128), dtype=np.uint8))
        )
        self.assertFalse(np.array_equal(overlay[3, 3], rgb[3, 3]))

    def test_overlay_preserves_large_static_scene_surface(self) -> None:
        rgb = np.full((9, 9, 3), 100, dtype=np.uint8)
        seg = np.ones((9, 9), dtype=np.int16)
        seg[4, 4] = 129

        overlay = overlay_frame(rgb, seg)

        self.assertTrue(np.array_equal(overlay[0, 0], rgb[0, 0]))
        self.assertTrue(
            np.array_equal(overlay[4, 4], np.asarray(identity_color(129), dtype=np.uint8))
        )

    def test_overlay_preserves_all_static_ids_exactly(self) -> None:
        rgb = np.arange(9 * 9 * 3, dtype=np.uint8).reshape(9, 9, 3)
        seg = np.tile(np.arange(9, dtype=np.int16), (9, 1)) + 1

        overlay = overlay_frame(rgb, seg)

        self.assertTrue(np.array_equal(overlay, rgb))

    def test_prompts_name_real_objects_and_exact_colors(self) -> None:
        self.assertEqual(set(config.MASK_OBJECTS_BY_SCENE), {scene["scene_id"] for scene in config.GATE_B_SCENES})
        for scene_id, objects in config.MASK_OBJECTS_BY_SCENE.items():
            prompt = prompt_for_scene(scene_id)
            self.assertNotIn("object ID", prompt)
            self.assertNotIn("publisher", prompt.lower())
            self.assertNotIn("dataset", prompt.lower())
            self.assertIn("same complete video segment", prompt)
            self.assertIn("frame rate", prompt)
            self.assertIn("add no text", prompt)
            for label, object_name in objects.items():
                self.assertIn(object_name, prompt)
                self.assertIn(config.MASK_COLOR_NAMES[label], prompt)
                self.assertIn("RGB " + ", ".join(str(channel) for channel in identity_color(label)), prompt)

    def test_prompt_examples_match_visible_scene_objects(self) -> None:
        magnet_prompt = prompt_for_scene("MovingHitsMoving_MagnetRepel__bg044__GCnbfc_trajectory")
        self.assertIn("white golf ball", magnet_prompt)
        self.assertIn("blue half of the farther magnet", magnet_prompt)
        disk_prompt = prompt_for_scene("UniformSurfaceSpin__bg130__3jxB4F_trajectory")
        self.assertIn("grey striped disk with a central hole", disk_prompt)

    def test_full_prompt_fallback_uses_caption_and_exact_visible_palette(self) -> None:
        prompt = prompt_for_scene(
            "unseen-full-scene",
            dynamic_labels=(128, 135),
            caption="A red ball rolls past a wooden block.",
        )
        self.assertIn("A red ball rolls past a wooden block.", prompt)
        for label in (128, 135):
            self.assertIn(
                "RGB " + ", ".join(str(channel) for channel in identity_color(label)),
                prompt,
            )
        self.assertNotIn("object ID", prompt)
        self.assertNotIn("publisher", prompt.lower())
        self.assertNotIn("dataset", prompt.lower())
        self.assertIn("same complete video segment", prompt)

    def test_full_prompt_fallback_rejects_unbound_facts(self) -> None:
        with self.assertRaises(ValueError):
            prompt_for_scene("unseen-full-scene", dynamic_labels=(128,), caption="")

    def test_metadata_source_binding_is_complete(self) -> None:
        pipeline = (__import__("pathlib").Path(__file__).parents[1] / "src/pipeline/pipeline.py").read_text()
        self.assertIn('"source_inventory_sha256"', pipeline)
        self.assertIn('"source_scene_record_sha256"', pipeline)

    def test_full_selection_contract_is_implemented(self) -> None:
        self.assertTrue(callable(generate))
        self.assertTrue(callable(select_gate_b))
        readme = (__import__("pathlib").Path(__file__).parents[1] / "README.md").read_text()
        self.assertIn("candidate_index % shard_count", readme)

    def test_full_shards_are_disjoint_and_complete(self) -> None:
        census = tuple(SimpleNamespace(scene_id=f"scene-{index}") for index in range(11))
        shards = [select_candidates(census, shard_index=index, shard_count=4) for index in range(4)]
        flattened = [candidate.scene_id for shard in shards for candidate in shard]
        self.assertCountEqual(flattened, [candidate.scene_id for candidate in census])
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_named_selection_preserves_requested_order(self) -> None:
        census = tuple(SimpleNamespace(scene_id=f"scene-{index}") for index in range(4))
        selected = select_candidates(census, scene_ids=("scene-3", "scene-1"))
        self.assertEqual([candidate.scene_id for candidate in selected], ["scene-3", "scene-1"])

    def test_mode_b_boundary_examples(self) -> None:
        expected = {
            9: [],
            10: [10],
            40: [40],
            80: [80],
            81: [81],
            120: [120],
            121: [121],
            122: [81, 41],
            162: [81, 81],
            202: [81, 121],
            203: [81, 81, 41],
        }
        for frame_count, lengths in expected.items():
            with self.subTest(frame_count=frame_count):
                segments = plan_mode_b(frame_count)
                validate_complete_coverage(frame_count, segments)
                self.assertEqual([segment.frame_count for segment in segments], lengths)

    def test_mode_b_covers_sources_without_gap_or_overlap(self) -> None:
        for frame_count in range(10, 1201):
            segments = plan_mode_b(frame_count)
            validate_complete_coverage(frame_count, segments)
            flattened = [
                frame
                for segment in segments
                for frame in range(segment.start, segment.end)
            ]
            self.assertEqual(flattened, list(range(frame_count)))

    def test_mode_b_marks_40_frame_tail_as_merged(self) -> None:
        segments = plan_mode_b(121)
        self.assertEqual(len(segments), 1)
        self.assertTrue(segments[0].tail_merged)


if __name__ == "__main__":
    unittest.main()
