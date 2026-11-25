"""Tiny text-only fixtures. These are NOT actual source/Target observations."""

from dataclasses import replace
import unittest

from scene_prompt_contract import (FRAMES, BackgroundDescription, SceneLayer, Replacement,
                                  ScenePlan, nonoverlapping_windows)


def fixture() -> ScenePlan:
    background = Replacement(
        "background-hills", "background", "the distant grassy hills", "behind the subject",
        "layered snow-covered mountains", "with broad ridgelines and pointed summits",
        "packed snow and exposed rock", "white and slate gray", "a" * 64, (0, 40, 80), (0, 40, 80),
    )
    bushes = Replacement(
        "foreground-bushes", "static_scenery", "the leafy bushes", "along the lower edge",
        "low snow-laden shrubs", "with bent branches and rounded snow caps",
        "rough bark and powdery snow", "dark brown and white", "b" * 64, (0, 40, 80), (0, 40, 80),
    )
    description = BackgroundDescription("the grassy landscape", (
        SceneLayer("distance", "Use layered snow-covered mountains with broad ridgelines and pointed summits, made of packed snow and exposed slate-gray rock", ("background-hills",)),
        SceneLayer("foreground", "Place low snow-laden shrubs with bent branches and rounded white snow caps along the lower edge", ("foreground-bushes",)),
    ), "Remove the original grassy hills and leafy bushes")
    return ScenePlan("unit-test-only-trajectory", 0, tuple(range(FRAMES)), tuple(range(FRAMES)),
                     "a snow-covered mountain landscape", (background, bushes), "c" * 64,
                     background=description)


class PromptContractTests(unittest.TestCase):
    def test_concrete_sample_specific_details(self):
        prompt = fixture().prompt()
        for text in ("grassy hills", "pointed summits", "packed snow", "lower edge", "bent branches", "81", "5.4"):
            self.assertIn(text, prompt)
        for forbidden in ("Procgen", "bigfish", "RLE", "NOOP", "Continue the video"):
            self.assertNotIn(forbidden, prompt)

    def test_only_actual_replacements_are_described(self):
        p = fixture()
        alternate = replace(p, replacements=(p.replacements[0], replace(p.replacements[1],
                            target_object="bare winter trees", shape="with forked leafless branches")),
                            background=replace(p.background, layers=(p.background.layers[0],
                            SceneLayer("foreground", "Add bare winter trees with forked leafless branches along the lower edge", ("foreground-bushes",)))))
        self.assertIn("bare winter trees", alternate.prompt())
        self.assertNotIn("snow-laden shrubs", alternate.prompt())

    def test_scene_level_sections(self):
        prompt = fixture().prompt()
        self.assertIn("Edit only the background and static scenery. Replace the grassy landscape with a stylized 2D cartoon snow-covered mountain landscape", prompt)
        self.assertLess(prompt.index("pointed summits"), prompt.index("bent branches"))
        self.assertIn("matching the original video's simple animated aesthetic", prompt)
        self.assertIn("all 81 moments", prompt)
        self.assertNotIn("Preserve:\n", prompt)
        self.assertNotIn("Timing:\n", prompt)

    def test_no_scene_template_fallback(self):
        with self.assertRaises(ValueError):
            replace(fixture(), background=None).prompt()

    def test_unknown_feature_rejected(self):
        p = fixture()
        with self.assertRaises(ValueError):
            replace(p, background=replace(p.background, layers=(p.background.layers[0],
                    SceneLayer("foreground", "Add a cabin", ("unobserved-cabin",))))).prompt()

    def test_reversed_depth_rejected(self):
        p = fixture()
        with self.assertRaises(ValueError):
            replace(p, background=replace(p.background, layers=p.background.layers[::-1])).prompt()

    def test_reject_24_frame_clip(self):
        with self.assertRaises(ValueError):
            replace(fixture(), source_frame_ids=tuple(range(24))).prompt()

    def test_reject_continuation(self):
        with self.assertRaises(ValueError):
            replace(fixture(), target_frame_ids=tuple(range(81, 162))).prompt()

    def test_reject_slowdown(self):
        with self.assertRaises(ValueError):
            replace(fixture(), fps=5).prompt()

    def test_reject_missing_visibility_witness(self):
        p = fixture()
        with self.assertRaises(ValueError):
            replace(p, replacements=(replace(p.replacements[0], target_visible_frames=()), p.replacements[1])).prompt()

    def test_reject_interactive_entity_restyle(self):
        p = fixture()
        with self.assertRaises(ValueError):
            replace(p, replacements=(p.replacements[0], replace(p.replacements[1], layer="enemy"))).prompt()

    def test_reject_theme_only_prompt(self):
        with self.assertRaises(ValueError):
            replace(fixture(), replacements=()).prompt()

    def test_reject_conflicting_object_mapping(self):
        p = fixture()
        with self.assertRaises(ValueError):
            replace(p, replacements=(p.replacements[0], replace(p.replacements[1], feature_id="background-hills"))).prompt()

    def test_no_padding_and_multiple_windows(self):
        self.assertEqual(nonoverlapping_windows(24), ())
        self.assertEqual(nonoverlapping_windows(80), ())
        self.assertEqual(nonoverlapping_windows(81), ((0, 81),))
        self.assertEqual(nonoverlapping_windows(243), ((0, 81), (81, 81), (162, 81)))

    def test_design_identity_is_not_input_uniqueness(self):
        p = fixture()
        q = replace(p, renderer_design_sha256="d" * 64)
        self.assertNotEqual(p.candidate_key(), q.candidate_key())
        self.assertEqual(p.split_group(), q.split_group())

    def test_windows_share_split_not_sample_identity(self):
        p = fixture()
        q = replace(p, window_start_frame=81, source_frame_ids=tuple(range(81, 162)), target_frame_ids=tuple(range(81, 162)))
        self.assertNotEqual(p.candidate_key(), q.candidate_key())
        self.assertEqual(p.split_group(), q.split_group())


if __name__ == "__main__":
    unittest.main()
