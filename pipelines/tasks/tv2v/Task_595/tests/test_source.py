from __future__ import annotations

import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.source import (  # noqa: E402
    INPUT_TEXT_PREFIX,
    PROMPT_PREFIX,
    build_prompt,
    build_prompt_with_audit,
    inspect_row,
)


SAFE_CODE = """from manim import *
class Demo(Scene):
    def construct(self):
        square = Square()
        self.play(Create(square), run_time=2)
"""


def row(human: str, assistant: str = SAFE_CODE) -> dict:
    return {
        "conversations": [
            {"from": "system", "value": "Return Python code only."},
            {"from": "human", "value": human},
            {"from": "gpt", "value": assistant},
        ]
    }


class SourceTests(unittest.TestCase):
    def test_code_only_delivery_instruction_is_removed_for_video_prompt(self) -> None:
        human = "Create a Manim animation showing 28 divided by 7. Output code only. Use seven groups."
        self.assertEqual(
            build_prompt(human, SAFE_CODE),
            f"{PROMPT_PREFIX}\n\nan animation showing 28 divided by 7. Use seven groups.",
        )

    def test_prompt_adds_manim_style_requirement_without_input_marker(self) -> None:
        result = inspect_row(7, row("  Create a Manim animation of a square.\nKeep it blue.  "))
        self.assertIsNotNone(result.candidate)
        self.assertEqual(
            result.candidate.prompt,
            f"{PROMPT_PREFIX}\n\nan animation of a square.\nKeep it blue.",
        )

    def test_input_text_is_not_repeated_in_target_formula_inventory(self) -> None:
        human = "Create a short animation comparing fractions.\n\nInput:\nBasic Fractions: equal and unequal parts"
        code = """from manim import *
class Demo(Scene):
    def construct(self):
        title = Text("Equal and unequal parts")
        self.play(Write(title))
"""
        self.assertEqual(
            build_prompt(human, code),
            f"{PROMPT_PREFIX}\n\na short animation comparing fractions.",
        )

    def test_no_text_requirement_when_the_scene_displays_no_text(self) -> None:
        human = "Create a Manim animation of a square.\n\nInput:\nA title not in the video"
        self.assertEqual(
            build_prompt(human, SAFE_CODE),
            f"{PROMPT_PREFIX}\n\nan animation of a square.",
        )

    def test_only_code_displayed_target_formula_is_required(self) -> None:
        human = "Create a Manim scene.\n  input: First title\nSecond line"
        code = r"""from manim import *
class Demo(Scene):
    def construct(self):
        first = Text("First title")
        second = Text("Second line")
        equation = MathTex(r"1+1=2")
        unused = Text("Never shown")
        self.play(Write(first), Write(second), Write(equation))
"""
        self.assertEqual(
            build_prompt(human, code),
            f"{PROMPT_PREFIX}\n\na scene.\n\n"
            f"{INPUT_TEXT_PREFIX}\n- 1+1=2",
        )

    def test_input_word_inside_a_sentence_is_not_rewritten(self) -> None:
        human = "Create a Manim animation with the label Input: x."
        self.assertEqual(
            build_prompt(human, SAFE_CODE),
            f"{PROMPT_PREFIX}\n\nan animation with the label Input: x.",
        )

    def test_runtime_mechanism_is_rewritten_but_video_guidance_is_preserved(self) -> None:
        human = (
            "Create a Manim animation for Primary 3 pupils showing 1/5. "
            "Make the total animation about 20 seconds. Use staged run_time values, "
            "large labels, shade the selected part blue, and keep the answer visible."
        )
        prompt, transformations = build_prompt_with_audit(human, SAFE_CODE)
        self.assertIn("Primary 3 pupils", prompt)
        self.assertIn("about 20 seconds", prompt)
        self.assertIn("large labels", prompt)
        self.assertIn("shade the selected part blue", prompt)
        self.assertIn("keep the answer visible", prompt)
        self.assertIn("Use clearly paced stages", prompt)
        self.assertNotIn("run_time", prompt)
        self.assertTrue(any(item.action == "rewrite" and "run_time" in item.source for item in transformations))

    def test_unverified_visual_context_rejects_the_row_instead_of_deleting_meaning(self) -> None:
        human = (
            "Create a Manim Community Edition animation for Primary 5 pupils teaching 28 / 7 "
            "using exactly 7 equal groups of 4 dots. Keep everything inside the frame and make "
            "it about 10 seconds with explicit run_time values. Output code only. "
            "Use a simple context of rulers in bundles."
        )
        result = inspect_row(6002, row(human))
        self.assertIsNone(result.candidate)
        self.assertEqual(result.reason_codes, ("UNVERIFIED_VISUAL_CONTEXT",))

    def test_code_constraints_are_removed_without_numeric_drift(self) -> None:
        human = (
            "Create a Manim Community Edition animation for Primary 5 pupils teaching 28 / 7 "
            "using exactly 7 equal groups of 4 dots. Use only valid built-in Manim animations "
            "such as Create, FadeIn, Write, and LaggedStart. Do not use fake helpers like "
            "DropInEffect, DrawChars, or arrange_clockwise. Keep everything inside the frame "
            "and make it about 10 seconds with explicit run_time values. Output code only."
        )
        prompt, transformations = build_prompt_with_audit(human, SAFE_CODE)
        for value in ("28 / 7", "7 equal groups", "4 dots", "about 10 seconds"):
            self.assertIn(value, prompt)
        for value in (
            "Community Edition",
            "FadeIn",
            "LaggedStart",
            "DropInEffect",
            "arrange_clockwise",
            "run_time",
            "Output code",
        ):
            self.assertNotIn(value, prompt)
        self.assertTrue(any(item.action == "drop" for item in transformations))

    def test_duration_article_is_corrected_without_changing_the_number(self) -> None:
        prompt = build_prompt("Create a 18-second Manim animation about fractions.", SAFE_CODE)
        self.assertIn("an 18-second animation", prompt)
        self.assertNotIn("a 18-second", prompt)

    def test_text_only_target_omits_the_inventory_section(self) -> None:
        code = """from manim import *
class Demo(Scene):
    def construct(self):
        for i in range(2):
            label = Text(f"Group {i+1}")
            self.play(Write(label))
"""
        prompt = build_prompt("Create a Manim animation of groups.", code)
        self.assertEqual(prompt, f"{PROMPT_PREFIX}\n\nan animation of groups.")

    def test_group_loop_omits_input_text_and_lists_mathtex(self) -> None:
        code = r"""from manim import *
class Demo(Scene):
    def construct(self):
        steps = VGroup(Text("Step one"), Text("Step two"))
        formula = MathTex(r"\frac{1}{2}")
        for step in steps:
            self.play(FadeIn(step))
        self.play(Write(formula))
"""
        prompt = build_prompt("Create a Manim animation about fractions.", code)
        self.assertIn(f"{INPUT_TEXT_PREFIX}\n- \\frac{{1}}{{2}}", prompt)
        self.assertNotIn("Step one", prompt)
        self.assertNotIn("Step two", prompt)

    def test_human_only_and_unused_code_text_are_not_added(self) -> None:
        human = "Create a Manim animation about fractions.\n\nInput:\nRequested but absent"
        code = r"""from manim import *
class Demo(Scene):
    def construct(self):
        shown = MathTex(r"2+3=5")
        unused = MathTex(r"9+9=18")
        unused_text = Text("Never shown")
        self.play(Write(shown))
"""
        prompt = build_prompt(human, code)
        self.assertIn(f"{INPUT_TEXT_PREFIX}\n- 2+3=5", prompt)
        self.assertNotIn("Requested but absent", prompt)
        self.assertNotIn("9+9=18", prompt)
        self.assertNotIn("Never shown", prompt)

    def test_unresolved_displayed_text_is_rejected(self) -> None:
        code = """from manim import *
class Demo(Scene):
    def construct(self):
        self.add(Text(str(self.dynamic_value)))
"""
        result = inspect_row(0, row("Create a Manim animation of a value.", code))
        self.assertEqual(result.reason_codes, ("UNRESOLVED_RENDERED_TEXT",))

    def test_candidate_identity_is_stable(self) -> None:
        source = row("Create a Manim animation of a square.")
        self.assertEqual(inspect_row(7, source).candidate, inspect_row(7, source).candidate)

    def test_repair_and_storyboard_tasks_are_excluded(self) -> None:
        repair = inspect_row(0, row("Fix this Manim code. Broken code: pass"))
        board = inspect_row(1, row("Convert this storyboard into Manim code. Storyboard: draw a square."))
        self.assertEqual(repair.reason_codes, ("SOURCE_TASK_CODE_REPAIR",))
        self.assertEqual(board.reason_codes, ("SOURCE_TASK_STORYBOARD_TO_CODE",))

    def test_external_asset_and_file_access_are_excluded(self) -> None:
        image_code = """from manim import *
class Demo(Scene):
    def construct(self):
        self.add(manim.ImageMobject('x.png'))
"""
        file_code = """from manim import *
class Demo(Scene):
    def construct(self):
        self.add(Text(open('/etc/passwd').read()))
"""
        self.assertIn("EXTERNAL_ASSET", inspect_row(0, row("Create a Manim animation showing an image.", image_code)).reason_codes)
        self.assertIn("DANGEROUS_CALL", inspect_row(0, row("Create a Manim animation showing text.", file_code)).reason_codes)

    def test_latex_file_inclusion_and_dunder_access_are_excluded(self) -> None:
        latex_code = r"""from manim import *
class Demo(Scene):
    def construct(self):
        self.add(Tex(r'\\input{/etc/passwd}'))
"""
        dunder_code = """from manim import *
class Demo(Scene):
    def construct(self):
        self.add(Text(str(self.__class__)))
"""
        self.assertIn("SUSPICIOUS_STRING_LITERAL", inspect_row(0, row("Create a Manim animation showing a formula.", latex_code)).reason_codes)
        self.assertIn("DANGEROUS_DUNDER_ACCESS", inspect_row(0, row("Create a Manim animation showing a class.", dunder_code)).reason_codes)

    def test_randomness_is_excluded(self) -> None:
        code = """from manim import *
import random
class Demo(Scene):
    def construct(self):
        self.add(Dot().shift(RIGHT * random.random()))
"""
        self.assertIn("UNCONTROLLED_RANDOMNESS", inspect_row(0, row("Create a Manim animation moving a dot.", code)).reason_codes)


if __name__ == "__main__":
    unittest.main()
