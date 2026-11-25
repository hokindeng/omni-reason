from __future__ import annotations

import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.text_first import (  # noqa: E402
    MARKER_PREFIX,
    TextFirstTransformError,
    parse_text_phase_end_seconds,
    transform_text_first_math_second,
)


class TextFirstTests(unittest.TestCase):
    def test_mixed_play_and_group_are_partitioned(self) -> None:
        source = '''
from manim import *
class Demo(Scene):
    def construct(self):
        title = Text("Title")
        mixed = VGroup(Text("40"), Line(LEFT, RIGHT), Text("320"))
        answer = MathTex(r"40\\times8=320")
        self.play(Write(title))
        self.play(Create(mixed), run_time=4)
        self.play(Write(answer))
        self.wait(1)
'''
        result = transform_text_first_math_second(source, "Demo")
        code = result.code
        marker = code.index(MARKER_PREFIX)
        self.assertLess(code.index("Write(title)"), marker)
        self.assertLess(code.index("Create(mixed[0])"), marker)
        self.assertLess(code.index("Create(mixed[2])"), marker)
        self.assertGreater(code.index("Create(mixed[1])"), marker)
        self.assertGreater(code.index("Write(answer)"), marker)
        self.assertIn("run_time=4 / 2", code)
        self.assertEqual(result.text_base_expressions, ("title", "mixed[0]", "mixed[2]"))

    def test_text_loop_remains_in_input_phase(self) -> None:
        source = '''
from manim import *
class Demo(Scene):
    def construct(self):
        steps = VGroup(Text("one"), Text("two"))
        dots = VGroup(Dot(), Dot())
        for step in steps:
            self.play(FadeIn(step))
        self.play(Create(dots))
'''
        result = transform_text_first_math_second(source, "Demo")
        marker = result.code.index(MARKER_PREFIX)
        self.assertLess(result.code.index("for step in steps"), marker)
        self.assertGreater(result.code.index("Create(dots)"), marker)
        self.assertEqual(result.text_base_expressions, ("steps",))

    def test_nonadditive_text_fails_closed(self) -> None:
        source = '''
from manim import *
class Demo(Scene):
    def construct(self):
        title = Text("Title")
        dot = Dot()
        self.play(FadeOut(title))
        self.play(Create(dot))
'''
        with self.assertRaises(TextFirstTransformError):
            transform_text_first_math_second(source, "Demo")

    def test_marker_parser_requires_one_positive_marker(self) -> None:
        self.assertEqual(parse_text_phase_end_seconds(MARKER_PREFIX + "2.5\n"), 2.5)
        with self.assertRaises(ValueError):
            parse_text_phase_end_seconds("no marker")


if __name__ == "__main__":
    unittest.main()

