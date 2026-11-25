"""Window contract tests without accelerator packages or weights."""
import unittest
from omni_reason.media_plan import case_plan, media_plan
from omni_reason import cli


class MediaPlanTests(unittest.TestCase):
    def test_legacy_and_independent_windows(self):
        self.assertEqual(case_plan({"frames": 49}),
                         {"source": {"num_frames": 49, "start": 0},
                          "reference": {"num_frames": 49, "start": 0}})
        plan = case_plan(dict(frames=97, source_frames=25, reference_frames=9,
                              source_start=48, reference_start=24))
        self.assertEqual(plan["source"], {"num_frames": 25, "start": 48})
        self.assertEqual(plan["reference"], {"num_frames": 9, "start": 24})

    def test_invalid_windows_are_rejected(self):
        for name, value in [("source_frames", 24), ("reference_frames", 0),
                            ("source_start", -1), ("reference_start", .5),
                            ("source_frames", True)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                media_plan(25, **{name: value})

    def test_both_backends_use_the_same_cli_windows(self):
        for backend in ("cuda", "trainium"):
            args = cli.parser().parse_args(["--backend", backend, "--source-frames", "25",
                                            "--reference-frames", "9", "--source-start", "48"])
            self.assertEqual(cli.window_options(args),
                             dict(source_frames=25, reference_frames=9,
                                  source_start=48, reference_start=0))
