from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/pipeline/screening.py"
SPEC = importlib.util.spec_from_file_location("task334_screening", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load Task_334 screening module")
SCREENING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCREENING)
select_gate_b_candidates = SCREENING.select_gate_b_candidates


class ScreeningSelectionTests(unittest.TestCase):
    def test_uses_same_configuration_fallback(self) -> None:
        configurations = ("wide", "normal", "portrait", "telephoto")
        eligible: dict[str, dict[str, list[dict[str, object]]]] = {}
        next_index = 100
        for configuration in configurations:
            eligible[configuration] = {
                "early_three_shot": [{"candidate_index": next_index}],
                "late_two_shot": [{"candidate_index": next_index + 1}],
            }
            next_index += 2
        last_configuration = configurations[-1]
        eligible[last_configuration]["early_three_shot"].append(
            {"candidate_index": next_index}
        )
        eligible[last_configuration]["late_two_shot"] = []

        selected, exceptions = select_gate_b_candidates(
            eligible, configurations
        )

        self.assertEqual(len(selected), 8)
        self.assertEqual(len({item["candidate_index"] for item in selected}), 8)
        self.assertEqual(len(exceptions), 1)
        self.assertEqual(exceptions[0]["configuration"], last_configuration)
        self.assertEqual(exceptions[0]["requested_stratum"], "late_two_shot")
        self.assertEqual(exceptions[0]["selected_stratum"], "early_three_shot")
        self.assertFalse(exceptions[0]["selection_omitted"])
        self.assertTrue(selected[-1]["fallback_used"])
        self.assertEqual(selected[-1]["candidate_index"], next_index)

    def test_omits_exhausted_slot_when_seven_unique_samples_remain(self) -> None:
        configurations = ("wide", "normal", "portrait", "telephoto")
        eligible: dict[str, dict[str, list[dict[str, object]]]] = {}
        next_index = 1
        for configuration in configurations:
            eligible[configuration] = {
                "early_three_shot": [
                    {"candidate_index": next_index, "configuration": configuration}
                ],
                "late_two_shot": [
                    {
                        "candidate_index": next_index + 1,
                        "configuration": configuration,
                    }
                ],
            }
            next_index += 2
        eligible["telephoto"]["late_two_shot"] = []

        selected, exceptions = select_gate_b_candidates(eligible, configurations)

        self.assertEqual(len(selected), 7)
        self.assertEqual(len({item["candidate_index"] for item in selected}), 7)
        self.assertEqual(len(exceptions), 1)
        self.assertEqual(exceptions[0]["configuration"], "telephoto")
        self.assertEqual(exceptions[0]["requested_stratum"], "late_two_shot")
        self.assertIsNone(exceptions[0]["selected_stratum"])
        self.assertTrue(exceptions[0]["selection_omitted"])

    def test_fails_when_fewer_than_six_unique_samples_remain(self) -> None:
        configurations = ("wide", "normal", "portrait", "telephoto")
        eligible = {
            configuration: {
                "early_three_shot": [
                    {"candidate_index": index, "configuration": configuration}
                ],
                "late_two_shot": [],
            }
            for index, configuration in enumerate(configurations, start=1)
        }

        with self.assertRaisesRegex(ValueError, "six to eight unique candidates"):
            select_gate_b_candidates(eligible, configurations)


if __name__ == "__main__":
    unittest.main()
