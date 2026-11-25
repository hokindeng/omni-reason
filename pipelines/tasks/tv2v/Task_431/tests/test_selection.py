from pathlib import Path
import unittest
from unittest import mock

from src.pipeline import generation, task_contract


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sample_id": f"case-{i}", "ordinal": i} for i in range(5)]

    def test_first_n_is_unchanged(self):
        self.assertEqual(task_contract.select_candidate_rows(self.rows, 2, None), self.rows[:2])
        self.assertEqual(task_contract.select_candidate_rows(self.rows, None, None), self.rows)

    def test_nonconsecutive_ordinals_keep_canonical_ids(self):
        self.assertEqual(task_contract.select_candidate_rows(self.rows, None, (0, 3, 4)), [self.rows[i] for i in (0, 3, 4)])

    def test_invalid_ordinals_are_rejected(self):
        for values in ((), (1, 1), (2, 1), (-1,), (True,), (1.0,), (5,), [0, 1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                task_contract.select_candidate_rows(self.rows, None, values)

    def test_count_and_ordinals_cannot_be_mixed(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            task_contract.select_candidate_rows(self.rows, 1, (0,))

    def test_ordinals_do_not_bypass_missing_census(self):
        with self.assertRaisesRegex(ValueError, "complete census"):
            task_contract.plan_generation(None, None, ordinals=(0,))

    def test_generation_decodes_and_writes_one_window_at_a_time(self):
        rows = [{**self.rows[index], "session_id": "A"} for index in (0, 2, 4)]
        events = []

        def decode(root, candidates):
            self.assertEqual(len(candidates), 1)
            name = candidates[0]["sample_id"]
            events.append(("decode", name))
            return {name: object()}

        def write(candidate, frames, labels, output, *, commit):
            events.append(("write", candidate["sample_id"]))
            return "written", Path(output) / candidate["sample_id"]

        with (mock.patch.object(generation, "load_trusted_generation_candidates", return_value=tuple(rows)) as select,
              mock.patch.object(generation, "_load_selected_gaze_sessions", return_value={"A": ()}),
              mock.patch.object(generation, "_decode_verified_candidate_inputs", side_effect=decode),
              mock.patch.object(generation, "prepare_labels_for_candidate", return_value=()),
              mock.patch.object(generation, "write_sample", side_effect=write)):
            result = generation._generate_from_trusted_sources(Path("census"), Path("gaze"), Path("videos"), Path("output"), commit="a" * 40, ordinals=(0, 2, 4))
        self.assertEqual(select.call_args.kwargs["ordinals"], (0, 2, 4))
        self.assertEqual(result["written"], 3)
        self.assertEqual(events, [(action, row["sample_id"]) for row in rows for action in ("decode", "write")])


if __name__ == "__main__":
    unittest.main()
