from __future__ import annotations

import sys
import unittest
import json
import copy
import tempfile
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import FRAME_COUNT, GATE_B_PAIRS, PROMPT_TEMPLATE
from src.pipeline.full import (
    FULL_SPLITS,
    build_full_census,
    census_split,
    validate_full_census,
)
from src.pipeline.pipeline import build_raw_identity, format_sample_id
from src.pipeline.render import (
    CALLOUT_FONT_SIZE,
    FORMULA_FONT_SIZE,
    READABILITY_MARGINS,
    SOURCE_AXIS_FONT_SIZE,
    SOURCE_LEGEND_FONT_SIZE,
    SOURCE_TICK_FONT_SIZE,
    SOURCE_TITLE_FONT_SIZE,
    _formula_box,
    _formula_lines,
    enlarge_source_typography,
    pad_even,
    render_frame,
)
from src.pipeline.source import JSONNaNNormalizer, choose_qa, resolve_trace


def line_annotation() -> dict:
    return {
        "image_index": 151,
        "type": "dot_line",
        "models": [
            {
                "name": "OECD members", "x": [0, 1], "y": [3.4, 3.55075785294118],
                "bboxes": [{"x": 100, "y": 200, "w": 12, "h": 12}, {"x": 300, "y": 80, "w": 12, "h": 12}],
            },
            {
                "name": "Korea (Republic)", "x": [0, 1], "y": [3.3, 3.471572],
                "bboxes": [{"x": 100, "y": 220, "w": 12, "h": 12}, {"x": 300, "y": 95, "w": 12, "h": 12}],
            },
        ],
        "general_figure_info": {
            "plot_info": {"bbox": {"x": 50, "y": 30, "w": 400, "h": 280}},
            "x_axis": {"major_labels": {"values": ["2007", "2014"], "bboxes": [{"x": 95, "y": 310, "w": 20, "h": 12}, {"x": 295, "y": 310, "w": 20, "h": 12}]}},
            "y_axis": {"major_labels": {"values": ["0", "1"], "bboxes": [{"x": 20, "y": 300, "w": 10, "h": 12}, {"x": 20, "y": 200, "w": 10, "h": 12}]}},
            "legend": {"items": [
                {"model": "OECD members", "preview": {"bbox": {"x": 460, "y": 260, "w": 20, "h": 20}}, "label": {"bbox": {"x": 485, "y": 260, "w": 90, "h": 20}}},
                {"model": "Korea (Republic)", "preview": {"bbox": {"x": 460, "y": 285, "w": 20, "h": 20}}, "label": {"bbox": {"x": 485, "y": 285, "w": 100, "h": 20}}},
            ]},
        },
    }


def hbar_annotation() -> dict:
    return {
        "image_index": 7094,
        "type": "hbar_categorical",
        "models": [
            {"name": "1970", "x": [2303000, 985000, 5700000], "y": ["El Salvador", "Gabon", "Guatemala"], "bboxes": [{"x": 109, "y": 300, "w": 100, "h": 24}, {"x": 109, "y": 200, "w": 50, "h": 24}, {"x": 109, "y": 100, "w": 240, "h": 24}]},
            {"name": "1971", "x": [3724000, 1296000, 5298000], "y": ["El Salvador", "Gabon", "Guatemala"], "bboxes": [{"x": 109, "y": 275, "w": 150, "h": 24}, {"x": 109, "y": 175, "w": 60, "h": 24}, {"x": 109, "y": 75, "w": 220, "h": 24}]},
        ],
        "general_figure_info": {
            "plot_info": {"bbox": {"x": 109, "y": 35, "w": 450, "h": 300}},
            "x_axis": {"major_labels": {"values": ["0", "1M"], "bboxes": [{"x": 105, "y": 335, "w": 10, "h": 12}, {"x": 200, "y": 335, "w": 20, "h": 12}]}},
            "y_axis": {"major_labels": {"values": ["El Salvador", "Gabon", "Guatemala"], "bboxes": [{"x": 20, "y": 285, "w": 80, "h": 12}, {"x": 50, "y": 185, "w": 50, "h": 12}, {"x": 30, "y": 85, "w": 70, "h": 12}]}},
            "legend": {"items": [
                {"model": "1970", "preview": {"bbox": {"x": 580, "y": 180, "w": 20, "h": 20}}, "label": {"bbox": {"x": 605, "y": 180, "w": 40, "h": 20}}},
                {"model": "1971", "preview": {"bbox": {"x": 580, "y": 205, "w": 20, "h": 20}}, "label": {"bbox": {"x": 605, "y": 205, "w": 40, "h": 20}}},
            ]},
        },
    }


class PipelineTests(unittest.TestCase):
    def test_split_census_accounts_for_every_plot_and_binds_raw_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            raw_root = Path(temporary_name)
            (raw_root / "png").mkdir()
            eligible_annotation = line_annotation()
            excluded_annotation = copy.deepcopy(eligible_annotation)
            excluded_annotation["image_index"] = 152
            (raw_root / "annotations.json").write_text(
                json.dumps([eligible_annotation, excluded_annotation]), encoding="utf-8"
            )
            (raw_root / "qa_pairs_V2.json").write_text(
                json.dumps(
                    {
                        "qa_pairs": [
                            {
                                "image_index": 151,
                                "question_id": 3581,
                                "qid": "A8",
                                "question_string": (
                                    "In 2014, what is the difference between OECD members "
                                    "and Korea (Republic)?"
                                ),
                                "answer": 0.07918585294117975,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for image_index in (151, 152):
                Image.new("RGB", (8, 8), "white").save(
                    raw_root / "png" / f"{image_index}.png"
                )
            manifest_path = raw_root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema": "task240-plotqa-raw-manifest/1",
                        "dataset": "PlotQA v2",
                        "split": "validation",
                        "files": build_raw_identity(
                            raw_root,
                            raw_root / "annotations.json",
                            raw_root / "qa_pairs_V2.json",
                        ),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            report = census_split(
                split="validation",
                raw_root=raw_root,
                raw_manifest_path=manifest_path,
            )
            self.assertEqual(report["publisher_plot_count"], 2)
            self.assertEqual(report["eligible_count"], 1)
            self.assertEqual(report["excluded_count"], 1)
            self.assertEqual(report["eligible"][0]["image_index"], 151)
            self.assertEqual(
                report["exclusions"][0],
                {
                    "image_index": 152,
                    "reason": "no_supported_quantitative_qa",
                    "attempted_qids": [],
                },
            )

    def test_full_census_assigns_unique_global_ordinals_across_splits(self) -> None:
        reports = {}
        split_sizes = {"train": 2, "validation": 1, "test": 2}
        for split in FULL_SPLITS:
            eligible = [
                {
                    "image_index": index,
                    "question_id": 1000 + index,
                    "qid": "A8",
                    "operation": "difference",
                    "plot_type": "dot_line",
                }
                for index in range(split_sizes[split])
            ]
            reports[split] = {
                "split": split,
                "publisher_plot_count": len(eligible) + 1,
                "qa_count": 10,
                "qa_plot_count": len(eligible) + 1,
                "eligible_count": len(eligible),
                "excluded_count": 1,
                "eligible": eligible,
                "exclusions": [
                    {
                        "image_index": 999,
                        "reason": "no_supported_quantitative_qa",
                        "attempted_qids": [],
                    }
                ],
                "raw_manifest_sha256": "a" * 64,
                "raw_identity": {},
            }
        commit = "b" * 40
        census = build_full_census(reports, commit, expected_publisher_count=8)
        self.assertEqual(census["eligible_count"], 5)
        self.assertEqual(census["publisher_plot_count"], 8)
        self.assertEqual(census["splits"]["train"]["ordinal_start"], 0)
        self.assertEqual(census["splits"]["validation"]["ordinal_start"], 2)
        self.assertEqual(census["splits"]["test"]["ordinal_start"], 3)
        self.assertEqual(
            [
                row["global_ordinal"]
                for split in FULL_SPLITS
                for row in census["splits"][split]["eligible"]
            ],
            list(range(5)),
        )
        validate_full_census(census, expected_commit=commit, expected_publisher_count=8)

        tampered = copy.deepcopy(census)
        tampered["splits"]["test"]["eligible"][0]["global_ordinal"] = 0
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate_full_census(
                tampered, expected_commit=commit, expected_publisher_count=8
            )

    def test_gate_b_pairing_freezes_eight_unique_plots(self) -> None:
        self.assertEqual(len(GATE_B_PAIRS), 8)
        self.assertEqual(len({image for image, _ in GATE_B_PAIRS}), 8)
        report = json.loads((ROOT / "design/2026-08-08-gate-b-risk-roster.json").read_text())
        self.assertEqual(
            [(row["image_index"], row["question_id"]) for row in report["pairs"]],
            list(GATE_B_PAIRS),
        )

    def test_missing_or_nonfinite_operand_fails_closed(self) -> None:
        annotation = line_annotation()
        annotation["models"][0]["y"][1] = None
        with self.assertRaisesRegex(ValueError, "missing or non-numeric"):
            resolve_trace(
                annotation,
                {
                    "qid": "A8",
                    "question_string": "In 2014, difference between OECD members and Korea (Republic)",
                    "answer": 0.07918585294117975,
                },
            )

        annotation = line_annotation()
        annotation["models"][0]["y"][1] = float("inf")
        with self.assertRaisesRegex(ValueError, "not finite"):
            resolve_trace(
                annotation,
                {
                    "qid": "A8",
                    "question_string": "In 2014, difference between OECD members and Korea (Republic)",
                    "answer": 0.07918585294117975,
                },
            )

    def test_a8_resolves_two_series_at_one_year(self) -> None:
        qa = {
            "qid": "A8",
            "question_string": "In the year 2014, what is the difference between the Logistic performance index in OECD members and Logistic performance index in Korea (Republic) ?",
            "answer": 0.07918585294117975,
        }
        trace = resolve_trace(line_annotation(), qa)
        self.assertEqual(trace.operation, "difference")
        self.assertEqual([(item.model, item.category) for item in trace.operands], [("OECD members", "2014"), ("Korea (Republic)", "2014")])

    def test_difference_direction_follows_question_order(self) -> None:
        trace = resolve_trace(
            line_annotation(),
            {
                "qid": "A8",
                "question_string": "In 2014, what is the difference between Korea (Republic) and OECD members?",
                "answer": -0.07918585294117975,
            },
        )
        self.assertEqual(
            [item.model for item in trace.operands],
            ["Korea (Republic)", "OECD members"],
        )

    def test_a7_resolves_complete_series_average(self) -> None:
        qa = {
            "qid": "A7",
            "question_string": "What is the average amount of loans disbursed in 1971 per country ?",
            "answer": 3439333.3333333335,
        }
        trace = resolve_trace(hbar_annotation(), qa)
        self.assertEqual(trace.operation, "average")
        self.assertEqual(len(trace.operands), 3)
        self.assertEqual(
            trace.expression,
            "mean(3 highlighted values) -> 3,439,333.33",
        )

    def test_answer_mismatch_fails_closed(self) -> None:
        qa = {
            "qid": "A8",
            "question_string": "In the year 2014, what is the difference between OECD members and Korea (Republic) ?",
            "answer": 9,
        }
        with self.assertRaisesRegex(ValueError, "disagrees"):
            resolve_trace(line_annotation(), qa)

    def test_choose_qa_uses_frozen_priority(self) -> None:
        chosen = choose_qa([
            {"qid": "A7", "question_id": 3},
            {"qid": "A8", "question_id": 9},
            {"qid": "A8", "question_id": 4},
            {"qid": "M4", "question_id": 1},
        ])
        self.assertEqual(chosen["qid"], "A8")
        self.assertEqual(chosen["question_id"], 4)

    def test_clean_opening_and_later_overlay(self) -> None:
        image = pad_even(Image.new("RGB", (641, 360), "white"))
        trace = resolve_trace(
            line_annotation(),
            {"qid": "A8", "question_string": "In 2014, difference between OECD members and Korea (Republic)", "answer": 0.07918585294117975},
        )
        first = render_frame(image, 0, line_annotation(), trace)
        later = render_frame(image, FRAME_COUNT - 1, line_annotation(), trace)
        self.assertIsNone(ImageChops.difference(image, first).getbbox())
        self.assertIsNotNone(ImageChops.difference(image, later).getbbox())

    def test_formula_card_respects_canvas_and_is_enlarged(self) -> None:
        trace = resolve_trace(
            line_annotation(),
            {
                "qid": "A8",
                "question_string": "In 2014, difference between OECD members and Korea (Republic)",
                "answer": 0.07918585294117975,
            },
        )
        card = _formula_box(640, 360, line_annotation(), trace)
        self.assertLessEqual(card[2] - card[0], 640 - 32)
        self.assertGreaterEqual(card[3] - card[1], 138)
        self.assertEqual(
            _formula_lines(trace.expression),
            ("3.550758 - 3.471572", "-> 0.07918585"),
        )

    def test_prompt_has_no_fixed_duration_and_no_chain_of_thought(self) -> None:
        self.assertIn("readability-enhanced rendering", PROMPT_TEMPLATE)
        self.assertIn("Enlarge its title, axis titles, tick labels, legend text, and numbers", PROMPT_TEMPLATE)
        self.assertIn("preserving every plotted value, data mark, and quantitative relationship", PROMPT_TEMPLATE)
        self.assertNotIn("unchanged chart", PROMPT_TEMPLATE)
        self.assertIn("Start each evidence trace at the relevant legend swatch", PROMPT_TEMPLATE)
        self.assertIn("do not show free-form chain-of-thought", PROMPT_TEMPLATE)
        self.assertNotIn("8-second", PROMPT_TEMPLATE)
        self.assertNotIn("eight-second", PROMPT_TEMPLATE)
        self.assertNotIn("one second", PROMPT_TEMPLATE)

    def test_sample_ids_are_standard_sequential_ids(self) -> None:
        self.assertEqual(
            format_sample_id(0),
            "Task_240_scientific_plot_reasoning_visualization_000000000",
        )
        self.assertEqual(
            format_sample_id(7),
            "Task_240_scientific_plot_reasoning_visualization_000000007",
        )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            format_sample_id(-1)

    def test_visual_annotation_fonts_are_enlarged(self) -> None:
        self.assertGreaterEqual(CALLOUT_FONT_SIZE, 26)
        self.assertGreaterEqual(FORMULA_FONT_SIZE, 38)
        self.assertGreaterEqual(SOURCE_TITLE_FONT_SIZE, 28)
        self.assertGreaterEqual(SOURCE_AXIS_FONT_SIZE, 26)
        self.assertGreaterEqual(SOURCE_TICK_FONT_SIZE, 22)
        self.assertGreaterEqual(SOURCE_LEGEND_FONT_SIZE, 24)

    def test_source_typography_is_enlarged_without_resampling_data_marks(self) -> None:
        source = Image.new("RGB", (641, 360), "white")
        source.putpixel((306, 86), (11, 22, 33))
        annotation = line_annotation()
        annotation["general_figure_info"]["title"] = {
            "text": "Readable scientific title",
            "bbox": {"x": 70, "y": 5, "w": 150, "h": 14},
        }
        annotation["general_figure_info"]["x_axis"]["label"] = {
            "text": "Years", "bbox": {"x": 280, "y": 338, "w": 35, "h": 14},
        }
        annotation["general_figure_info"]["y_axis"]["label"] = {
            "text": "Rating", "bbox": {"x": 2, "y": 140, "w": 14, "h": 45},
        }
        readable, transformed = enlarge_source_typography(source, annotation)
        left, top, right, bottom = READABILITY_MARGINS
        raw_width = 641 + left + right
        raw_height = 360 + top + bottom
        self.assertEqual(
            readable.size,
            (raw_width + raw_width % 2, raw_height + raw_height % 2),
        )
        self.assertEqual(readable.getpixel((306 + left, 86 + top)), (11, 22, 33))
        self.assertEqual(
            transformed["models"][0]["bboxes"][1]["x"],
            annotation["models"][0]["bboxes"][1]["x"] + left,
        )
        enlarged_tick = transformed["general_figure_info"]["y_axis"]["major_labels"]["bboxes"][0]
        self.assertGreater(enlarged_tick["h"], annotation["general_figure_info"]["y_axis"]["major_labels"]["bboxes"][0]["h"])

    def test_nan_normalizer_preserves_string_content_and_chunk_boundaries(self) -> None:
        reader = JSONNaNNormalizer(BytesIO(b'{"text":"NaN","value":NaN,"x":1}'))
        chunks = []
        while True:
            chunk = reader.read(2)
            if not chunk:
                break
            chunks.append(chunk)
        self.assertEqual(b"".join(chunks), b'{"text":"NaN","value":null,"x":1}')


if __name__ == "__main__":
    unittest.main()
