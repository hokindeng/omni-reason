from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from core.base import compute_sample_fingerprint
from core.sample import validate_sample
from src.pipeline.config import ROLE_COLOR_DESCRIPTIONS, ROLE_COLORS
from src.pipeline.pipeline import generate, prompt_for_annotations
from src.pipeline.render import (
    add_role_boxes,
    present_roles,
    role_annotation_counts,
    target_frames,
)
from src.pipeline.source import (
    annotation_digest,
    canonical_annotations,
    validate_frozen_source_uri,
)

COMMIT = "1234567890abcdef1234567890abcdef12345678"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Task239PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        (self.raw / "pages").mkdir(parents=True)
        records = []
        for ordinal, category in ((1, "financial_reports"), (2, "manuals")):
            file_name = f"{ordinal:064x}.png"
            page = np.full((1025, 1025, 3), 248, dtype=np.uint8)
            cv2.rectangle(page, (80, 80), (940, 150), (25, 25, 25), 3)
            cv2.putText(
                page,
                f"Document {ordinal}",
                (100, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )
            cv2.rectangle(page, (100, 250), (900, 760), (90, 90, 90), 2)
            image_path = self.raw / "pages" / file_name
            self.assertTrue(cv2.imwrite(str(image_path), page))
            annotations = [
                {
                    "id": ordinal * 100 + 1,
                    "category_id": 11,
                    "category": "Title",
                    "bbox": [80.0, 80.0, 860.0, 70.0],
                },
                {
                    "id": ordinal * 100 + 2,
                    "category_id": 9,
                    "category": "Table",
                    "bbox": [100.0, 250.0, 800.0, 510.0],
                },
                {
                    "id": ordinal * 100 + 3,
                    "category_id": 10,
                    "category": "Text",
                    "bbox": [120.0, 800.0, 600.0, 80.0],
                },
            ]
            records.append(
                {
                    "ordinal": ordinal,
                    "split": "train",
                    "image_id": 1000 + ordinal,
                    "file_name": file_name,
                    "relative_path": f"pages/{file_name}",
                    "source_uri": (
                        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                        "Task_239_document_layout_role_visualization_data-pipeline/"
                        f"pages/{file_name}?versionId=test-{ordinal}"
                    ),
                    "image_sha256": file_sha256(image_path),
                    "width": 1025,
                    "height": 1025,
                    "doc_category": category,
                    "collection": f"test_collection_{ordinal}",
                    "doc_name": f"document_{ordinal}.pdf",
                    "page_no": ordinal,
                    "annotations": annotations,
                    "annotations_sha256": annotation_digest(annotations),
                }
            )
        self.manifest = self.root / "selected_2.jsonl"
        self.manifest.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_fingerprint_contract(self) -> None:
        task = {
            "id": "Task_239",
            "name": "document_layout_role_visualization",
            "modality": "v2v",
        }
        source = {
            "dataset": "DocLayNet core 1.0.0",
            "split": "train",
            "sample_id": "a",
            "uri": "s3://raw/a.png?versionId=1",
        }
        optional = {"page_number": 1, "present_roles": ["Table", "Text"]}
        first = compute_sample_fingerprint(
            {"task": task, "source": source, "optional": optional}
        )
        reordered = compute_sample_fingerprint(
            {
                "task": {
                    "modality": task["modality"],
                    "name": task["name"],
                    "id": task["id"],
                },
                "source": dict(reversed(list(source.items()))),
                "optional": {
                    "present_roles": ["Table", "Text"],
                    "page_number": 1,
                },
            }
        )
        self.assertEqual(first, reordered)
        changed = compute_sample_fingerprint(
            {
                "task": task,
                "source": {**source, "sample_id": "c"},
                "optional": optional,
            }
        )
        self.assertNotEqual(first, changed)

    def test_prompt_hex_values_match_rendered_bgr_colors(self) -> None:
        for role, bgr in ROLE_COLORS.items():
            rgb_hex = "#" + "".join(f"{channel:02X}" for channel in reversed(bgr))
            self.assertIn(rgb_hex, ROLE_COLOR_DESCRIPTIONS[role])

    def test_generation_resume_and_four_file_contract(self) -> None:
        output = self.root / "output"
        first = generate(self.manifest, self.raw, output, COMMIT, num_samples=1)
        self.assertEqual((first["processed"], first["skipped"]), (1, 0))
        second = generate(self.manifest, self.raw, output, COMMIT, num_samples=1)
        self.assertEqual((second["processed"], second["skipped"]), (0, 1))
        sample = output / first["sample_ids"][0]
        metadata = validate_sample(sample, COMMIT)
        self.assertEqual(metadata["optional"]["present_roles"], ["Table", "Title", "Text"])
        self.assertEqual(
            metadata["optional"]["role_annotation_counts"],
            {"Table": 1, "Title": 1, "Text": 1},
        )
        self.assertEqual(metadata["optional"]["annotation_count"], 3)
        prompt = (sample / "prompt.txt").read_text(encoding="utf-8")
        self.assertIn("Table — teal (#14AAB4), temporary legend label at the", prompt)
        self.assertIn("Title — red (#E61414), temporary legend label at the", prompt)
        self.assertIn("Text — blue-violet (#5A5ADC), temporary legend label at the", prompt)
        self.assertLess(prompt.index("Table —"), prompt.index("Title —"))
        self.assertLess(prompt.index("Title —"), prompt.index("Text —"))
        self.assertIn("axis-aligned rectangular bounding box", prompt)
        self.assertIn("one temporary legend label", prompt)
        self.assertIn("number of boxes actually added", prompt)
        self.assertIn("remove the temporary legend label", prompt)
        self.assertNotIn("1 box", prompt)
        self.assertNotIn("3 official boxes", prompt)
        self.assertNotIn("Target-video", prompt)
        for key in ("width", "height", "fps", "num_frames"):
            self.assertEqual(
                metadata["media"]["input"][key], metadata["media"]["target"][key]
            )

    def test_annotation_and_frozen_source_guards(self) -> None:
        valid = {
            "id": 1,
            "category_id": 9,
            "category": "Table",
            "bbox": [-10.0, 20.0, 100.0, 80.0],
        }
        self.assertEqual(canonical_annotations([valid])[0]["bbox"], valid["bbox"])
        for bbox in (
            [float("nan"), 0.0, 10.0, 10.0],
            [1100.0, 0.0, 10.0, 10.0],
            [0.0, 0.0, 0.0, 10.0],
        ):
            with self.assertRaises(ValueError):
                canonical_annotations([{**valid, "bbox": bbox}])
        record = json.loads(self.manifest.read_text(encoding="utf-8").splitlines()[0])
        validate_frozen_source_uri(record)
        with self.assertRaises(ValueError):
            validate_frozen_source_uri({**record, "source_uri": "s3://__OMNI_TV2V_BUCKET__/raw/page.png"})

    def test_independent_regeneration_is_byte_identical(self) -> None:
        first_root = self.root / "first"
        second_root = self.root / "second"
        one = generate(self.manifest, self.raw, first_root, COMMIT, ordinals=[2])
        two = generate(self.manifest, self.raw, second_root, COMMIT, ordinals=[2])
        first_sample = first_root / one["sample_ids"][0]
        second_sample = second_root / two["sample_ids"][0]
        for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
            self.assertEqual(
                (first_sample / name).read_bytes(),
                (second_sample / name).read_bytes(),
            )

    def test_dense_render_uses_one_temporary_badge_and_clean_final_hold(self) -> None:
        page = np.full((1024, 1024, 3), 248, dtype=np.uint8)
        annotations = [
            {
                "id": index,
                "category_id": 4,
                "category": "List-item",
                "bbox": [80.0, 40.0 + index * 20.0, 850.0, 14.0],
            }
            for index in range(42)
        ]
        self.assertEqual(present_roles(annotations), ["List-item"])
        self.assertEqual(role_annotation_counts(annotations), {"List-item": 42})
        prompt = prompt_for_annotations(annotations)
        self.assertIn(
            "List-item — gold (#FFD200), temporary legend label at the", prompt
        )
        self.assertNotIn("42 boxes", prompt)

        rendered = list(target_frames(page, annotations))
        expected_final = add_role_boxes(page, annotations, "List-item")
        np.testing.assert_array_equal(rendered[-1], expected_final)
        self.assertFalse(np.array_equal(rendered[12], expected_final))
        for frame in rendered[-24:]:
            np.testing.assert_array_equal(frame, expected_final)


if __name__ == "__main__":
    unittest.main()
