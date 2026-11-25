"""Task 234 deterministic contract regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DEFAULT_CONFIG,
    PROMPT_TEMPLATE,
    build_prompt,
    normalize_action_description,
)
from src.pipeline.pipeline import (  # noqa: E402
    generate_candidate,
    select_candidates,
    validate_sample_dir,
)
from src.pipeline.source import load_candidates  # noqa: E402


COMMIT = "a" * 40


class Task234Tests(unittest.TestCase):
    def test_prompt_bytes_are_frozen(self) -> None:
        label = "  Pushing a cup so that it falls off the table  "
        action = "pushing a cup so that it falls off the table"
        self.assertEqual(normalize_action_description(label), action)
        prompt = build_prompt(label)
        self.assertEqual(
            prompt,
            PROMPT_TEMPLATE.format(action_description=action),
        )
        self.assertFalse(prompt.encode("utf-8").endswith(b"\n"))
        self.assertEqual(normalize_action_description("USA object"), "uSA object")

    def test_split_rule(self) -> None:
        self.assertEqual(DEFAULT_CONFIG.split_frame(10), 4)
        self.assertEqual(DEFAULT_CONFIG.split_frame(11), 4)
        self.assertEqual(DEFAULT_CONFIG.split_frame(12), 4)
        with self.assertRaisesRegex(ValueError, "at least two"):
            DEFAULT_CONFIG.split_frame(1)

    def _make_raw(self, root: Path) -> None:
        (root / "annotations").mkdir(parents=True)
        (root / "videos").mkdir(parents=True)
        train = [
            {
                "id": "10",
                "label": "Pushing a cup so that it falls off the table",
                "template": "Pushing [something] so that it falls off the table",
                "placeholders": ["a cup"],
            },
            {
                "id": "2",
                "label": "Pretending to push a box",
                "template": "Pretending to push [something]",
                "placeholders": ["a box"],
            },
        ]
        validation = [
            {
                "id": "20",
                "label": "Pushing a can so it almost falls off but doesn't",
                "template": "Pushing [something] so that it almost falls off but doesn't",
                "placeholders": ["a can"],
            }
        ]
        (root / "annotations" / "train.json").write_text(
            json.dumps(train), encoding="utf-8"
        )
        (root / "annotations" / "validation.json").write_text(
            json.dumps(validation), encoding="utf-8"
        )
        for video_id in ("2", "10", "20"):
            size = "95x64" if video_id == "2" else "96x64"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc=size={size}:rate=12:duration=1",
                    "-frames:v",
                    "12",
                    "-c:v",
                    "libvpx-vp9",
                    "-lossless",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    str(root / "videos" / f"{video_id}.webm"),
                ],
                check=True,
            )

    def test_inventory_order_generation_resume_and_decoded_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            output = root / "output"
            self._make_raw(raw)
            inventory, candidates = load_candidates(raw, require_videos=True)
            self.assertEqual(inventory["split_counts"], {"train": 2, "validation": 1})
            self.assertEqual([item.video_id for item in candidates], ["2", "10", "20"])
            self.assertEqual(
                [
                    item.index
                    for item in select_candidates(
                        candidates,
                        num_samples=2,
                        selected_indexes=[],
                    )
                ],
                [0, 1],
            )
            candidate = candidates[0]
            first = generate_candidate(
                candidate,
                output_root=output,
                commit=COMMIT,
                verify_decoded_frames=True,
            )
            self.assertEqual(first["state"], "generated")
            self.assertTrue(first["decoded_frame_match"])
            self.assertEqual(first["source_num_frames"], 12)
            self.assertEqual(first["input_num_frames"], 4)
            self.assertEqual(first["target_num_frames"], 8)
            self.assertEqual(first["source_width"], 95)
            self.assertEqual(first["output_width"], 96)
            self.assertEqual(first["right_padding_pixels"], 1)
            sample = output / candidate.sample_id
            prompt_bytes = (sample / "prompt.txt").read_bytes()
            self.assertEqual(prompt_bytes, build_prompt(candidate.official_filled_label).encode())
            second = generate_candidate(
                candidate,
                output_root=output,
                commit=COMMIT,
                verify_decoded_frames=True,
            )
            self.assertEqual(second["state"], "verified-existing")
            self.assertEqual(first["files"], second["files"])
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(metadata["media"]["input"]["width"], 96)
            self.assertEqual(metadata["media"]["input"]["height"], 64)
            self.assertEqual(
                metadata["optional"]["canonical_packaging"],
                {
                    "source_width": 95,
                    "source_height": 64,
                    "output_width": 96,
                    "output_height": 64,
                    "right_padding_pixels": 1,
                    "bottom_padding_pixels": 0,
                },
            )
            validate_metadata(
                metadata,
                sample_id=candidate.sample_id,
                expected_commit=COMMIT,
                require_1_2=True,
            )
            changed = json.loads(json.dumps(metadata))
            changed["pipeline"]["commit"] = "b" * 40
            self.assertEqual(
                compute_sample_fingerprint(metadata),
                compute_sample_fingerprint(changed),
            )
            (sample / "extra.txt").write_text("unexpected", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly"):
                validate_sample_dir(
                    sample,
                    candidate=candidate,
                    expected_commit=COMMIT,
                )


if __name__ == "__main__":
    unittest.main()
