from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.choices import build_choice_set  # noqa: E402
from pipeline.config import (  # noqa: E402
    INVENTORY_SCHEMA,
    OPTION_LABELS,
    build_prompt,
    validate_prompt,
)
from pipeline.media import audit_pair, caption_layout, stream_types  # noqa: E402
from pipeline.pipeline import Task566Pipeline  # noqa: E402


class Task566Tests(unittest.TestCase):
    def _source(self, path: Path) -> None:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=6:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1000:duration=1",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                str(path),
            ],
            check=True,
        )

    def _inventory(self, source: Path, path: Path) -> dict:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        captions = [
            "A red pattern moves across a blue background.",
            "A person rides a bicycle along a city street.",
            "A dog jumps over a small obstacle in a park.",
            "A woman prepares vegetables beside a kitchen counter.",
        ]
        inventory = {
            "schema_version": INVENTORY_SCHEMA,
            "source_revision": "2a66ec0c10e168492feceb45cc5a08d42550f9e3",
            "raw_prefix": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/example/",
            "join_sha256": "1" * 64,
            "archive_sha256": "2" * 64,
            "screening_sha256": "3" * 64,
            "smoke_allows_unscreened": False,
            "candidate_count": 4,
            "eligible_count": 4,
            "formal_eligible_count": 4,
            "exclusion_count": 0,
            "candidates": [
                {
                    "archive_member": "example.mp4",
                    "video_id": f"example-{ordinal}",
                    "source_start": "0:00:00.000",
                    "source_end": "0:00:01.000",
                    "caption": caption,
                    "caption_characters": len(caption),
                    "matching_score": 0.9,
                    "desirable_filtering": "desirable",
                    "metadata_row_number": ordinal + 1,
                    "clip_index": ordinal,
                    "source": {
                        "bucket": "__OMNI_TV2V_BUCKET__",
                        "key": f"raw/example-{ordinal}.mp4",
                        "version_id": "version",
                        "bytes": source.stat().st_size,
                        "sha256": digest,
                    },
                    "probe": {
                        "streams": [],
                        "format": {"duration": "1.000"},
                        "ffprobe_ok": True,
                        "full_video_decode_ok": True,
                    },
                    "screening": {
                        "sha256": digest,
                        "disposition": "clear",
                        "method": "fixture",
                    },
                    "formal_eligible": True,
                    "eligible": True,
                    "exclusion_reasons": [],
                    "ordinal": ordinal,
                }
                for ordinal, caption in enumerate(captions)
            ],
        }
        path.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        return inventory

    def test_prompt_contains_one_exact_answer_and_four_unique_options(self) -> None:
        options = [
            "A dog runs outside.",
            "A person cooks dinner.",
            "A child climbs a tree.",
            "A cyclist crosses a street.",
        ]
        prompt = build_prompt(options)
        validate_prompt(prompt, options, options[2])
        self.assertEqual(sum(prompt.count(option) for option in options), 4)
        self.assertNotIn("panda", prompt.casefold())
        with self.assertRaisesRegex(ValueError, "unique"):
            build_prompt([options[0], options[0], options[2], options[3]])

    def test_caption_layout_scales_and_wraps_without_geometry_normalization(
        self,
    ) -> None:
        short = caption_layout("A person walks outside.", 320, 180)
        long = caption_layout(
            "A person carefully prepares vegetables while standing beside a kitchen counter.",
            1280,
            720,
        )
        self.assertLess(short.band_height, 180)
        self.assertLess(long.band_height, 720)
        self.assertGreaterEqual(len(long.lines), 1)

    def test_generation_resume_audit_and_fresh_reproduction(self) -> None:
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            source = temporary / "source.mp4"
            self._source(source)
            inventory_path = temporary / "inventory.json"
            inventory = self._inventory(source, inventory_path)
            observed = [
                build_choice_set(inventory["candidates"], index) for index in range(4)
            ]
            self.assertEqual(
                [choice["correct_option_label"] for choice in observed], list(OPTION_LABELS)
            )
            cache = temporary / "cache"
            cached = (
                cache
                / inventory["candidates"][0]["source"]["sha256"]
                / "input_video.mp4"
            )
            cached.parent.mkdir(parents=True)
            shutil.copy2(source, cached)
            first = temporary / "first"
            pipeline = Task566Pipeline(inventory_path, cache, first, commit=commit)
            initial = pipeline.run([0])
            self.assertEqual(len(initial["generated"]), 1)
            resumed = pipeline.run([0])
            self.assertEqual(len(resumed["skipped"]), 1)
            directory = first / initial["generated"][0]
            metadata = json.loads(
                (directory / "metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stream_types(directory / "input_video.mp4"), ("video",))
            self.assertEqual(stream_types(directory / "target_video.mp4"), ("video",))
            self.assertEqual(
                set(path.name for path in directory.iterdir()),
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            options = metadata["optional"]["caption_options"]
            self.assertEqual(len(options), 4)
            self.assertEqual(len({item["text"] for item in options}), 4)
            self.assertEqual(metadata["optional"]["correct_option_label"], "A")
            prompt_text = (directory / "prompt.txt").read_text(encoding="utf-8")
            self.assertEqual(sum(item["text"] in prompt_text for item in options), 4)
            relationship = audit_pair(
                directory / "input_video.mp4",
                directory / "target_video.mp4",
                metadata["optional"]["caption_layout"]["band_height"],
            )
            self.assertTrue(relationship["outside_caption_band_frame_hashes_identical"])
            second = temporary / "second"
            Task566Pipeline(inventory_path, cache, second, commit=commit).run([0])
            for name in (
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
            ):
                self.assertEqual(
                    hashlib.sha256((directory / name).read_bytes()).hexdigest(),
                    hashlib.sha256(
                        (second / directory.name / name).read_bytes()
                    ).hexdigest(),
                )

    def test_unscreened_record_requires_explicit_smoke_mode(self) -> None:
        pipeline = Task566Pipeline.__new__(Task566Pipeline)
        pipeline.inventory = {
            "candidates": [{"eligible": True, "formal_eligible": False, "ordinal": 0}]
        }
        pipeline.allow_smoke_only = False
        with self.assertRaisesRegex(ValueError, "smoke"):
            pipeline._record(0)


if __name__ == "__main__":
    unittest.main()
