from __future__ import annotations

import json
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TAOSource, Task248Pipeline  # noqa: E402
from src.pipeline.render import instance_color, render_target_frame  # noqa: E402
from scripts.publish_validation import build_generation_identity  # noqa: E402
from src.pipeline.source import canonical_bytes  # noqa: E402


class Task248ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="task248-test-")
        self.root = Path(self.temporary.name)
        self.raw_root = self.root / "raw"
        self.output_root = self.root / "output"
        self._write_fixture()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_fixture(self) -> None:
        for split, path_split in (("train", "train"), ("validation", "val")):
            video_name = f"{path_split}/Fixture/demo_{split}"
            images = []
            for frame_number in range(5):
                relative = f"{video_name}/frame{frame_number:04d}.jpg"
                destination = self.raw_root / "frames" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                image = Image.new("RGB", (160, 120), (25 + 10 * frame_number, 45, 65))
                draw = ImageDraw.Draw(image)
                draw.ellipse((105, 25, 135, 55), fill=(180, 180, 20))
                image.save(destination, quality=95, subsampling=0)
                images.append(
                    {
                        "id": 1000 + frame_number,
                        "video": video_name,
                        "width": 160,
                        "height": 120,
                        "file_name": relative,
                        "frame_index": 10 * frame_number,
                        "video_id": 1,
                    }
                )
            annotations = []
            annotation_id = 1
            for frame_number in (0, 1, 4):
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": 1000 + frame_number,
                        "video_id": 1,
                        "track_id": 100,
                        "category_id": 10,
                        "bbox": [10 + 3 * frame_number, 10, 35, 30],
                    }
                )
                annotation_id += 1
            for frame_number in range(5):
                for track_id, category_id, bbox in (
                    (101, 10, [60, 55 - 2 * frame_number, 30, 35]),
                    (200, 20, [105, 25, 30, 30]),
                    (300, 30, [125, 75, 20, 20]),
                ):
                    annotations.append(
                        {
                            "id": annotation_id,
                            "image_id": 1000 + frame_number,
                            "video_id": 1,
                            "track_id": track_id,
                            "category_id": category_id,
                            "bbox": bbox,
                        }
                    )
                    annotation_id += 1
            data = {
                "videos": [
                    {
                        "id": 1,
                        "width": 160,
                        "height": 120,
                        "name": video_name,
                        "neg_category_ids": [],
                        "not_exhaustive_category_ids": (
                            [30] if split == "validation" else []
                        ),
                        "metadata": {"dataset": "Fixture"},
                    }
                ],
                "images": images,
                "tracks": [
                    {"id": 100, "category_id": 10, "video_id": 1},
                    {"id": 101, "category_id": 10, "video_id": 1},
                    {"id": 200, "category_id": 20, "video_id": 1},
                    {"id": 300, "category_id": 30, "video_id": 1},
                ],
                "annotations": annotations,
                "categories": [
                    {"id": 10, "name": "fire_hydrant", "frequency": "r"},
                    {"id": 20, "name": "custom_prop", "frequency": "freeform"},
                    {"id": 30, "name": "dog", "frequency": "f"},
                ],
            }
            annotation_path = (
                self.raw_root / "annotations" / f"{split}_with_freeform.json"
            )
            annotation_path.parent.mkdir(parents=True, exist_ok=True)
            annotation_path.write_text(json.dumps(data), encoding="utf-8")

    def _source(self) -> TAOSource:
        return TAOSource(
            raw_root=self.raw_root,
            raw_s3_prefix=None,
            aws_profile=None,
            source_inventory=None,
            require_official_counts=False,
        )

    def _pipeline(self, source: TAOSource) -> Task248Pipeline:
        return Task248Pipeline(
            PipelineConfig(
                raw_root=self.raw_root,
                raw_s3_prefix=None,
                aws_profile=None,
                source_inventory=None,
                output_root=self.output_root,
                repository_root=REPOSITORY_ROOT,
                formal=False,
                require_official_counts=False,
            ),
            source,
        )

    def test_federated_selection_and_identity(self) -> None:
        source = self._source()
        candidates = source.candidates()
        self.assertEqual(
            [candidate.stable_key for candidate in candidates],
            [
                "train:video=1:category=10",
                "train:video=1:category=30",
                "validation:video=1:category=10",
            ],
        )
        report = source.inventory_report()
        self.assertEqual(
            [
                split["excluded_non_lvis_positive_pair_count"]
                for split in report["split_reports"]
            ],
            [1, 1],
        )
        self.assertNotIn("freeform", report["target_frequency_candidate_counts"])
        target = candidates[0]
        self.assertEqual(target.category_prompt, "fire hydrant")
        self.assertEqual(target.category_frequency, "r")
        self.assertEqual(target.instance_count, 2)
        self.assertEqual(target.reappearing_instance_numbers, (1,))
        self.assertEqual(target.distractor_category_ids, (20, 30))
        self.assertEqual(target.visible_instance_numbers(2), (2,))

    def test_render_preserves_distractor_and_reuses_color(self) -> None:
        source = self._source()
        candidate = source.candidates()[0]
        rendered = []
        originals = []
        for frame_index in (0, 2, 4):
            with Image.open(source.open_frame(candidate, frame_index)) as image:
                original = image.convert("RGB")
            originals.append(original)
            rendered.append(render_target_frame(candidate, frame_index, original))
        self.assertEqual(rendered[0].getpixel((10, 10)), instance_color(1))
        self.assertEqual(rendered[4 // 2].getpixel((22, 10)), instance_color(1))
        self.assertEqual(rendered[1].getpixel((60, 51)), instance_color(2))
        for original, target in zip(originals, rendered, strict=True):
            self.assertEqual(target.getpixel((120, 40)), original.getpixel((120, 40)))

    def test_validation_run_uses_workflow_generation_identity(self) -> None:
        commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        source_digest = "1" * 64
        payload_digest = "2" * 64
        identity, config = build_generation_identity(
            commit=commit,
            source_inventory_digest=source_digest,
            candidate_indices=[11, 35, 146],
            payload_plan_digest=payload_digest,
        )
        self.assertEqual(identity["code_commit"], commit)
        self.assertEqual(identity["source_inventory_sha256"], source_digest)
        self.assertEqual(
            identity["config_sha256"],
            hashlib.sha256(canonical_bytes(config)).hexdigest(),
        )
        self.assertEqual(
            len(hashlib.sha256(canonical_bytes(identity)).hexdigest()),
            64,
        )
        changed, _ = build_generation_identity(
            commit=commit,
            source_inventory_digest=source_digest,
            candidate_indices=[11, 35, 147],
            payload_plan_digest=payload_digest,
        )
        self.assertNotEqual(
            hashlib.sha256(canonical_bytes(identity)).hexdigest(),
            hashlib.sha256(canonical_bytes(changed)).hexdigest(),
        )

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "FFmpeg and FFprobe are required",
    )
    def test_end_to_end_video_and_frozen_prompt(self) -> None:
        source = self._source()
        pipeline = self._pipeline(source)
        candidate = source.candidates()[0]
        result = pipeline.generate((candidate,))[0]
        self.assertEqual(result["status"], "generated")
        sample = self.output_root / candidate.sample_id
        expected_prompt = (
            'Track every "fire hydrant" instance in the video. Draw a bounding '
            "box around each fire hydrant instance in every frame where it is "
            "visible, give each instance its own fixed color and instance number, "
            "keep the same color and number when an instance leaves and re-enters "
            "the view, and do not mark any object of other categories. Keep "
            "everything else in the video unchanged."
        ).encode("utf-8")
        self.assertEqual((sample / "prompt.txt").read_bytes(), expected_prompt)
        self.assertFalse(expected_prompt.endswith(b"\n"))
        resumed = pipeline.generate((candidate,))[0]
        self.assertEqual(resumed["status"], "skipped-valid-existing")


if __name__ == "__main__":
    unittest.main()
