from __future__ import annotations

import copy
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import compute_sample_fingerprint
from src.pipeline import TaskPipeline
from src.pipeline import config as defaults
from src.pipeline.pipeline import S3RangeFile


def write_archive(path: Path, root: str, clips: tuple[str, ...], *, omit: str | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for clip in clips:
            for index in range(100):
                member = f"{root}/{clip}/{index:08d}.png"
                if member != omit:
                    archive.writestr(member, b"png-placeholder")


def solid_png(red: int, green: int, blue: int, width: int = 32, height: int = 18) -> bytes:
    signature = b"\x89PNG\r\n\x1a\n"

    def chunk(name: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + name
            + payload
            + struct.pack(">I", zlib.crc32(name + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes((red, green, blue)) * width
    pixels = b"".join(b"\x00" + row for _ in range(height))
    return (
        signature
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def write_png_archive(path: Path, root: str, *, target: bool):
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(100):
            value = (index * 7 + (31 if target else 0)) % 256
            archive.writestr(
                f"{root}/000/{index:08d}.png",
                solid_png(value, (value * 3) % 256, (value * 5) % 256),
            )


def write_vimeo_archives(
    input_path: Path,
    target_path: Path,
    *,
    clip: str = "00001/0266",
    png: bool = False,
    omit_target: str | None = None,
):
    input_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(input_path, "w") as input_archive, zipfile.ZipFile(
        target_path, "w"
    ) as target_archive:
        for frame_number in range(1, defaults.VIMEO_NATIVE_FRAMES + 1):
            name = f"im{frame_number}.png"
            input_member = f"vimeo_denoising_test/input/{clip}/{name}"
            target_member = f"vimeo_test_clean/sequences/{clip}/{name}"
            if png:
                value = (frame_number * 23) % 256
                input_payload = solid_png(value, value // 2, (value * 3) % 256)
                target_payload = solid_png(
                    min(255, value + 17),
                    min(255, value // 2 + 11),
                    min(255, (value * 3) % 256 + 7),
                )
            else:
                input_payload = b"input-placeholder"
                target_payload = b"target-placeholder"
            input_archive.writestr(input_member, input_payload)
            if target_member != omit_target:
                target_archive.writestr(target_member, target_payload)


class TaskPipelineOrderingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="task9-v5-test-")
        self.raw_root = Path(self.temporary.name)
        write_archive(
            self.raw_root / "REDS/val_blur.zip",
            "val/val_blur",
            ("000",),
        )
        write_archive(
            self.raw_root / "REDS/val_sharp.zip",
            "val/val_sharp",
            ("000",),
        )
        write_archive(
            self.raw_root / "REDS/train_blur.zip",
            "train/train_blur",
            ("000",),
        )
        write_archive(
            self.raw_root / "REDS/train_sharp.zip",
            "train/train_sharp",
            ("000",),
        )

    def tearDown(self):
        self.temporary.cleanup()

    def pipeline(self, **values) -> TaskPipeline:
        return TaskPipeline(
            {
                "raw_root": self.raw_root,
                "strict_inventory": False,
                **values,
            }
        )

    def test_exact_indices_map_to_split_sequence_and_window(self):
        candidates = self.pipeline(sample_indices=(0, 4, 150, 154)).candidates()
        self.assertEqual([item.index for item in candidates], [0, 4, 150, 154])
        self.assertEqual(
            [
                (item.split, item.source_sequence, item.window_start, item.window_end)
                for item in candidates
            ],
            [
                ("validation", "val/000", 0, 20),
                ("validation", "val/000", 80, 100),
                ("train", "train/000", 0, 20),
                ("train", "train/000", 80, 100),
            ],
        )

    def test_first_n_is_deterministic_and_continuous(self):
        candidates = self.pipeline(num_samples=5).candidates()
        self.assertEqual([item.index for item in candidates], list(range(5)))
        self.assertEqual([item.window_start for item in candidates], [0, 20, 40, 60, 80])

    def test_first_vimeo_index_is_native_seven_frame_denoising(self):
        write_vimeo_archives(
            self.raw_root / "vimeo90k/vimeo_denoising_test.zip",
            self.raw_root / "vimeo90k/vimeo_test_clean.zip",
        )
        candidate = self.pipeline(
            sample_indices=(defaults.EXPECTED_REDS_TOTAL,)
        ).candidates()[0]
        self.assertEqual(candidate.index, 1350)
        self.assertEqual(candidate.dataset, defaults.VIMEO_DATASET)
        self.assertEqual(candidate.source_sequence, "test/00001/0266")
        self.assertEqual(candidate.frame_names, tuple(f"im{i}.png" for i in range(1, 8)))
        self.assertEqual(candidate.window_start, 0)
        self.assertEqual(candidate.window_end, 7)
        self.assertEqual(candidate.degradation, "additive_noise")
        self.assertEqual(candidate.prompt, defaults.PROMPT_VIMEO)

    def test_vimeo_missing_paired_frame_fails_closed(self):
        missing = "vimeo_test_clean/sequences/00001/0266/im7.png"
        write_vimeo_archives(
            self.raw_root / "vimeo90k/vimeo_denoising_test.zip",
            self.raw_root / "vimeo90k/vimeo_test_clean.zip",
            omit_target=missing,
        )
        with self.assertRaisesRegex(ValueError, "frame-name mismatch"):
            self.pipeline(
                sample_indices=(defaults.EXPECTED_REDS_TOTAL,)
            ).candidates()

    def test_missing_paired_frame_fails_closed(self):
        write_archive(
            self.raw_root / "REDS/val_sharp.zip",
            "val/val_sharp",
            ("000",),
            omit="val/val_sharp/000/00000099.png",
        )
        with self.assertRaisesRegex(ValueError, "frame-name mismatch"):
            self.pipeline(sample_indices=(0,)).candidates()

    def test_fingerprint_does_not_change_with_pipeline_commit(self):
        candidate = self.pipeline(sample_indices=(0,)).candidates()[0]
        media = {"width": 640, "height": 360, "fps": 10.0, "num_frames": 20}
        metadata = self.pipeline()._metadata(candidate, media, media)
        changed = copy.deepcopy(metadata)
        changed["pipeline"]["commit"] = "f" * 40
        self.assertEqual(
            compute_sample_fingerprint(metadata),
            compute_sample_fingerprint(changed),
        )

    def test_local_render_emits_valid_metadata_1_2_and_run_report(self):
        write_png_archive(
            self.raw_root / "REDS/val_blur.zip",
            "val/val_blur",
            target=False,
        )
        write_png_archive(
            self.raw_root / "REDS/val_sharp.zip",
            "val/val_sharp",
            target=True,
        )
        output_root = self.raw_root / "output"
        pipeline = self.pipeline(sample_indices=(0,), output_root=output_root)
        outputs = pipeline.run()
        self.assertEqual(outputs, [output_root / "Task_9_old_film_restoration_000000000"])
        self.assertEqual(
            pipeline.last_run_report,
            {
                "schema_version": "task9-v5-generation-run-report/1",
                "stage": "local",
                "pipeline_commit": pipeline.pipeline_commit,
                "generation_run_id": None,
                "publication_uri": None,
                "candidate_count": 1,
                "remote_skipped": 0,
                "local_reused": 0,
                "rendered": 1,
                "published": 0,
                "retained_outputs": 1,
            },
        )

    def test_local_vimeo_render_emits_native_seven_frame_sample(self):
        write_vimeo_archives(
            self.raw_root / "vimeo90k/vimeo_denoising_test.zip",
            self.raw_root / "vimeo90k/vimeo_test_clean.zip",
            png=True,
        )
        output_root = self.raw_root / "vimeo-output"
        pipeline = self.pipeline(
            sample_indices=(defaults.EXPECTED_REDS_TOTAL,),
            output_root=output_root,
        )
        outputs = pipeline.run()
        self.assertEqual(
            outputs,
            [output_root / "Task_9_old_film_restoration_000001350"],
        )
        output = outputs[0]
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["media"]["input"]["num_frames"], 7)
        self.assertEqual(metadata["media"]["target"]["num_frames"], 7)
        self.assertEqual(metadata["optional"]["degradation"], "additive_noise")
        self.assertEqual(
            (output / "prompt.txt").read_text(encoding="utf-8").strip(),
            defaults.PROMPT_VIMEO,
        )

    def test_formal_source_inventory_binds_all_six_versions(self):
        objects = []
        for relative in (
            "REDS/val_blur.zip",
            "REDS/val_sharp.zip",
            "REDS/train_blur.zip",
            "REDS/train_sharp.zip",
            "vimeo90k/vimeo_denoising_test.zip",
            "vimeo90k/vimeo_test_clean.zip",
        ):
            objects.append(
                {
                    "uri": f"s3://bucket/raw/{relative}",
                    "version_id": f"version-{relative}",
                    "bytes": 10,
                    "etag": f"etag-{relative}",
                    "checksums": {"ChecksumCRC64NVME": "value"},
                    "last_modified_utc": "2026-07-30T00:00:00+00:00",
                }
            )
        inventory = {
            "schema_version": "task9-v5-source-inventory/1",
            "created_at_utc": "2026-07-30T00:00:00+00:00",
            "task": "Task_9_old_film_restoration",
            "raw_prefix": "s3://bucket/raw/",
            "bucket_versioning": "Enabled",
            "source_order": ["REDS validation", "REDS train", "Vimeo-90K test"],
            "object_count": 6,
            "total_bytes": 60,
            "objects": objects,
        }
        path = self.raw_root / "source-inventory.json"
        path.write_text(json.dumps(inventory), encoding="utf-8")
        pipeline = TaskPipeline.__new__(TaskPipeline)
        pipeline.stage = "validation"
        pipeline.raw_s3_uri = "s3://bucket/raw"
        pipeline.source_inventory_path = path
        pipeline.source_inventory_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded = pipeline._load_source_inventory()
        self.assertEqual(set(loaded), {item["uri"].split("/raw/", 1)[1] for item in objects})
        self.assertEqual(loaded["REDS/val_blur.zip"]["version_id"], "version-REDS/val_blur.zip")
        pipeline.source_inventory_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pipeline._load_source_inventory()

    def test_final_publication_uses_exact_canonical_task_prefix(self):
        pipeline = TaskPipeline.__new__(TaskPipeline)
        pipeline.stage = "final"
        pipeline.pr_number = None
        pipeline.head_sha = None
        pipeline.approved_merge_commit = "a" * 40
        pipeline.generation_run_id = "b" * 64
        self.assertEqual(
            pipeline._publication_uri(),
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_9_old_film_restoration",
        )
        self.assertEqual(
            defaults.FINAL_S3_URI,
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_9_old_film_restoration",
        )

    def test_range_reader_sends_version_id_and_separates_cache(self):
        class Client:
            def __init__(self):
                self.calls = []

            def head_object(self, **kwargs):
                self.calls.append(("head", kwargs))
                return {"ContentLength": 6}

            def get_object(self, **kwargs):
                self.calls.append(("get", kwargs))
                return {"Body": io.BytesIO(b"abcdef")}

        client = Client()
        reader = S3RangeFile(
            client,
            "bucket",
            "raw/archive.zip",
            "version-1",
            self.raw_root / "range-cache",
        )
        self.assertEqual(reader.read(), b"abcdef")
        self.assertEqual(client.calls[0][1]["VersionId"], "version-1")
        self.assertEqual(client.calls[1][1]["VersionId"], "version-1")
        self.assertIn("bytes=0-5", client.calls[1][1]["Range"])


if __name__ == "__main__":
    unittest.main()
