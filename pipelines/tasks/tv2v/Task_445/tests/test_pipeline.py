from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_ELIGIBLE_SAMPLES,
    INVENTORY_RELATIVE_PATH,
    canonical_sample_id,
)
from src.pipeline.inventory import Candidate, Member, load_inventory, select_candidates  # noqa: E402
from src.pipeline.pipeline import WeatherEditingPipeline  # noqa: E402
from src.pipeline.semantics import classify_instruction  # noqa: E402


COMMIT = "1" * 40


def make_video(path: Path, color: str) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=32x24:r=10:d=0.5",
            "-frames:v", "5", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "5",
            "-sc_threshold", "0", "-movflags", "+faststart", "-y", str(path),
        ],
        check=True,
    )


class LocalArchivePipeline(WeatherEditingPipeline):
    def __init__(self, *, archive_path: Path, output_root: Path) -> None:
        super().__init__(output_root=output_root, commit=COMMIT, s3_client=object())
        self.archive_path = archive_path

    def _open_archive(self, stack, candidate):
        return stack.enter_context(zipfile.ZipFile(self.archive_path))


class PipelineTests(unittest.TestCase):
    def test_semantic_boundary(self) -> None:
        self.assertFalse(classify_instruction("Change the weather into: Winter white tone – icy palette")[0])
        self.assertTrue(classify_instruction("Change the weather to soft snowfall under winter sky.")[0])
        self.assertTrue(classify_instruction("Change the weather into: Quiet breeze carrying autumn chill.")[0])
        self.assertTrue(classify_instruction("Make it nighttime with low ambient light.")[0])
        self.assertFalse(classify_instruction("Change the weather into crisp air with drifting leaves.")[0])
        self.assertFalse(classify_instruction("VFX Editing: Add freezing effects.")[0])

    def test_frozen_inventory_and_selection(self) -> None:
        manifest, candidates = load_inventory(TASK_ROOT / INVENTORY_RELATIVE_PATH)
        self.assertEqual(len(candidates), EXPECTED_ELIGIBLE_SAMPLES)
        self.assertEqual(candidates[0].sample_id, canonical_sample_id(0))
        self.assertEqual(select_candidates(candidates, num_samples=2, sample_indices=None), candidates[:2])
        self.assertEqual(
            [row.ordinal for row in select_candidates(candidates, num_samples=None, sample_indices=(9, 3))],
            [3, 9],
        )
        self.assertEqual(manifest["weather_family_count"], 59_216)

    def test_exact_pair_generation_resume_and_reproduction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path, target_path = root / "input.mp4", root / "target.mp4"
            make_video(input_path, "red")
            make_video(target_path, "blue")
            source_id = "0123456789abcdef0123456789abcdef"
            stem = f"01/23/45/{source_id}"
            archive_path = root / "source.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as handle:
                handle.writestr(f"{stem}_prompt.txt", b"{}")
                handle.write(input_path, f"{stem}_src_video.mp4")
                handle.write(target_path, f"{stem}_tgt_video.mp4")
            with zipfile.ZipFile(archive_path) as handle:
                def member(name: str) -> Member:
                    info = handle.getinfo(name)
                    return Member(name, info.file_size, f"{info.CRC:08x}", info.compress_type, info.header_offset)
                candidate = Candidate(
                    ordinal=0,
                    source_sample_id=source_id,
                    shard=501,
                    archive_key="raw/source.zip",
                    archive_version_id="version-1",
                    archive_etag="etag",
                    archive_size=archive_path.stat().st_size,
                    archive_sha256="a" * 64,
                    prompt_member=member(f"{stem}_prompt.txt"),
                    input_member=member(f"{stem}_src_video.mp4"),
                    target_member=member(f"{stem}_tgt_video.mp4"),
                    instructions=("Change the weather to steady rain.",),
                    selected_instruction="Change the weather to steady rain.",
                    semantic_tags=("rain",),
                )
            output = root / "output"
            pipeline = LocalArchivePipeline(archive_path=archive_path, output_root=output)
            first = pipeline.generate([candidate])
            self.assertEqual(first["samples"][0]["status"], "generated")
            second = pipeline.generate([candidate])
            self.assertEqual(second["samples"][0]["status"], "skipped-valid")
            reproduction = root / "reproduction"
            LocalArchivePipeline(archive_path=archive_path, output_root=reproduction).generate([candidate])
            for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
                self.assertEqual(
                    (output / candidate.sample_id / name).read_bytes(),
                    (reproduction / candidate.sample_id / name).read_bytes(),
                )
            metadata = json.loads((output / candidate.sample_id / "metadata.json").read_text())
            self.assertEqual(metadata["pipeline"]["commit"], COMMIT)
            with self.assertRaises((FileExistsError, ValueError)):
                pipeline.generate([replace(candidate, selected_instruction="Change the weather to snow.")])


if __name__ == "__main__":
    unittest.main()
