from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_sample  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402

COMMIT = "a" * 40


def _write_pair(root: Path, frames: int = 3) -> None:
    for role, offset in (("snow", 0), ("clean", 100)):
        directory = root / "train" / role / "00001"
        directory.mkdir(parents=True)
        for index in range(frames):
            Image.new("RGB", (16, 12), (index + offset, 20, 30)).save(
                directory / f"{index:04d}.jpg"
            )


def test_generation_four_files_metadata_and_resume(tmp_path: Path) -> None:
    subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True)
    source = tmp_path / "source"
    output = tmp_path / "output"
    _write_pair(source)
    first = generate(source, output, COMMIT, "validation", num_samples=1)
    assert first["written"] == 1 and first["skipped"] == 0
    sample = output / "Task_424_dynamic_snow_video_removal_000000001"
    assert {path.name for path in sample.iterdir()} == {
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
    }
    metadata = validate_sample(sample, COMMIT)
    assert metadata["schema_version"] == "1.2"
    assert metadata["identity"]["sample_fingerprint"] == compute_sample_fingerprint(metadata)
    for key in ("width", "height", "fps", "num_frames"):
        assert metadata["media"]["input"][key] == metadata["media"]["target"][key]
    assert metadata["media"]["input"]["fps"] == 30
    assert metadata["optional"]["raw_archive_bytes"] == 6_968_719_898
    assert len(metadata["optional"]["raw_archive_sha256"]) == 64
    assert metadata["optional"]["raw_archive_version_id"]
    assert len(metadata["optional"]["source_inventory_sha256"]) == 64
    second = generate(source, output, COMMIT, "validation", num_samples=1)
    assert second["written"] == 0 and second["skipped"] == 1


def test_fingerprint_ignores_pipeline_commit_but_binds_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    _write_pair(source, frames=2)
    generate(source, output, COMMIT, "validation", num_samples=1)
    metadata_path = (
        output
        / "Task_424_dynamic_snow_video_removal_000000001"
        / "metadata.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    original = compute_sample_fingerprint(metadata)
    metadata["pipeline"]["commit"] = "b" * 40
    assert compute_sample_fingerprint(metadata) == original
    metadata["source"]["sample_id"] = "train/changed"
    assert compute_sample_fingerprint(metadata) != original
