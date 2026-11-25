from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import generate_window  # noqa: E402


def _source_fixture(tmp_path: Path, basin: str = "WP") -> Path:
    source = tmp_path / "source"
    image_dir = source / basin / "image" / "209901"
    metadata_dir = source / basin / "metadata"
    image_dir.mkdir(parents=True)
    metadata_dir.mkdir(parents=True)
    rows = []
    for index, pressure in enumerate((1000, 998, 999)):
        name = f"209901010{index}-209901-TEST-1.h5"
        with h5py.File(image_dir / name, "w") as handle:
            handle.create_dataset("Infrared", data=np.full((512, 512), 240 + index))
        rows.append({"year": "2099", "month": "1", "day": "1", "hour": str(index), "grade": "3", "lat": str(10 + index), "lng": str(140 + index), "pressure": str(pressure), "wind": "40", "file_1": name})
    rows.insert(1, {**rows[0], "hour": "9", "file_1": ""})
    with (metadata_dir / "209901.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return source


def test_generate_window(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    out = tmp_path / "out"
    sample = generate_window(source_root=source, storm_id="209901", start=0, length=3, sample_number=1, output_root=out, source_uri="s3://__OMNI_TV2V_BUCKET__/raw/test/", commit="a" * 40)
    assert sorted(item.name for item in sample.iterdir()) == ["input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4"]
    metadata = json.loads((sample / "metadata.json").read_text())
    assert metadata["media"]["input"]["num_frames"] == 3
    assert metadata["optional"]["storm_id"] == "209901"


def test_generate_au_full_window(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path, basin="AU")
    out = tmp_path / "out"
    sample = generate_window(
        source_root=source,
        basin="AU",
        split="full",
        storm_id="209901",
        start=0,
        length=3,
        sample_number=2,
        output_root=out,
        source_uri="s3://__OMNI_TV2V_BUCKET__/raw/test/AU/",
        commit="b" * 40,
    )
    metadata = json.loads((sample / "metadata.json").read_text())
    assert metadata["source"]["split"] == "full"
    assert metadata["source"]["sample_id"] == "AU-209901-0000-3"
    assert metadata["optional"]["basin"] == "AU"
