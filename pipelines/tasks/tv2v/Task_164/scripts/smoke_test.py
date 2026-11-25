#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import compute_sample_fingerprint, validate_metadata
from src.pipeline import PipelineConfig, TaskPipeline

COMMIT = "1" * 40


def make_fixture(root: Path) -> None:
    for device_index, device in enumerate(("iphone", "tcl")):
        for split_index, split in enumerate(("train", "test")):
            for role in ("source", "target"):
                folder = root / device / split / role
                folder.mkdir(parents=True)
                for frame in range(60):
                    y, x = np.mgrid[:48, :64]
                    clean = np.stack(
                        ((x * 3 + frame) % 255, (y * 5) % 255, ((x + y) * 2) % 255),
                        axis=2,
                    ).astype(np.uint8)
                    pattern = np.repeat(
                        (18 + 7 * ((x + frame) % 3))[:, :, None], 3, axis=2
                    )
                    image = (
                        clean
                        if role == "target"
                        else np.clip(clean.astype(np.int16) + pattern, 0, 255).astype(
                            np.uint8
                        )
                    )
                    cv2.imwrite(
                        str(
                            folder / f"v{device_index}{split_index:04d}_{frame:05d}.jpg"
                        ),
                        image,
                    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="task164-smoke-") as temp:
        root = Path(temp)
        raw = root / "raw"
        output = root / "output"
        make_fixture(raw)
        config = PipelineConfig(
            ROOT.parents[2], raw, output, COMMIT, num_samples=1, expected_samples=8
        )
        first = TaskPipeline(config).generate()
        second = TaskPipeline(config).generate()
        if first != {
            "selected": 1,
            "generated": 1,
            "skipped": 0,
            "published_objects": 0,
            "published_bytes": 0,
        }:
            raise AssertionError(first)
        if second != {
            "selected": 1,
            "generated": 0,
            "skipped": 1,
            "published_objects": 0,
            "published_bytes": 0,
        }:
            raise AssertionError(second)
        sample = next(output.iterdir())
        if {p.name for p in sample.iterdir()} != {
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        }:
            raise AssertionError("four-file contract failed")
        metadata = json.loads((sample / "metadata.json").read_text())
        validate_metadata(
            metadata, sample_id=sample.name, expected_commit=COMMIT, require_1_2=True
        )
        before = metadata["identity"]["sample_fingerprint"]
        metadata["pipeline"]["version"] = "9.9.9"
        if compute_sample_fingerprint(metadata) != before:
            raise AssertionError("pipeline version changed logical fingerprint")
        metadata["optional"]["window"]["index"] = 9
        if compute_sample_fingerprint(metadata) == before:
            raise AssertionError("stable window change did not change fingerprint")
        print("TASK164_SMOKE_PASS")


if __name__ == "__main__":
    main()
