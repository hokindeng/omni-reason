#!/usr/bin/env python3
"""Run the Task 132 source-to-sample contract without network or S3 access."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import raw_stager, source  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    ALLOWED_BETAS,
    ALLOWED_SOURCES,
    ALLOWED_SPLITS,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_ETAG,
    SOURCE_ARCHIVE_LAST_MODIFIED,
    SOURCE_ARCHIVE_NAME,
    SOURCE_ARCHIVE_URL,
    SOURCE_PACKAGE_PREFIX,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from src.pipeline.pipeline import TaskPipeline  # noqa: E402
from src.pipeline.raw_stager import (  # noqa: E402
    build_lineage_package,
    discover_lineages,
)
from src.pipeline.sample_io import validate_sample, write_sample  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    load_candidate_frames,
    load_source_inventory,
)
from src.pipeline.video import write_and_validate_pair  # noqa: E402


def _jpeg(seed: int, *, haze: bool) -> bytes:
    y, x = np.mgrid[:49, :65]
    frame = np.stack(
        (
            (x * 3 + seed * 11) % 256,
            (y * 5 + seed * 17) % 256,
            ((x + y) * 2 + seed * 23) % 256,
        ),
        axis=2,
    ).astype(np.uint8)
    if haze:
        frame = cv2.addWeighted(
            frame,
            0.72,
            np.full_like(frame, 220),
            0.28,
            0,
        )
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )
    if not ok:
        raise RuntimeError("fixture JPEG encoding failed")
    return encoded.tobytes()


def _write_fixture_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for source_name in ALLOWED_SOURCES:
            for split in ALLOWED_SPLITS:
                lineage_id = f"{source_name.lower()}-{split}"
                archive.writestr(
                    (
                        f"HazeWorld/gt/{source_name}/"
                        f"mapping_info_GT_{split}.txt"
                    ),
                    f"{split} {split} {lineage_id} 5\n",
                )
                for frame_index in range(5):
                    frame_name = f"{frame_index:06d}.jpg"
                    archive.writestr(
                        (
                            f"HazeWorld/gt/{source_name}/{split}/"
                            f"{lineage_id}/{frame_name}"
                        ),
                        _jpeg(frame_index, haze=False),
                    )
                    for beta in ALLOWED_BETAS:
                        folder = f"{lineage_id}_synthetic_{beta}"
                        archive.writestr(
                            (
                                f"HazeWorld/hazy/{source_name}/{split}/"
                                f"{folder}/{frame_name}"
                            ),
                            _jpeg(
                                frame_index + int(float(beta) * 1000),
                                haze=True,
                            ),
                        )


def _inventory_record(
    lineage_record: dict,
    fixture_candidates: list[dict],
) -> dict:
    return {
        "schema_version": "task132-source-inventory/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source_release": {
            "name": SOURCE_ARCHIVE_NAME,
            "url": SOURCE_ARCHIVE_URL,
            "bytes": SOURCE_ARCHIVE_BYTES,
            "sha256": hashlib.sha256(b"fixture-archive").hexdigest(),
            "last_modified": SOURCE_ARCHIVE_LAST_MODIFIED,
            "etag": SOURCE_ARCHIVE_ETAG,
            "included_sources": list(ALLOWED_SOURCES),
            "cityscapes_included": False,
            "transmission_maps_included": False,
        },
        "candidate_order": (
            "source-order, split train/test, lineage UTF-8 byte order, "
            "beta numeric order"
        ),
        "lineage_count": 1,
        "candidate_count": len(fixture_candidates),
        "total_source_bytes": lineage_record["object"]["bytes"],
        "lineages": [lineage_record],
        "candidates": fixture_candidates,
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="task132-smoke-") as temporary:
        root = Path(temporary)
        fixture_zip = root / "fixture.zip"
        _write_fixture_zip(fixture_zip)

        raw_stager.EXPECTED_LINEAGES = len(ALLOWED_SOURCES) * len(ALLOWED_SPLITS)
        with zipfile.ZipFile(fixture_zip) as archive:
            descriptors = discover_lineages(archive)
            lineage_tar = root / "lineage.tar"
            lineage_record = build_lineage_package(
                archive,
                descriptors[0],
                lineage_tar,
            )

        lineage_record["object"]["uri"] = (
            f"{SOURCE_PACKAGE_PREFIX}lineages/fixture.tar"
        )
        lineage_record["object"]["version_id"] = "fixture-version"
        fixture_candidates = [
            {"index": index, "lineage_index": 0, "beta": beta}
            for index, beta in enumerate(ALLOWED_BETAS)
        ]
        inventory_path = root / "source-inventory.json"
        inventory_path.write_text(
            json.dumps(
                _inventory_record(lineage_record, fixture_candidates),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        source.EXPECTED_LINEAGES = 1
        source.EXPECTED_CANDIDATES = len(fixture_candidates)
        inventory = load_source_inventory(inventory_path)
        candidate = inventory.candidates[0]
        hazy_frames, gt_frames = load_candidate_frames(candidate, lineage_tar)

        first_input = root / "first-input.mp4"
        first_target = root / "first-target.mp4"
        input_facts, target_facts = write_and_validate_pair(
            hazy_frames,
            gt_frames,
            first_input,
            first_target,
        )
        second_input = root / "second-input.mp4"
        second_target = root / "second-target.mp4"
        second_input_facts, second_target_facts = write_and_validate_pair(
            hazy_frames,
            gt_frames,
            second_input,
            second_target,
        )
        if input_facts.sha256 != second_input_facts.sha256:
            raise ValueError("repeated Input encoding is not byte-identical")
        if target_facts.sha256 != second_target_facts.sha256:
            raise ValueError("repeated Target encoding is not byte-identical")

        config = PipelineConfig(
            repository_root=root,
            source_inventory=inventory_path,
            raw_cache_root=root / "cache",
            output_root=root / "output",
            expected_commit="a" * 40,
        )
        pipeline = TaskPipeline.__new__(TaskPipeline)
        pipeline.config = config
        metadata = pipeline._metadata(candidate, input_facts, target_facts)
        destination = config.output_root / metadata["sample_id"]
        write_sample(
            destination=destination,
            hazy_frames=hazy_frames,
            gt_frames=gt_frames,
            input_video=first_input,
            target_video=first_target,
            metadata=metadata,
            expected_commit=config.expected_commit,
        )
        validate_sample(
            destination,
            hazy_frames=hazy_frames,
            gt_frames=gt_frames,
            expected_metadata=metadata,
            expected_commit=config.expected_commit,
        )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "discovered_lineages": len(descriptors),
                    "fixture_candidates": len(inventory.candidates),
                    "frames": input_facts.num_frames,
                    "encoded_geometry": [input_facts.width, input_facts.height],
                    "input_mean_rgb_error": input_facts.mean_source_rgb_error,
                    "target_mean_rgb_error": target_facts.mean_source_rgb_error,
                    "deterministic_input_sha256": input_facts.sha256,
                    "deterministic_target_sha256": target_facts.sha256,
                    "sample_files": sorted(
                        path.name for path in destination.iterdir()
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
