from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from core import validate_metadata
from src.pipeline.config import OUTLINE_WIDTH, PROMPT, VIDEO_CRF
from src.pipeline.pipeline import Task360Pipeline, validate_sample
from src.pipeline.render import (
    load_frame,
    load_geometry_sequence,
    load_udm_sequence,
    render_target,
)
from src.pipeline.source import SpaceNet7Source


def polygon(x: int, y: int, size: int = 12) -> dict:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [x, y],
                [x + size, y],
                [x + size, y + size],
                [x, y + size],
                [x, y],
            ]
        ],
    }


def write_fixture(root: Path, *, obscure_prechange: bool = False) -> Path:
    aoi = root / "L15-FIXTURE"
    for name in ("images", "labels_match_pix", "UDM_masks"):
        (aoi / name).mkdir(parents=True)
    for index in range(8):
        month = f"2018_{index + 1:02d}"
        stem = f"global_monthly_{month}_mosaic_L15-FIXTURE"
        image = np.zeros((3, 256, 256), dtype=np.uint8)
        image[0] = 30 + index
        image[1] = 65
        image[2] = 100
        with rasterio.open(
            aoi / "images" / f"{stem}.tif",
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            transform=Affine.translation(0, 256) * Affine.scale(1, -1),
        ) as dataset:
            dataset.write(image)
        features = []
        if index >= 3:
            features.append(
                {
                    "type": "Feature",
                    "properties": {"Id": 1.0},
                    "geometry": polygon(45, 45),
                }
            )
        if index <= 3:
            features.append(
                {
                    "type": "Feature",
                    "properties": {"Id": 2},
                    "geometry": polygon(10, 10),
                }
            )
        features.append(
            {
                "type": "Feature",
                "properties": {"Id": 3},
                "geometry": polygon(150, 150),
            }
        )
        (aoi / "labels_match_pix" / f"{stem}_Buildings.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features})
        )
        if obscure_prechange and index in (0, 1):
            mask = np.zeros((256, 256), dtype=np.uint8)
            mask[40:65, 40:65] = 255
            with rasterio.open(
                aoi / "UDM_masks" / f"{stem}_UDM.tif",
                "w",
                driver="GTiff",
                width=256,
                height=256,
                count=1,
                dtype="uint8",
                transform=Affine.translation(0, 256) * Affine.scale(1, -1),
            ) as dataset:
                dataset.write(mask, 1)
    return root


def test_candidate_contract_and_integral_float_id(tmp_path: Path) -> None:
    source = SpaceNet7Source(write_fixture(tmp_path / "dataset"))
    candidates = source.candidates()
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.construction_count == 1
    assert candidate.demolition_count == 1
    assert [event.building_id for event in candidate.events] == [1, 2]
    assert source.audit()["all_aoi_have_candidate"] is True


def test_udm_unknown_is_not_negative_evidence(tmp_path: Path) -> None:
    source = SpaceNet7Source(
        write_fixture(tmp_path / "dataset", obscure_prechange=True)
    )
    candidates = source.candidates()
    assert all(candidate.construction_count == 0 for candidate in candidates)
    assert sum(candidate.demolition_count for candidate in candidates) == 1


def test_visual_delivery_profile_is_frozen() -> None:
    assert OUTLINE_WIDTH == 5
    assert VIDEO_CRF == 10


def test_render_marks_changes_but_not_unchanged(tmp_path: Path) -> None:
    candidate = SpaceNet7Source(write_fixture(tmp_path / "dataset")).candidates()[0]
    geometries = load_geometry_sequence(candidate)
    udms = load_udm_sequence(candidate)
    original = load_frame(candidate, 5)
    target = render_target(candidate, 5, original, geometries, udms)
    assert target.getpixel((90, 90)) == (0, 255, 80)
    assert target.getpixel((20, 20)) == (255, 45, 45)
    assert target.getpixel((300, 300)) == original.getpixel((300, 300))


def test_render_projects_zero_z_source_coordinates(tmp_path: Path) -> None:
    candidate = SpaceNet7Source(write_fixture(tmp_path / "dataset")).candidates()[0]
    geometries = load_geometry_sequence(candidate)
    construction = geometries[5][1]
    construction["coordinates"] = [
        [[point[0], point[1], 0.0] for point in ring]
        for ring in construction["coordinates"]
    ]
    udms = load_udm_sequence(candidate)
    original = load_frame(candidate, 5)
    target = render_target(candidate, 5, original, geometries, udms)
    assert target.getpixel((90, 90)) == (0, 255, 80)
    assert target.getpixel((300, 300)) == original.getpixel((300, 300))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_four_file_generation_resume_and_fail_closed(tmp_path: Path) -> None:
    candidate = SpaceNet7Source(write_fixture(tmp_path / "dataset")).candidates()[0]
    output = tmp_path / "output"
    pipeline = Task360Pipeline(
        output,
        commit="1" * 40,
        raw_inventory_sha256="2" * 64,
        raw_inventory_version_id="fixture-version",
    )
    first = pipeline.generate_one(candidate)
    assert first["status"] == "generated"
    sample = output / candidate.sample_id
    assert {p.name for p in sample.iterdir()} == {
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
    }
    assert (sample / "prompt.txt").read_bytes() == PROMPT.encode()
    assert "footprint is obscured or invalid" in PROMPT
    assert "unknown rather than evidence of absence" in PROMPT
    metadata = json.loads((sample / "metadata.json").read_text())
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit="1" * 40)
    second = pipeline.generate_one(candidate)
    assert second["status"] == "skipped-valid-existing"
    (sample / "prompt.txt").write_text("corrupt")
    with pytest.raises(ValueError):
        validate_sample(
            sample,
            candidate,
            expected_commit="1" * 40,
            raw_inventory_sha256="2" * 64,
            raw_inventory_version_id="fixture-version",
        )
