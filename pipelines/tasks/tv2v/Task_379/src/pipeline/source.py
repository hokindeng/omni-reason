"""Strict SEN12MS-CR-TS test inventory, pairing, and low-cloud selection."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import (
    EXPECTED_PATCHES,
    EXPECTED_ROI_PATCHES,
    EXPECTED_REGION_PATCHES,
    EXPECTED_S1_FILES,
    EXPECTED_S2_FILES,
    FRAME_COUNT,
    MAX_NATIVE_CLOUD_FRACTION,
    NATIVE_CLOUD_THRESHOLD,
    PATCH_SIZE,
    RAW_MANIFEST_SHA256,
    REGION_ORDER,
    ROI_TO_REGION,
    TASK_ID,
    TASK_NAME,
    TIMEPOINTS,
)

NAME = re.compile(
    r"^s(?P<sensor>[12])_(?P<family>ROIs\d+)_(?P<roi>\d+)_ImgNo_"
    r"(?P<time>\d+)_(?P<date>\d{4}-\d{2}-\d{2})_patch_(?P<patch>\d+)\.tif$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Observation:
    sensor: str
    time_index: int
    patch_id: int
    acquisition_date: str
    path: Path
    relative_path: str


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    region: str
    roi_family: str
    roi: str
    patch_id: int
    s1: tuple[Observation, ...]
    s2: tuple[Observation, ...]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    @property
    def source_id(self) -> str:
        return f"{self.region}/{self.roi_family}/{self.roi}/patch-{self.patch_id}"


@dataclass(frozen=True)
class SelectedObservation:
    time_index: int
    s1: Observation
    s2: Observation
    native_cloud_fraction: float
    acquisition_day_offset: int


@dataclass(frozen=True)
class Selection:
    candidate: Candidate
    observations: tuple[SelectedObservation, ...]
    all_native_cloud_fractions: tuple[float, ...]


def _rescale(value: np.ndarray, low: float, high: float) -> np.ndarray:
    return (value - low) / (high - low)


def _normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denominator = a + b
    denominator = np.where(denominator == 0, 0.001, denominator)
    return (a - b) / denominator


def native_cloud_score(s2: np.ndarray) -> np.ndarray:
    """Deterministic adaptation of the official toolbox spectral cloud score."""
    value = np.asarray(s2, dtype=np.float32)
    if value.shape != (13, PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"unexpected Sentinel-2 tensor: {value.shape}")
    value = value / 10000.0
    score = np.ones((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    score = np.minimum(score, _rescale(value[1], 0.1, 0.5))
    score = np.minimum(score, _rescale(value[0], 0.1, 0.3))
    score = np.minimum(score, _rescale(value[0] + value[10], 0.4, 0.9))
    score = np.minimum(score, _rescale(value[3] + value[2] + value[1], 0.2, 0.8))
    ndsi = _normalized_difference(value[2], value[11])
    score = np.minimum(score, _rescale(ndsi, 0.8, 0.6))
    score = cv2.morphologyEx(score, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    score = cv2.blur(score, (7, 7), borderType=cv2.BORDER_REFLECT)
    return np.clip(score, 0.00001, 1.0)


def native_cloud_fraction(s2: np.ndarray) -> float:
    return float(np.mean(native_cloud_score(s2) >= NATIVE_CLOUD_THRESHOLD))


def _read_tiff(path: Path, expected_bands: int) -> tuple[np.ndarray, dict[str, Any]]:
    import rasterio

    with rasterio.open(path) as dataset:
        if (
            dataset.count != expected_bands
            or dataset.width != PATCH_SIZE
            or dataset.height != PATCH_SIZE
        ):
            raise ValueError(
                f"unexpected raster geometry/bands: {path}: "
                f"{dataset.count}x{dataset.width}x{dataset.height}"
            )
        array = dataset.read()
        profile = {
            "crs": dataset.crs.to_string() if dataset.crs else None,
            "transform": [float(item) for item in dataset.transform],
            "bounds": [float(item) for item in dataset.bounds],
        }
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite raster pixels: {path}")
    return array, profile


class SEN12MSTestSource:
    def __init__(self, root: Path, *, allow_partial: bool = False):
        self.root = root.resolve()
        self.allow_partial = allow_partial
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        self._selection_cache: dict[str, Selection | None] = {}

    def read_s1(self, observation: Observation) -> tuple[np.ndarray, dict[str, Any]]:
        return _read_tiff(observation.path, 2)

    def read_s2(self, observation: Observation) -> tuple[np.ndarray, dict[str, Any]]:
        return _read_tiff(observation.path, 13)

    def inventory(self) -> tuple[tuple[Candidate, ...], dict[str, Any]]:
        records: dict[tuple[str, str, int], dict[str, dict[int, Observation]]] = {}
        sensor_counts = {"S1": 0, "S2": 0}
        inventory_rows: list[tuple[str, int]] = []
        for path in sorted(self.root.rglob("*.tif")):
            match = NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"unrecognized SEN12MS-CR-TS TIFF name: {path}")
            family = match.group("family")
            roi = match.group("roi")
            sensor = f"S{match.group('sensor')}"
            time_index = int(match.group("time"))
            patch_id = int(match.group("patch"))
            acquisition_date = match.group("date")
            roi_key = (family, roi)
            if roi_key not in ROI_TO_REGION:
                raise ValueError(f"unexpected official-test ROI: {roi_key}")
            if time_index not in TIMEPOINTS:
                raise ValueError(f"unexpected time index: {path}")
            relative = path.relative_to(self.root).as_posix()
            observation = Observation(
                sensor=sensor,
                time_index=time_index,
                patch_id=patch_id,
                acquisition_date=acquisition_date,
                path=path,
                relative_path=relative,
            )
            key = (family, roi, patch_id)
            bucket = records.setdefault(key, {"S1": {}, "S2": {}})[sensor]
            if time_index in bucket:
                raise ValueError(f"duplicate sensor/time observation: {path}")
            bucket[time_index] = observation
            sensor_counts[sensor] += 1
            inventory_rows.append((relative, path.stat().st_size))

        candidates: list[Candidate] = []
        region_rank = {region: index for index, region in enumerate(REGION_ORDER)}
        keys = sorted(
            records,
            key=lambda item: (
                region_rank[ROI_TO_REGION[(item[0], item[1])]],
                int(re.search(r"\d+", item[0]).group()),
                int(item[1]),
                item[2],
            ),
        )
        for key in keys:
            family, roi, patch_id = key
            modalities = records[key]
            for sensor in ("S1", "S2"):
                observed = set(modalities[sensor])
                if observed != set(TIMEPOINTS):
                    missing = sorted(set(TIMEPOINTS) - observed)
                    raise ValueError(
                        f"incomplete {sensor} sequence for {key}: missing={missing}"
                    )
            candidates.append(
                Candidate(
                    ordinal=len(candidates),
                    region=ROI_TO_REGION[(family, roi)],
                    roi_family=family,
                    roi=roi,
                    patch_id=patch_id,
                    s1=tuple(modalities["S1"][index] for index in TIMEPOINTS),
                    s2=tuple(modalities["S2"][index] for index in TIMEPOINTS),
                )
            )

        region_counts = {
            region: sum(item.region == region for item in candidates)
            for region in REGION_ORDER
        }
        roi_counts = {
            f"{family}/{roi}": sum(
                item.roi_family == family and item.roi == roi for item in candidates
            )
            for family, roi in ROI_TO_REGION
        }
        expected_roi_counts = {
            f"{family}/{roi}": count
            for (family, roi), count in EXPECTED_ROI_PATCHES.items()
        }
        if not self.allow_partial:
            if sensor_counts != {
                "S1": EXPECTED_S1_FILES,
                "S2": EXPECTED_S2_FILES,
            }:
                raise ValueError(f"official test sensor census drift: {sensor_counts}")
            if len(candidates) != EXPECTED_PATCHES:
                raise ValueError(f"official test patch census drift: {len(candidates)}")
            if region_counts != EXPECTED_REGION_PATCHES:
                raise ValueError(
                    f"official regional patch census drift: {region_counts}"
                )
            if roi_counts != expected_roi_counts:
                raise ValueError(f"official ROI patch census drift: {roi_counts}")

        digest_payload = {
            "raw_manifest_sha256": RAW_MANIFEST_SHA256,
            "files": inventory_rows,
        }
        inventory_sha256 = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        return tuple(candidates), {
            "schema": "task379-source-inventory/1",
            "raw_root_file_count": sum(sensor_counts.values()),
            "raw_root_total_bytes": sum(size for _, size in inventory_rows),
            "s1_file_count": sensor_counts["S1"],
            "s2_file_count": sensor_counts["S2"],
            "candidate_patch_count": len(candidates),
            "region_patch_counts": region_counts,
            "roi_patch_counts": roi_counts,
            "timepoints_per_sensor_patch": len(TIMEPOINTS),
            "inventory_sha256": inventory_sha256,
            "raw_manifest_sha256": RAW_MANIFEST_SHA256,
            "allow_partial": self.allow_partial,
        }

    def selection(self, candidate: Candidate) -> Selection | None:
        if candidate.source_id in self._selection_cache:
            return self._selection_cache[candidate.source_id]
        fractions: list[float] = []
        for observation in candidate.s2:
            array, _ = self.read_s2(observation)
            fractions.append(native_cloud_fraction(array))
        qualifying = [
            index
            for index in sorted(range(len(fractions)), key=lambda x: (fractions[x], x))
            if fractions[index] <= MAX_NATIVE_CLOUD_FRACTION
        ]
        if len(qualifying) < FRAME_COUNT:
            self._selection_cache[candidate.source_id] = None
            return None
        selected_indices = sorted(qualifying[:FRAME_COUNT])
        observations = []
        for index in selected_indices:
            s1 = candidate.s1[index]
            s2 = candidate.s2[index]
            offset = abs(
                (
                    date.fromisoformat(s1.acquisition_date)
                    - date.fromisoformat(s2.acquisition_date)
                ).days
            )
            observations.append(
                SelectedObservation(
                    time_index=index,
                    s1=s1,
                    s2=s2,
                    native_cloud_fraction=fractions[index],
                    acquisition_day_offset=offset,
                )
            )
        result = Selection(
            candidate=candidate,
            observations=tuple(observations),
            all_native_cloud_fractions=tuple(fractions),
        )
        self._selection_cache[candidate.source_id] = result
        return result
