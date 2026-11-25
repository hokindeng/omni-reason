from __future__ import annotations

import hashlib
import io
import math
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .config import (
    CITIES_BYTES,
    CITIES_MEMBER,
    CITIES_MEMBER_BYTES,
    CITIES_MEMBER_CRC32,
    CITIES_SHA256,
    COORDINATE_DECIMALS,
    EQUAL_AREA_LATITUDE_BANDS,
    EXPECTED_CANDIDATES,
    EXPECTED_RAW_ROWS,
    LONGITUDE_BANDS,
    SPATIAL_SPLIT_CELL_DEGREES,
    TASK_ID,
    TASK_NAME,
    TEXTURE_BYTES,
    TEXTURE_HEIGHT,
    TEXTURE_MEMBER,
    TEXTURE_MEMBER_BYTES,
    TEXTURE_SHA256,
    TEXTURE_WIDTH,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"Source size mismatch for {path}: {path.stat().st_size} != {expected_bytes}"
        )
    observed = file_sha256(path)
    if observed != expected_sha256:
        raise ValueError(f"Source SHA-256 mismatch for {path}: {observed}")


@dataclass(frozen=True)
class Candidate:
    index: int
    geoname_id: int
    name: str
    latitude: float
    longitude: float
    feature_code: str
    country_code: str
    population: int
    spatial_cell: str
    split: str
    equal_area_band: int
    longitude_band: int

    @property
    def source_id(self) -> str:
        return str(self.geoname_id)

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def coordinate_text(self) -> str:
        return f"LAT {self.latitude:+010.6f}\N{DEGREE SIGN}   LON {self.longitude:+011.6f}\N{DEGREE SIGN}"

    @property
    def stable_key(self) -> str:
        return f"geoname:{self.geoname_id}"


def _split_for_cell(cell: str) -> str:
    bucket = int(hashlib.sha256(cell.encode("ascii")).hexdigest()[:8], 16) % 10
    if bucket < 8:
        return "train"
    return "validation" if bucket == 8 else "test"


def _strata(
    latitude: float, longitude: float, country_code: str
) -> tuple[int, int, str]:
    equal_area = min(
        EQUAL_AREA_LATITUDE_BANDS - 1,
        int(
            ((math.sin(math.radians(latitude)) + 1.0) / 2.0) * EQUAL_AREA_LATITUDE_BANDS
        ),
    )
    longitude_band = min(
        LONGITUDE_BANDS - 1,
        int(((longitude + 180.0) / 360.0) * LONGITUDE_BANDS),
    )
    return equal_area, longitude_band, country_code


def _spatial_cell(latitude: float, longitude: float) -> str:
    lat_cell = math.floor((latitude + 90.0) / SPATIAL_SPLIT_CELL_DEGREES)
    lon_cell = math.floor((longitude + 180.0) / SPATIAL_SPLIT_CELL_DEGREES)
    return f"{lat_cell:02d}:{lon_cell:02d}"


class GeoNamesSource:
    def __init__(self, archive: Path, *, verify_source: bool):
        self.archive = archive
        if verify_source:
            verify_file(archive, CITIES_BYTES, CITIES_SHA256)

    def inventory(self) -> tuple[Candidate, ...]:
        with zipfile.ZipFile(self.archive) as source_zip:
            bad = source_zip.testzip()
            if bad is not None:
                raise ValueError(f"GeoNames ZIP CRC failure: {bad}")
            members = [info for info in source_zip.infolist() if not info.is_dir()]
            if [item.filename for item in members] != [CITIES_MEMBER]:
                raise ValueError("GeoNames ZIP must contain only cities15000.txt")
            member = members[0]
            if (
                member.file_size != CITIES_MEMBER_BYTES
                or f"{member.CRC:08x}" != CITIES_MEMBER_CRC32
            ):
                raise ValueError("GeoNames member size or CRC32 mismatch")
            lines = source_zip.read(CITIES_MEMBER).decode("utf-8").splitlines()

        rows: list[tuple[int, str, float, float, str, str, int]] = []
        for line_number, line in enumerate(lines, start=1):
            columns = line.split("\t")
            if len(columns) != 19:
                raise ValueError(
                    f"GeoNames row {line_number} has {len(columns)} columns"
                )
            try:
                geoname_id = int(columns[0])
                latitude = float(columns[4])
                longitude = float(columns[5])
                population = int(columns[14])
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric field in GeoNames row {line_number}"
                ) from error
            if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
                raise ValueError(
                    f"Invalid WGS84 coordinate in GeoNames row {line_number}"
                )
            rows.append(
                (
                    geoname_id,
                    columns[1],
                    round(latitude, COORDINATE_DECIMALS),
                    round(longitude, COORDINATE_DECIMALS),
                    columns[7],
                    columns[8],
                    population,
                )
            )

        if len(rows) != EXPECTED_RAW_ROWS:
            raise ValueError(
                f"Expected {EXPECTED_RAW_ROWS} GeoNames rows, got {len(rows)}"
            )
        if len({row[0] for row in rows}) != len(rows):
            raise ValueError("GeoNames IDs are not unique")

        deduplicated: list[tuple[int, str, float, float, str, str, int]] = []
        seen_coordinates: set[tuple[float, float]] = set()
        for row in sorted(rows, key=lambda value: value[0]):
            coordinate = (row[2], row[3])
            if coordinate in seen_coordinates:
                continue
            seen_coordinates.add(coordinate)
            deduplicated.append(row)
        if len(deduplicated) != EXPECTED_CANDIDATES:
            raise ValueError(
                f"Expected {EXPECTED_CANDIDATES} unique coordinates, got {len(deduplicated)}"
            )

        buckets: dict[
            tuple[int, int, str],
            list[tuple[int, str, float, float, str, str, int]],
        ] = defaultdict(list)
        for row in deduplicated:
            buckets[_strata(row[2], row[3], row[5])].append(row)
        for bucket in buckets.values():
            bucket.sort(key=lambda value: value[0])

        balanced: list[tuple[int, str, float, float, str, str, int]] = []
        keys = sorted(buckets)
        depth = 0
        while len(balanced) < len(deduplicated):
            for key in keys:
                bucket = buckets[key]
                if depth < len(bucket):
                    balanced.append(bucket[depth])
            depth += 1

        candidates: list[Candidate] = []
        for index, row in enumerate(balanced):
            geoname_id, name, latitude, longitude, feature_code, country, population = (
                row
            )
            cell = _spatial_cell(latitude, longitude)
            equal_area, longitude_band, _ = _strata(latitude, longitude, country)
            candidates.append(
                Candidate(
                    index=index,
                    geoname_id=geoname_id,
                    name=name,
                    latitude=latitude,
                    longitude=longitude,
                    feature_code=feature_code,
                    country_code=country,
                    population=population,
                    spatial_cell=cell,
                    split=_split_for_cell(cell),
                    equal_area_band=equal_area,
                    longitude_band=longitude_band,
                )
            )
        return tuple(candidates)


class NaturalEarthTexture:
    def __init__(self, archive: Path, *, verify_source: bool):
        self.archive = archive
        if verify_source:
            verify_file(archive, TEXTURE_BYTES, TEXTURE_SHA256)

    def load(self) -> Image.Image:
        with zipfile.ZipFile(self.archive) as source_zip:
            bad = source_zip.testzip()
            if bad is not None:
                raise ValueError(f"Natural Earth ZIP CRC failure: {bad}")
            info = source_zip.getinfo(TEXTURE_MEMBER)
            if info.file_size != TEXTURE_MEMBER_BYTES:
                raise ValueError("Natural Earth TIFF byte size mismatch")
            payload = source_zip.read(TEXTURE_MEMBER)
        image = Image.open(io.BytesIO(payload)).convert("RGB")
        if image.size != (TEXTURE_WIDTH, TEXTURE_HEIGHT):
            raise ValueError(f"Unexpected Natural Earth texture size: {image.size}")
        return image
