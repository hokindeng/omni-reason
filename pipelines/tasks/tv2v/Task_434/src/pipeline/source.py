"""Deterministic SEVIR catalog pairing and Gate A manifest construction.

SEVIR contains repeated event IDs for distinct spatial footprints.  Pairing by
event ID alone is therefore forbidden.  The canonical source key combines the
upstream event ID with coordinates quantized only to absorb sub-picometer CSV
float serialization noise; the original coordinates remain in each record.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import secrets
import stat
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from . import config as task_config
from . import rendering as task_rendering
from .config import (
    CATALOG_BYTES,
    CATALOG_SHA256,
    EXPECTED_GEOMETRY,
    EXPECTED_PATCH_METERS,
    FOOTPRINT_DECIMAL_PLACES,
    FOOTPRINT_FIELDS,
    FULL_EVENT_FRAMES,
    MODALITIES,
    TASK_ID,
    TASK_NAME,
    TEST_BOUNDARY_UTC,
    UTC_TIMESTAMP_FORMAT,
)
from .contracts import validate_candidate


class CatalogError(ValueError):
    """The source catalog cannot support an unambiguous Task 434 sample."""


class CatalogRowError(CatalogError):
    """One complete modality triple is ineligible for an exclusive reason."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decimal_key(value: str) -> str:
    quantum = Decimal(1).scaleb(-FOOTPRINT_DECIMAL_PLACES)
    try:
        parsed = Decimal(value)
        quantized = parsed.quantize(quantum, rounding=ROUND_HALF_EVEN)
    except (InvalidOperation, TypeError) as error:
        raise CatalogError(f"invalid footprint coordinate: {value!r}") from error
    if not parsed.is_finite():
        raise CatalogError(f"non-finite footprint coordinate: {value!r}")
    return format(quantized, ".8f")


def footprint_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(_decimal_key(row[field]) for field in FOOTPRINT_FIELDS)


def _offsets(value: str) -> tuple[int, ...]:
    if not isinstance(value, str):
        raise CatalogRowError("malformed_source_row", "minute_offsets is not text")
    parts = value.split(":")
    if any(re.fullmatch(r"-?[0-9]+", item) is None for item in parts):
        raise CatalogRowError(
            "malformed_source_row", f"invalid minute_offsets: {value!r}"
        )
    values = tuple(int(item) for item in parts)
    if len(values) != FULL_EVENT_FRAMES:
        raise CatalogRowError(
            "malformed_source_row",
            f"expected {FULL_EVENT_FRAMES} offsets, observed {len(values)}"
        )
    return values


def _utc_timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise CatalogRowError("malformed_utc_timestamp", "time_utc is not text")
    try:
        parsed = datetime.strptime(value, UTC_TIMESTAMP_FORMAT)
    except ValueError as error:
        raise CatalogRowError(
            "malformed_utc_timestamp", f"invalid UTC timestamp: {value!r}"
        ) from error
    if parsed.strftime(UTC_TIMESTAMP_FORMAT) != value:
        raise CatalogRowError(
            "malformed_utc_timestamp", f"non-canonical UTC timestamp: {value!r}"
        )
    return parsed.replace(tzinfo=timezone.utc)


def _split(time_utc: datetime) -> str:
    return "test" if time_utc >= TEST_BOUNDARY_UTC else "train"


def _nonnegative_int(value: str, field: str) -> int:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]+", value) is None:
        raise CatalogRowError(
            "malformed_source_row", f"invalid non-negative {field}: {value!r}"
        )
    return int(value)


def _positive_int(value: str, field: str) -> int:
    parsed = _nonnegative_int(value, field)
    if parsed == 0:
        raise CatalogRowError("malformed_source_row", f"{field} must be positive")
    return parsed


def _finite_float(value: str, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise CatalogRowError(
            "malformed_source_row", f"invalid numeric {field}: {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise CatalogRowError(
            "malformed_source_row", f"non-finite numeric {field}: {value!r}"
        )
    return parsed


def _safe_modality_path(value: str, modality: str, timestamp: datetime) -> str:
    if not isinstance(value, str) or value != value.strip():
        raise CatalogRowError(
            "unsafe_or_unexpected_modality_path", f"invalid source path: {value!r}"
        )
    path = PurePosixPath(value)
    raw_parts = value.split("/")
    safe_name = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*[.]h5", path.name)
    if (
        path.is_absolute()
        or "\\" in value
        or "//" in value
        or any(part in {"", ".", ".."} for part in raw_parts)
        or len(path.parts) != 3
        or path.parts[0] != modality
        or re.fullmatch(r"[0-9]{4}", path.parts[1]) is None
        or path.parts[1] != str(timestamp.year)
        or safe_name is None
    ):
        raise CatalogRowError(
            "unsafe_or_unexpected_modality_path",
            f"unexpected {modality} source path: {value!r}",
        )
    return value


def _source_row(
    row: dict[str, str], modality: str
) -> tuple[dict[str, Any], dict[str, float], datetime]:
    timestamp = _utc_timestamp(row["time_utc"])
    data_min = _finite_float(row["data_min"], "data_min")
    data_max = _finite_float(row["data_max"], "data_max")
    if data_min > data_max:
        raise CatalogRowError("malformed_source_row", "data_min exceeds data_max")
    source = {
        "file_name": _safe_modality_path(row["file_name"], modality, timestamp),
        "file_index": _nonnegative_int(row["file_index"], "file_index"),
        "time_utc": timestamp.strftime(UTC_TIMESTAMP_FORMAT),
        "minute_offsets": list(_offsets(row["minute_offsets"])),
        "size_x": _positive_int(row["size_x"], "size_x"),
        "size_y": _positive_int(row["size_y"], "size_y"),
        "height_m": _finite_float(row["height_m"], "height_m"),
        "width_m": _finite_float(row["width_m"], "width_m"),
        "pct_missing": _finite_float(row["pct_missing"], "pct_missing"),
    }
    # data_min/data_max are construction-only QC.  They are returned on a
    # separate channel and never placed in a candidate/source manifest row.
    return source, {"data_min": data_min, "data_max": data_max}, timestamp


def _iter_rows(catalog_path: Path) -> Iterable[dict[str, str]]:
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "id",
            "file_name",
            "file_index",
            "img_type",
            "time_utc",
            "minute_offsets",
            "size_x",
            "size_y",
            "height_m",
            "width_m",
            "pct_missing",
            "data_min",
            "data_max",
            *FOOTPRINT_FIELDS,
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or ()))
            raise CatalogError(f"catalog columns missing: {missing}")
        yield from reader


def catalog_candidates(
    catalog_path: Path,
    *,
    expected_sha256: str | None = CATALOG_SHA256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return clean triples ordered by VIL time, event ID, and footprint.

    A complete source triple is counted before quality exclusions.  Candidate
    rows then require safe modality paths, strict UTC timestamps, matching UTC
    date/split, and identical strictly increasing 49-value minute-offset lists.
    This does not assert equal acquisition-center timestamps: upstream sensor
    timestamps may differ while the three source timelines remain index-bound.
    """

    observed_bytes = catalog_path.stat().st_size
    observed_sha256 = sha256_file(catalog_path)
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise CatalogError(
            f"catalog SHA-256 mismatch: {observed_sha256} != {expected_sha256}"
        )
    if expected_sha256 == CATALOG_SHA256 and observed_bytes != CATALOG_BYTES:
        raise CatalogError(
            f"catalog byte-size mismatch: {observed_bytes} != {CATALOG_BYTES}"
        )

    grouped: dict[
        tuple[str, tuple[str, ...]], list[dict[str, str]]
    ] = defaultdict(list)
    relevant_rows = 0
    for row in _iter_rows(catalog_path):
        if row["img_type"] not in MODALITIES:
            continue
        relevant_rows += 1
        grouped[(row["id"], footprint_key(row))].append(row)

    source_triples = 0
    source_event_ids: set[str] = set()
    reasons: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    accepted_qc_ranges = {
        name: {
            "data_min_min": math.inf,
            "data_min_max": -math.inf,
            "data_max_min": math.inf,
            "data_max_max": -math.inf,
        }
        for name in MODALITIES
    }
    for (event_id, footprint), rows in grouped.items():
        multiplicity = Counter(row["img_type"] for row in rows)
        if set(multiplicity) != set(MODALITIES):
            reasons["missing_required_modality"] += 1
            continue
        if any(multiplicity[name] != 1 for name in MODALITIES):
            reasons["ambiguous_modality_within_footprint"] += 1
            continue

        source_triples += 1
        source_event_ids.add(event_id)
        by_type = {row["img_type"]: row for row in rows}
        try:
            parsed_rows = {
                name: _source_row(by_type[name], name) for name in MODALITIES
            }
        except CatalogRowError as error:
            reasons[error.reason] += 1
            continue
        except (KeyError, TypeError, ValueError):
            reasons["malformed_source_row"] += 1
            continue
        parsed = {name: parsed_rows[name][0] for name in MODALITIES}
        construction_qc = {name: parsed_rows[name][1] for name in MODALITIES}
        timestamps = {name: parsed_rows[name][2] for name in MODALITIES}

        if any(parsed[name]["pct_missing"] != 0.0 for name in MODALITIES):
            reasons["pct_missing_nonzero"] += 1
            continue
        if any(
            (parsed[name]["size_x"], parsed[name]["size_y"])
            != EXPECTED_GEOMETRY[name]
            for name in MODALITIES
        ):
            reasons["unexpected_sensor_geometry"] += 1
            continue
        if any(
            (parsed[name]["height_m"], parsed[name]["width_m"])
            != EXPECTED_PATCH_METERS
            for name in MODALITIES
        ):
            reasons["unexpected_spatial_footprint_size"] += 1
            continue
        modality_offsets = {
            name: tuple(parsed[name]["minute_offsets"]) for name in MODALITIES
        }
        if any(
            any(left >= right for left, right in zip(values, values[1:]))
            for values in modality_offsets.values()
        ):
            reasons["minute_offsets_not_strictly_increasing"] += 1
            continue
        if len(set(modality_offsets.values())) != 1:
            reasons["minute_offsets_mismatch"] += 1
            continue
        if len({value.date() for value in timestamps.values()}) != 1:
            reasons["utc_date_mismatch"] += 1
            continue
        modality_splits = {_split(value) for value in timestamps.values()}
        if len(modality_splits) != 1:
            reasons["split_mismatch"] += 1
            continue

        footprint_text = "|".join(footprint)
        spatial_id = hashlib.sha256(footprint_text.encode("ascii")).hexdigest()[
            :16
        ]
        accepted.append(
            {
                "event_id": event_id,
                "spatial_id": spatial_id,
                "footprint_key": list(footprint),
                "bounds": {
                    field: float(by_type["vil"][field]) for field in FOOTPRINT_FIELDS
                },
                "source_footprints": {
                    name: {field: by_type[name][field] for field in FOOTPRINT_FIELDS}
                    for name in MODALITIES
                },
                "split": modality_splits.pop(),
                "pairing_authority": (
                    "event-id+quantized-spatial-footprint+identical-minute-offset-index"
                ),
                "modalities": parsed,
            }
        )
        for name, values in construction_qc.items():
            summary = accepted_qc_ranges[name]
            summary["data_min_min"] = min(
                summary["data_min_min"], values["data_min"]
            )
            summary["data_min_max"] = max(
                summary["data_min_max"], values["data_min"]
            )
            summary["data_max_min"] = min(
                summary["data_max_min"], values["data_max"]
            )
            summary["data_max_max"] = max(
                summary["data_max_max"], values["data_max"]
            )

    accepted.sort(
        key=lambda row: (
            row["modalities"]["vil"]["time_utc"],
            row["event_id"].encode("utf-8"),
            row["spatial_id"],
        )
    )
    for ordinal, row in enumerate(accepted):
        row["ordinal"] = ordinal
        row["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        validate_candidate(row)

    split_counts = Counter(row["split"] for row in accepted)
    serializable_qc_ranges = {
        name: {
            key: (None if not math.isfinite(value) else value)
            for key, value in summary.items()
        }
        for name, summary in accepted_qc_ranges.items()
    }
    audit: dict[str, Any] = {
        "audit_scope": "offline-construction-only-not-model-visible-metadata",
        "catalog_bytes": observed_bytes,
        "catalog_sha256": observed_sha256,
        "relevant_catalog_rows": relevant_rows,
        "spatial_event_triples": source_triples,
        "unique_event_ids_in_triples": len(source_event_ids),
        "duplicate_id_additional_footprints": source_triples - len(source_event_ids),
        "accepted_candidates": len(accepted),
        "accepted_split_counts": dict(sorted(split_counts.items())),
        "rejection_counts": dict(sorted(reasons.items())),
        "candidate_key": "event_id + footprint rounded to 8 decimals",
        "temporal_pairing": (
            "official indices 0..48 with identical strictly increasing "
            "minute_offsets; acquisition-center timestamps may differ"
        ),
        "offline_construction_qc": {
            "model_visible": False,
            "forbidden_metadata_fields": ["data_min", "data_max"],
            "accepted_catalog_numeric_ranges": serializable_qc_ranges,
        },
    }
    return accepted, audit


PUBLICATION_PROTOCOL = "task434-create-only-commit-marker-v2"

PUBLICATION_STATE_RULE = (
    "published only when the commit marker and both hash-bound "
    "payloads exist and verify"
)
WRITE_POLICY = "recoverable-create-only-atomic-commit-marker"

# Exact official CATALOG.csv semantics.  A production publication verifier
# does not merely trust a self-signed marker: it also binds the frozen source
# identity and the reproduced aggregate census.
FROZEN_CATALOG_AUDIT = {
    "catalog_bytes": CATALOG_BYTES,
    "catalog_sha256": CATALOG_SHA256,
    "relevant_catalog_rows": 47_486,
    "spatial_event_triples": 12_968,
    "unique_event_ids_in_triples": 12_896,
    "duplicate_id_additional_footprints": 72,
    "accepted_candidates": 10_437,
    "accepted_split_counts": {"test": 2_520, "train": 7_917},
    "rejection_counts": {
        "malformed_source_row": 3,
        "minute_offsets_mismatch": 792,
        "minute_offsets_not_strictly_increasing": 579,
        "missing_required_modality": 7_988,
        "pct_missing_nonzero": 1_141,
        "utc_date_mismatch": 16,
    },
}
FROZEN_MANIFEST_BYTES = 22_391_373
FROZEN_MANIFEST_SHA256 = (
    "6e7fb5618a4cee623d31e1055fd9224b788084d6d7a511f5acaac09e52a05a68"
)
FROZEN_CATALOG_NUMERIC_RANGES = {
    "ir069": {
        "data_min_min": -25_771.123046875,
        "data_min_max": -15.590596199035645,
        "data_max_min": -48.28739547729492,
        "data_max_max": 22.876953125,
    },
    "ir107": {
        "data_min_min": -92.7969970703125,
        "data_min_max": 18.269269943237305,
        "data_max_min": -36.946266174316406,
        "data_max_max": 56.19781112670898,
    },
    "vil": {
        "data_min_min": 0.0,
        "data_min_max": 0.0,
        "data_max_min": 0.0,
        "data_max_max": 254.0,
    },
}


# This trust root is intentionally independent of the descriptive config
# values below.  A change to executable rendering code must be reviewed and
# explicitly re-frozen rather than hidden behind unchanged palette constants.
FROZEN_RENDERING_SOURCE_SHA256 = (
    "0547e30fe86a1c59dbaa750cbdbf559b55efc30425ff2f9cae1054b7cd9ddb2c"
)


def _renderer_source_snapshot() -> bytes:
    """Capture the actual sibling renderer through one no-follow directory FD."""

    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise CatalogError("Task 434 renderer verification requires no-follow I/O")
    directory = Path(__file__).resolve(strict=True).parent
    try:
        directory_stat = os.stat(directory, follow_symlinks=False)
        directory_fd = os.open(
            directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except OSError as error:
        raise CatalogError(
            "Task 434 cannot freeze the renderer source directory"
        ) from error
    descriptor = -1
    try:
        opened_directory_stat = os.fstat(directory_fd)
        expected_directory = (directory_stat.st_dev, directory_stat.st_ino)
        if (
            not stat.S_ISDIR(directory_stat.st_mode)
            or not stat.S_ISDIR(opened_directory_stat.st_mode)
            or (opened_directory_stat.st_dev, opened_directory_stat.st_ino)
            != expected_directory
        ):
            raise CatalogError("Task 434 renderer source directory was replaced")
        try:
            descriptor = os.open(
                "rendering.py",
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
        except OSError as error:
            raise CatalogError(
                "Task 434 cannot open the frozen renderer source"
            ) from error
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise CatalogError("Task 434 renderer source is not a regular file")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            first = handle.read()
            handle.seek(0)
            second = handle.read()
        after = os.fstat(descriptor)
        final_directory_stat = os.stat(directory, follow_symlinks=False)
        stable_file = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) == (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if (
            first != second
            or len(first) != before.st_size
            or not stable_file
            or (final_directory_stat.st_dev, final_directory_stat.st_ino)
            != expected_directory
        ):
            raise CatalogError("Task 434 renderer source changed during verification")
        return first
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(directory_fd)


def _runtime_array_identity(value: Any, label: str) -> dict[str, Any]:
    """Return a stable identity for one executable renderer lookup array."""

    try:
        payload = value.tobytes(order="C")
        shape = [int(item) for item in value.shape]
        dtype = str(value.dtype)
    except (AttributeError, TypeError, ValueError) as error:
        raise CatalogError(
            f"Task 434 runtime {label} is not a numeric array"
        ) from error
    return {
        "dtype": dtype,
        "shape": shape,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def canonical_render_contract() -> dict[str, Any]:
    """Return the complete Task 434 rendering identity from current code."""

    renderer_source_sha256 = hashlib.sha256(_renderer_source_snapshot()).hexdigest()
    if renderer_source_sha256 != FROZEN_RENDERING_SOURCE_SHA256:
        raise CatalogError(
            "Task 434 executable renderer source disagrees with frozen code"
        )
    runtime_ir_lut = _runtime_array_identity(task_rendering._IR_LUT, "IR LUT")
    runtime_vil_colors = _runtime_array_identity(
        task_rendering._VIL_COLORS, "VIL palette"
    )
    runtime_vil_boundaries = _runtime_array_identity(
        task_rendering._VIL_BOUNDARIES, "VIL boundaries"
    )
    expected_vil_colors = _runtime_array_identity(
        task_rendering.np.asarray(
            task_config.VIL_PALETTE_COLORS, dtype=task_rendering.np.uint8
        ),
        "configured VIL palette",
    )
    expected_vil_boundaries = _runtime_array_identity(
        task_rendering.np.asarray(
            task_config.VIL_PALETTE_BOUNDARIES, dtype=task_rendering.np.uint8
        ),
        "configured VIL boundaries",
    )
    try:
        runtime_parameters = {
            "expected_geometry": {
                modality: list(task_rendering.EXPECTED_GEOMETRY[modality])
                for modality in task_config.MODALITIES
            },
            "full_event_frames": task_rendering.FULL_EVENT_FRAMES,
            "ir_display_ranges_encoded": {
                modality: list(task_rendering.IR_DISPLAY_RANGES_ENCODED[modality])
                for modality in ("ir069", "ir107")
            },
            "target_display_scale": task_rendering.TARGET_DISPLAY_SCALE,
            "vil_palette_search_side": task_rendering.VIL_PALETTE_SEARCH_SIDE,
        }
        expected_runtime_parameters = {
            "expected_geometry": {
                modality: list(task_config.EXPECTED_GEOMETRY[modality])
                for modality in task_config.MODALITIES
            },
            "full_event_frames": task_config.FULL_EVENT_FRAMES,
            "ir_display_ranges_encoded": {
                modality: list(task_config.IR_DISPLAY_RANGES_ENCODED[modality])
                for modality in ("ir069", "ir107")
            },
            "target_display_scale": task_config.TARGET_DISPLAY_SCALE,
            "vil_palette_search_side": task_config.VIL_PALETTE_SEARCH_SIDE,
        }
    except (KeyError, TypeError, ValueError) as error:
        raise CatalogError("Task 434 runtime renderer parameters are invalid") from error
    if runtime_ir_lut["sha256"] != task_config.IR_LUT_SHA256:
        raise CatalogError("Task 434 runtime IR LUT disagrees with frozen config")
    if runtime_vil_colors != expected_vil_colors:
        raise CatalogError("Task 434 runtime VIL palette disagrees with frozen config")
    if runtime_vil_boundaries != expected_vil_boundaries:
        raise CatalogError(
            "Task 434 runtime VIL boundaries disagree with frozen config"
        )
    if runtime_parameters != expected_runtime_parameters:
        raise CatalogError(
            "Task 434 runtime renderer parameters disagree with frozen config"
        )

    return {
        "schema_version": "task434-render-contract/1",
        "task": {"id": task_config.TASK_ID, "name": task_config.TASK_NAME},
        # Preserve the legacy field name/bytes of the reviewed render contract;
        # this is its semantic version, not the producing implementation version.
        "pipeline_version": task_config.RENDER_CONTRACT_VERSION,
        "prompt_sha256": hashlib.sha256(task_config.PROMPT.encode("utf-8")).hexdigest(),
        "renderer_implementation": {
            "path": "src/pipeline/rendering.py",
            "source_sha256": renderer_source_sha256,
            "runtime_ir_lut": runtime_ir_lut,
            "runtime_parameters": runtime_parameters,
            "runtime_vil_colors": runtime_vil_colors,
            "runtime_vil_boundaries": runtime_vil_boundaries,
        },
        "frame_contract": {
            "source_indices": list(range(task_config.FULL_EVENT_FRAMES)),
            "frame_count": task_config.FULL_EVENT_FRAMES,
            "playback_fps": task_config.PLAYBACK_FPS,
            "physical_cadence_minutes": task_config.PHYSICAL_FRAME_CADENCE_MINUTES,
        },
        "composition": {
            "left_panel": "ir069",
            "right_panel": "ir107",
            "source_geometry": {
                modality: list(task_config.EXPECTED_GEOMETRY[modality])
                for modality in task_config.MODALITIES
            },
            "ir_scale": [2, 2],
            "ir_resampling": "exact-nearest-neighbor-repeat",
            "input_geometry": [768, 384],
            "target_scale": [
                task_config.TARGET_DISPLAY_SCALE,
                task_config.TARGET_DISPLAY_SCALE,
            ],
            "target_resampling": "exact-nearest-neighbor-repeat",
            "target_geometry": [
                task_config.EXPECTED_GEOMETRY["vil"][1]
                * task_config.TARGET_DISPLAY_SCALE,
                task_config.EXPECTED_GEOMETRY["vil"][0]
                * task_config.TARGET_DISPLAY_SCALE,
            ],
        },
        "ir_render": {
            "display_ranges_encoded": {
                modality: list(task_config.IR_DISPLAY_RANGES_ENCODED[modality])
                for modality in ("ir069", "ir107")
            },
            "storage_celsius_per_unit": task_config.IR_STORAGE_CELSIUS_PER_UNIT,
            "lut_definition": task_config.IR_LUT_DEFINITION,
            "lut_sha256": task_config.IR_LUT_SHA256,
            "rounding": "floor(x + 0.5)",
            "fill_policy": task_config.IR_FILL_POLICY,
        },
        "vil_render": {
            "palette_colors": [list(color) for color in task_config.VIL_PALETTE_COLORS],
            "palette_boundaries": list(task_config.VIL_PALETTE_BOUNDARIES),
            "search_side": task_config.VIL_PALETTE_SEARCH_SIDE,
            "fill_policy": task_config.VIL_FILL_POLICY,
            "task242_source": {
                "commit": task_config.VIL_TASK242_SOURCE_COMMIT,
                "path": task_config.VIL_TASK242_SOURCE_PATH,
                "sha256": task_config.VIL_TASK242_SOURCE_SHA256,
            },
        },
    }


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# This independent literal is the reviewed Task 434 render-contract trust root.
# Production verification recomputes the contract from current code and requires
# exact agreement with this digest and with the audit/commit marker.
FROZEN_RENDER_CONTRACT_SHA256 = (
    "70da6acf4a972fcc1eb20073b7753fdaa44604addf411a19f8ab16a41d323920"
)

_AUDIT_KEYS = frozenset(
    {
        "audit_scope",
        "catalog_bytes",
        "catalog_sha256",
        "relevant_catalog_rows",
        "spatial_event_triples",
        "unique_event_ids_in_triples",
        "duplicate_id_additional_footprints",
        "accepted_candidates",
        "accepted_split_counts",
        "rejection_counts",
        "candidate_key",
        "temporal_pairing",
        "offline_construction_qc",
        "manifest_rows",
        "manifest_sha256",
        "write_policy",
        "publication",
        "render_contract",
        "render_contract_sha256",
    }
)
_CANDIDATE_KEYS = frozenset(
    {
        "event_id",
        "spatial_id",
        "footprint_key",
        "bounds",
        "source_footprints",
        "split",
        "pairing_authority",
        "modalities",
        "ordinal",
        "sample_id",
    }
)
_SOURCE_KEYS = frozenset(
    {
        "file_name",
        "file_index",
        "time_utc",
        "minute_offsets",
        "size_x",
        "size_y",
        "height_m",
        "width_m",
        "pct_missing",
    }
)


@dataclass(frozen=True)
class _PublicationPaths:
    directory: Path
    directory_device: int
    directory_inode: int
    manifest: Path
    audit: Path
    marker: Path


@dataclass(frozen=True)
class _FrozenPublicationDirectory:
    paths: _PublicationPaths
    descriptor: int
    device: int
    inode: int


@dataclass(frozen=True)
class VerifiedManifestPublication:
    """One immutable, semantically verified publication snapshot.

    Consumers must use these captured bytes/parsed values rather than reopen
    the paths after verification.  A concurrent rename after the file
    descriptors were read therefore cannot change what the caller consumes.
    """

    marker_path: Path
    manifest_path: Path
    audit_path: Path
    marker_bytes: bytes
    manifest_bytes: bytes
    audit_bytes: bytes
    marker: Mapping[str, Any]
    audit: Mapping[str, Any]
    render_contract: Mapping[str, Any]
    render_contract_sha256: str
    candidates: tuple[Mapping[str, Any], ...]


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _freeze_json(nested) for key, nested in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(nested) for nested in value)
    return value


def _publication_paths(output_path: Path, audit_path: Path) -> _PublicationPaths:
    """Freeze safe canonical same-directory publication destinations.

    The directory must already exist.  Rejecting explicit parent traversal and
    resolving every existing directory component before catalog work prevents
    a lexical alias such as ``missing/../audit.json`` from publishing only the
    first payload and then failing at the second destination.
    """

    output_path = Path(output_path)
    audit_path = Path(audit_path)
    for label, destination in (("manifest", output_path), ("audit", audit_path)):
        if ".." in destination.parts:
            raise CatalogError(
                f"Task 434 {label} destination must not contain '..' traversal"
            )
        if destination.name in {"", ".", ".."}:
            raise CatalogError(f"Task 434 {label} destination has no filename")
        try:
            parent = destination.parent.resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError) as error:
            raise CatalogError(
                f"Task 434 {label} publication directory is not traversable"
            ) from error
        if not parent.is_dir():
            raise CatalogError(
                f"Task 434 {label} publication parent is not a directory"
            )
        canonical = parent / destination.name
        if label == "manifest":
            canonical_output = canonical
            output_parent = parent
        else:
            canonical_audit = canonical
            audit_parent = parent

    if output_parent != audit_parent:
        raise CatalogError(
            "manifest and audit must share one canonical directory for atomic "
            "marker publication"
        )
    marker = output_parent / f"{canonical_output.name}.commit.json"
    if len({canonical_output, canonical_audit, marker}) != 3:
        raise CatalogError(
            "manifest, audit, and publication marker destinations must be distinct"
        )
    try:
        directory_stat = os.stat(output_parent, follow_symlinks=False)
    except OSError as error:
        raise CatalogError("Task 434 canonical publication directory vanished") from error
    if not stat.S_ISDIR(directory_stat.st_mode):
        raise CatalogError("Task 434 canonical publication path is not a directory")
    return _PublicationPaths(
        directory=output_parent,
        directory_device=directory_stat.st_dev,
        directory_inode=directory_stat.st_ino,
        manifest=canonical_output,
        audit=canonical_audit,
        marker=marker,
    )


def _assert_publication_directory(
    publication: _FrozenPublicationDirectory,
) -> None:
    """Reject rename/replacement while dirfd keeps I/O on the frozen inode."""

    try:
        path_stat = os.stat(publication.paths.directory, follow_symlinks=False)
        descriptor_stat = os.fstat(publication.descriptor)
    except OSError as error:
        raise CatalogError("Task 434 publication directory binding was replaced") from error
    expected = (publication.device, publication.inode)
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or not stat.S_ISDIR(descriptor_stat.st_mode)
        or (path_stat.st_dev, path_stat.st_ino) != expected
        or (descriptor_stat.st_dev, descriptor_stat.st_ino) != expected
    ):
        raise CatalogError("Task 434 publication directory binding was replaced")


@contextmanager
def _open_publication_directory(
    paths: _PublicationPaths,
) -> Iterable[_FrozenPublicationDirectory]:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise CatalogError("Task 434 publication requires O_DIRECTORY and O_NOFOLLOW")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        descriptor = os.open(paths.directory, flags)
    except OSError as error:
        raise CatalogError("Task 434 cannot freeze publication directory") from error
    publication = _FrozenPublicationDirectory(
        paths=paths,
        descriptor=descriptor,
        device=paths.directory_device,
        inode=paths.directory_inode,
    )
    try:
        _assert_publication_directory(publication)
        yield publication
        _assert_publication_directory(publication)
    finally:
        os.close(descriptor)


def publication_marker_path(output_path: Path, audit_path: Path) -> Path:
    """Return the single file whose existence commits a manifest publication.

    Both payloads and the marker deliberately share one directory.  This keeps
    the marker portable (it binds basenames, sizes, and hashes rather than
    machine-local absolute paths) and lets a consumer discover the complete
    publication without consulting another filesystem.
    """

    return _publication_paths(output_path, audit_path).marker


def _entry_name(publication: _FrozenPublicationDirectory, destination: Path) -> str:
    if destination.parent != publication.paths.directory or destination.name in {
        "", ".", ".."
    }:
        raise CatalogError("Task 434 publication entry escaped the frozen directory")
    return destination.name


def _entry_exists(
    publication: _FrozenPublicationDirectory, destination: Path
) -> bool:
    _assert_publication_directory(publication)
    name = _entry_name(publication, destination)
    try:
        os.stat(name, dir_fd=publication.descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _fsync_directory(publication: _FrozenPublicationDirectory) -> None:
    _assert_publication_directory(publication)
    os.fsync(publication.descriptor)
    _assert_publication_directory(publication)


def _read_regular_file(
    publication: _FrozenPublicationDirectory, destination: Path
) -> bytes:
    """Capture one regular-file snapshot without following a final symlink."""

    _assert_publication_directory(publication)
    name = _entry_name(publication, destination)
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        descriptor = os.open(name, flags, dir_fd=publication.descriptor)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise FileExistsError(
            f"cannot safely verify publication destination: {destination}"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise FileExistsError(
                f"publication destination is not a regular file: {destination}"
            )
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            content = handle.read()
        _assert_publication_directory(publication)
        return content
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _verify_exact_file(
    publication: _FrozenPublicationDirectory,
    destination: Path,
    content: bytes,
) -> None:
    """Verify one pre-existing regular file without following a symlink."""

    observed = _read_regular_file(publication, destination)
    if observed != content:
        raise FileExistsError(
            f"refusing conflicting create-only publication file: {destination}"
        )


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _require_exact_keys(value: Any, expected: frozenset[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != set(expected):
        observed = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise CatalogError(
            f"Task 434 {label} has the wrong exact schema: {observed!r}"
        )


def _nonnegative_json_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CatalogError(f"Task 434 {label} must be a non-negative integer")
    return value


def _validate_manifest_candidate(candidate: Any, ordinal: int) -> None:
    """Validate the complete serialized candidate schema and source binding."""

    _require_exact_keys(candidate, _CANDIDATE_KEYS, f"manifest row {ordinal}")
    try:
        validate_candidate(candidate)
    except (KeyError, TypeError, ValueError) as error:
        raise CatalogError(
            f"Task 434 manifest row {ordinal} violates the candidate contract"
        ) from error
    if candidate["ordinal"] != ordinal:
        raise CatalogError(
            f"Task 434 manifest row {ordinal} has a noncontiguous ordinal"
        )
    event_id = candidate["event_id"]
    if (
        not isinstance(event_id, str)
        or not event_id
        or event_id != event_id.strip()
    ):
        raise CatalogError(f"Task 434 manifest row {ordinal} has an invalid event_id")

    footprint = candidate["footprint_key"]
    if (
        not isinstance(footprint, list)
        or len(footprint) != len(FOOTPRINT_FIELDS)
        or any(not isinstance(value, str) for value in footprint)
    ):
        raise CatalogError(
            f"Task 434 manifest row {ordinal} has an invalid footprint key"
        )
    try:
        if [_decimal_key(value) for value in footprint] != footprint:
            raise CatalogError(
                f"Task 434 manifest row {ordinal} has a noncanonical footprint key"
            )
    except CatalogError as error:
        raise CatalogError(
            f"Task 434 manifest row {ordinal} has an invalid footprint key"
        ) from error
    expected_spatial_id = hashlib.sha256(
        "|".join(footprint).encode("ascii")
    ).hexdigest()[:16]
    if candidate["spatial_id"] != expected_spatial_id:
        raise CatalogError(
            f"Task 434 manifest row {ordinal} has a false spatial identity"
        )

    bounds = candidate["bounds"]
    _require_exact_keys(bounds, frozenset(FOOTPRINT_FIELDS), f"row {ordinal} bounds")
    source_footprints = candidate["source_footprints"]
    if not isinstance(source_footprints, dict) or set(source_footprints) != set(
        MODALITIES
    ):
        raise CatalogError(
            f"Task 434 manifest row {ordinal} has the wrong source footprints"
        )
    for modality in MODALITIES:
        source_footprint = source_footprints[modality]
        _require_exact_keys(
            source_footprint,
            frozenset(FOOTPRINT_FIELDS),
            f"row {ordinal} {modality} footprint",
        )
        for index, field in enumerate(FOOTPRINT_FIELDS):
            value = source_footprint[field]
            if not isinstance(value, str) or _decimal_key(value) != footprint[index]:
                raise CatalogError(
                    f"Task 434 manifest row {ordinal} has a cross-modality "
                    "footprint mismatch"
                )
    for field in FOOTPRINT_FIELDS:
        value = bounds[field]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) != float(source_footprints["vil"][field])
        ):
            raise CatalogError(
                f"Task 434 manifest row {ordinal} has invalid VIL-derived bounds"
            )

    modalities = candidate["modalities"]
    if not isinstance(modalities, dict) or set(modalities) != set(MODALITIES):
        raise CatalogError(f"Task 434 manifest row {ordinal} has invalid modalities")
    for modality in MODALITIES:
        source = modalities[modality]
        _require_exact_keys(source, _SOURCE_KEYS, f"row {ordinal} {modality} source")
        try:
            timestamp = _utc_timestamp(source["time_utc"])
            _safe_modality_path(source["file_name"], modality, timestamp)
        except CatalogRowError as error:
            raise CatalogError(
                f"Task 434 manifest row {ordinal} has an invalid {modality} source"
            ) from error
        for field in ("height_m", "width_m", "pct_missing"):
            value = source[field]
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                raise CatalogError(
                    f"Task 434 manifest row {ordinal} has non-finite {modality} {field}"
                )
        if (float(source["height_m"]), float(source["width_m"])) != (
            EXPECTED_PATCH_METERS
        ):
            raise CatalogError(
                f"Task 434 manifest row {ordinal} has the wrong spatial dimensions"
            )
        if float(source["pct_missing"]) != 0.0:
            raise CatalogError(
                f"Task 434 manifest row {ordinal} admits missing source pixels"
            )


def _parse_manifest_snapshot(manifest_bytes: bytes) -> list[dict[str, Any]]:
    if not manifest_bytes:
        raise CatalogError("Task 434 publication manifest must not be empty")
    try:
        text = manifest_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CatalogError("Task 434 manifest is not UTF-8 JSONL") from error
    candidates: list[dict[str, Any]] = []
    for ordinal, line in enumerate(text.splitlines()):
        if not line:
            raise CatalogError("Task 434 manifest contains a blank JSONL row")
        try:
            candidate = json.loads(line)
        except (json.JSONDecodeError, TypeError) as error:
            raise CatalogError(
                f"Task 434 manifest row {ordinal} is not JSON"
            ) from error
        _validate_manifest_candidate(candidate, ordinal)
        candidates.append(candidate)
    canonical = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in candidates
    ).encode("utf-8")
    if canonical != manifest_bytes:
        raise CatalogError("Task 434 manifest is not in canonical JSONL encoding")

    previous: tuple[str, bytes, str] | None = None
    logical_identities: set[tuple[str, str]] = set()
    for ordinal, candidate in enumerate(candidates):
        order_key = (
            candidate["modalities"]["vil"]["time_utc"],
            candidate["event_id"].encode("utf-8"),
            candidate["spatial_id"],
        )
        if previous is not None and order_key <= previous:
            raise CatalogError(
                f"Task 434 manifest row {ordinal} violates deterministic ordering"
            )
        previous = order_key
        identity = (candidate["event_id"], candidate["spatial_id"])
        if identity in logical_identities:
            raise CatalogError(
                f"Task 434 manifest row {ordinal} duplicates a logical candidate"
            )
        logical_identities.add(identity)
    return candidates


def _validate_offline_qc(value: Any, candidate_count: int) -> None:
    _require_exact_keys(
        value,
        frozenset(
            {
                "model_visible",
                "forbidden_metadata_fields",
                "accepted_catalog_numeric_ranges",
            }
        ),
        "offline construction QC",
    )
    if value["model_visible"] is not False or value["forbidden_metadata_fields"] != [
        "data_min",
        "data_max",
    ]:
        raise CatalogError("Task 434 offline QC visibility contract changed")
    ranges = value["accepted_catalog_numeric_ranges"]
    if not isinstance(ranges, dict) or set(ranges) != set(MODALITIES):
        raise CatalogError("Task 434 offline QC modality schema changed")
    range_keys = frozenset(
        {"data_min_min", "data_min_max", "data_max_min", "data_max_max"}
    )
    for modality in MODALITIES:
        summary = ranges[modality]
        _require_exact_keys(summary, range_keys, f"offline QC {modality} range")
        values = [summary[key] for key in sorted(range_keys)]
        if candidate_count == 0 and all(item is None for item in values):
            continue
        if any(
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            or not math.isfinite(float(item))
            for item in values
        ):
            raise CatalogError(f"Task 434 offline QC {modality} range is invalid")
        if (
            float(summary["data_min_min"]) > float(summary["data_min_max"])
            or float(summary["data_max_min"]) > float(summary["data_max_max"])
            or float(summary["data_min_min"]) > float(summary["data_max_max"])
        ):
            raise CatalogError(f"Task 434 offline QC {modality} range is inverted")


def _validate_audit_snapshot(
    audit: Any,
    audit_bytes: bytes,
    manifest_bytes: bytes,
    candidates: list[dict[str, Any]],
    paths: _PublicationPaths,
    render_contract: dict[str, Any],
    render_contract_sha256: str,
    *,
    require_frozen_catalog: bool,
) -> None:
    _require_exact_keys(audit, _AUDIT_KEYS, "audit")
    if _canonical_json_bytes(audit) != audit_bytes:
        raise CatalogError("Task 434 audit is not in canonical JSON encoding")
    if (
        audit["render_contract"] != render_contract
        or audit["render_contract_sha256"] != render_contract_sha256
    ):
        raise CatalogError("Task 434 audit render-contract identity changed")
    if audit["audit_scope"] != "offline-construction-only-not-model-visible-metadata":
        raise CatalogError("Task 434 audit scope changed")
    if audit["candidate_key"] != "event_id + footprint rounded to 8 decimals":
        raise CatalogError("Task 434 candidate-key contract changed")
    if audit["temporal_pairing"] != (
        "official indices 0..48 with identical strictly increasing "
        "minute_offsets; acquisition-center timestamps may differ"
    ):
        raise CatalogError("Task 434 temporal-pairing contract changed")
    if audit["write_policy"] != WRITE_POLICY:
        raise CatalogError("Task 434 publication write policy changed")
    expected_publication = {
        "protocol": PUBLICATION_PROTOCOL,
        "manifest_file": paths.manifest.name,
        "audit_file": paths.audit.name,
        "commit_marker_file": paths.marker.name,
        "state_rule": PUBLICATION_STATE_RULE,
    }
    if audit["publication"] != expected_publication:
        raise CatalogError("Task 434 audit publication binding changed")

    count_fields = (
        "catalog_bytes",
        "relevant_catalog_rows",
        "spatial_event_triples",
        "unique_event_ids_in_triples",
        "duplicate_id_additional_footprints",
        "accepted_candidates",
        "manifest_rows",
    )
    for field in count_fields:
        _nonnegative_json_int(audit[field], f"audit {field}")
    if audit["catalog_bytes"] == 0:
        raise CatalogError("Task 434 audit cannot bind an empty catalog")
    if (
        not isinstance(audit["catalog_sha256"], str)
        or re.fullmatch(r"[0-9a-f]{64}", audit["catalog_sha256"]) is None
    ):
        raise CatalogError("Task 434 audit has an invalid catalog digest")
    if (
        not isinstance(audit["manifest_sha256"], str)
        or audit["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()
    ):
        raise CatalogError("Task 434 audit has the wrong manifest digest")
    candidate_count = len(candidates)
    if candidate_count == 0:
        raise CatalogError("Task 434 publication cannot self-sign an empty bundle")
    if (
        audit["accepted_candidates"] != candidate_count
        or audit["manifest_rows"] != candidate_count
    ):
        raise CatalogError("Task 434 audit candidate counts disagree with the manifest")

    split_counts = dict(sorted(Counter(row["split"] for row in candidates).items()))
    observed_split_counts = audit["accepted_split_counts"]
    if not isinstance(observed_split_counts, dict) or set(observed_split_counts) - {
        "train",
        "test",
    }:
        raise CatalogError("Task 434 audit has invalid split-count keys")
    for split, count in observed_split_counts.items():
        _nonnegative_json_int(count, f"audit split {split}")
    if observed_split_counts != split_counts:
        raise CatalogError("Task 434 audit split counts disagree with manifest rows")

    rejection_counts = audit["rejection_counts"]
    allowed_rejections = {
        "missing_required_modality",
        "ambiguous_modality_within_footprint",
        "malformed_source_row",
        "malformed_utc_timestamp",
        "unsafe_or_unexpected_modality_path",
        "pct_missing_nonzero",
        "unexpected_sensor_geometry",
        "unexpected_spatial_footprint_size",
        "minute_offsets_not_strictly_increasing",
        "minute_offsets_mismatch",
        "utc_date_mismatch",
        "split_mismatch",
    }
    if (
        not isinstance(rejection_counts, dict)
        or set(rejection_counts) - allowed_rejections
    ):
        raise CatalogError("Task 434 audit has unknown rejection categories")
    for reason, count in rejection_counts.items():
        if _nonnegative_json_int(count, f"audit rejection {reason}") == 0:
            raise CatalogError("Task 434 audit must omit zero-valued rejection counts")
    exclusive_rejections = sum(
        count
        for reason, count in rejection_counts.items()
        if reason
        not in {"missing_required_modality", "ambiguous_modality_within_footprint"}
    )
    if audit["spatial_event_triples"] - exclusive_rejections != candidate_count:
        raise CatalogError(
            "Task 434 audit exclusive rejection accounting is inconsistent"
        )
    if (
        audit["unique_event_ids_in_triples"] > audit["spatial_event_triples"]
        or audit["duplicate_id_additional_footprints"]
        != audit["spatial_event_triples"] - audit["unique_event_ids_in_triples"]
    ):
        raise CatalogError("Task 434 audit spatial identity accounting is inconsistent")
    _validate_offline_qc(audit["offline_construction_qc"], candidate_count)

    if require_frozen_catalog:
        if render_contract_sha256 != FROZEN_RENDER_CONTRACT_SHA256:
            raise CatalogError(
                "Task 434 current code disagrees with the frozen render contract"
            )
        for field, expected in FROZEN_CATALOG_AUDIT.items():
            if audit[field] != expected:
                raise CatalogError(
                    f"Task 434 production publication disagrees with frozen {field}"
                )
        if (
            len(manifest_bytes) != FROZEN_MANIFEST_BYTES
            or audit["manifest_sha256"] != FROZEN_MANIFEST_SHA256
        ):
            raise CatalogError(
                "Task 434 production publication disagrees with the frozen "
                "canonical manifest"
            )
        if (
            audit["offline_construction_qc"]["accepted_catalog_numeric_ranges"]
            != FROZEN_CATALOG_NUMERIC_RANGES
        ):
            raise CatalogError(
                "Task 434 production publication disagrees with frozen offline "
                "catalog QC ranges"
            )


def _verify_manifest_publication_bytes(
    paths: _PublicationPaths,
    marker_bytes: bytes,
    manifest_bytes: bytes,
    audit_bytes: bytes,
    *,
    require_frozen_catalog: bool,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    str,
    list[dict[str, Any]],
]:
    """Apply consumer-equivalent verification to one in-memory publication."""

    render_contract = canonical_render_contract()
    render_contract_sha256 = _canonical_digest(render_contract)
    try:
        marker = json.loads(marker_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise CatalogError("invalid Task 434 publication commit marker") from error
    _require_exact_keys(
        marker,
        frozenset(
            {
                "schema_version", "protocol", "state", "manifest", "audit",
                "render_contract_sha256",
            }
        ),
        "publication marker",
    )
    for label in ("manifest", "audit"):
        _require_exact_keys(
            marker[label],
            frozenset({"file", "bytes", "sha256"}),
            f"publication marker {label} binding",
        )
    expected_marker = {
        "schema_version": "2.0",
        "protocol": PUBLICATION_PROTOCOL,
        "state": "COMMITTED",
        "render_contract_sha256": render_contract_sha256,
        "manifest": {
            "file": paths.manifest.name,
            "bytes": len(manifest_bytes),
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        },
        "audit": {
            "file": paths.audit.name,
            "bytes": len(audit_bytes),
            "sha256": hashlib.sha256(audit_bytes).hexdigest(),
        },
    }
    if marker != expected_marker or marker_bytes != _canonical_json_bytes(
        expected_marker
    ):
        raise CatalogError(
            "Task 434 publication marker or payload binding is not exact"
        )
    candidates = _parse_manifest_snapshot(manifest_bytes)
    try:
        audit = json.loads(audit_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise CatalogError("invalid Task 434 publication audit JSON") from error
    _validate_audit_snapshot(
        audit,
        audit_bytes,
        manifest_bytes,
        candidates,
        paths,
        render_contract,
        render_contract_sha256,
        require_frozen_catalog=require_frozen_catalog,
    )
    return marker, audit, render_contract, render_contract_sha256, candidates


def _verify_manifest_publication_locked(
    publication: _FrozenPublicationDirectory,
    *,
    require_frozen_catalog: bool,
) -> VerifiedManifestPublication:
    paths = publication.paths
    _assert_publication_directory(publication)
    try:
        marker_bytes = _read_regular_file(publication, paths.marker)
    except FileNotFoundError as error:
        raise CatalogError(
            "Task 434 manifest payloads are not published without a commit marker"
        ) from error
    try:
        manifest_bytes = _read_regular_file(publication, paths.manifest)
        audit_bytes = _read_regular_file(publication, paths.audit)
    except FileNotFoundError as error:
        raise CatalogError(
            "committed Task 434 publication is missing a bound payload"
        ) from error
    (
        marker,
        audit,
        render_contract,
        render_contract_sha256,
        candidates,
    ) = _verify_manifest_publication_bytes(
        paths,
        marker_bytes,
        manifest_bytes,
        audit_bytes,
        require_frozen_catalog=require_frozen_catalog,
    )
    return VerifiedManifestPublication(
        marker_path=paths.marker,
        manifest_path=paths.manifest,
        audit_path=paths.audit,
        marker_bytes=marker_bytes,
        manifest_bytes=manifest_bytes,
        audit_bytes=audit_bytes,
        marker=_freeze_json(marker),
        audit=_freeze_json(audit),
        render_contract=_freeze_json(render_contract),
        render_contract_sha256=render_contract_sha256,
        candidates=tuple(_freeze_json(candidate) for candidate in candidates),
    )


def verify_manifest_publication(
    output_path: Path,
    audit_path: Path,
    *,
    require_frozen_catalog: bool = True,
) -> VerifiedManifestPublication:
    """Return one immutable, fully validated publication snapshot.

    The production default requires the official catalog digest and exact
    reproduced census.  ``require_frozen_catalog=False`` exists only for small
    test fixtures; it still enforces every row, audit, publication, and current
    render-contract invariant and still rejects an empty self-signed bundle.
    """

    paths = _publication_paths(output_path, audit_path)
    with _open_publication_directory(paths) as publication:
        return _verify_manifest_publication_locked(
            publication, require_frozen_catalog=require_frozen_catalog
        )


def _create_or_verify_file(
    publication: _FrozenPublicationDirectory,
    destination: Path,
    content: bytes,
) -> None:
    """Create one immutable payload, or accept an exact interrupted-run copy."""

    _assert_publication_directory(publication)
    if _entry_exists(publication, destination):
        _verify_exact_file(publication, destination, content)
        return
    destination_name = _entry_name(publication, destination)
    descriptor = -1
    temporary_name = ""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    for _ in range(128):
        candidate = f".{destination.name}.{secrets.token_hex(16)}.tmp"
        try:
            descriptor = os.open(
                candidate,
                flags,
                0o600,
                dir_fd=publication.descriptor,
            )
        except FileExistsError:
            continue
        temporary_name = candidate
        break
    if descriptor < 0:
        raise CatalogError("Task 434 could not allocate a private temporary file")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        _assert_publication_directory(publication)
        try:
            os.link(
                temporary_name,
                destination_name,
                src_dir_fd=publication.descriptor,
                dst_dir_fd=publication.descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            # An identical concurrent publisher is safe.  Any conflicting file
            # remains untouched and fails closed in the exact-byte check.
            _verify_exact_file(publication, destination, content)
        else:
            _fsync_directory(publication)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary_name, dir_fd=publication.descriptor)
        except FileNotFoundError:
            pass
    _assert_publication_directory(publication)


def _commit_publication(
    publication: _FrozenPublicationDirectory,
    manifest_bytes: bytes,
    audit_bytes: bytes,
    marker_bytes: bytes,
) -> None:
    """Recover or publish two payloads using one atomic commit point.

    Payload files may be visible before commitment, but are explicitly
    uncommitted until ``marker_path`` exists and all three exact-byte checks
    pass.  A retry reuses only byte-identical orphan payloads, completes the
    missing files, and creates the marker last.  Conflicting content is never
    overwritten.  Concurrent identical publishers converge on the same three
    files through create-only hard links.
    """

    # A marker is the publication linearization point.  If it already exists,
    # the only valid state is a complete byte-identical committed publication.
    paths = publication.paths
    _assert_publication_directory(publication)
    if _entry_exists(publication, paths.marker):
        _verify_exact_file(publication, paths.marker, marker_bytes)
        try:
            _verify_exact_file(publication, paths.manifest, manifest_bytes)
            _verify_exact_file(publication, paths.audit, audit_bytes)
        except FileNotFoundError as error:
            raise CatalogError(
                "committed Task 434 publication is missing a bound payload"
            ) from error
        return

    # Validate every recoverable orphan before creating anything.  This avoids
    # adding a new payload when a known conflicting destination already exists.
    for destination, content in (
        (paths.manifest, manifest_bytes),
        (paths.audit, audit_bytes),
    ):
        if _entry_exists(publication, destination):
            _verify_exact_file(publication, destination, content)

    _create_or_verify_file(publication, paths.manifest, manifest_bytes)
    _create_or_verify_file(publication, paths.audit, audit_bytes)
    # This final create-only link is atomic.  Consumers must ignore payloads
    # unless the marker exists and its bound sizes/digests verify.
    _create_or_verify_file(publication, paths.marker, marker_bytes)

    _verify_exact_file(publication, paths.manifest, manifest_bytes)
    _verify_exact_file(publication, paths.audit, audit_bytes)
    _verify_exact_file(publication, paths.marker, marker_bytes)
    _assert_publication_directory(publication)


def build_manifest(
    catalog_path: Path,
    output_path: Path,
    audit_path: Path,
    *,
    expected_sha256: str | None = CATALOG_SHA256,
) -> dict[str, Any]:
    # Resolve and freeze every destination before scanning the catalog or
    # creating a payload.  All subsequent checks and writes use only these
    # canonical same-directory paths and the same O_NOFOLLOW directory FD.
    paths = _publication_paths(output_path, audit_path)
    with _open_publication_directory(paths) as publication:
        candidates, audit = catalog_candidates(
            catalog_path, expected_sha256=expected_sha256
        )
        _assert_publication_directory(publication)
        manifest_bytes = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in candidates
        ).encode("utf-8")
        render_contract = canonical_render_contract()
        render_contract_sha256 = _canonical_digest(render_contract)
        audit = {
            **audit,
            "manifest_rows": len(candidates),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "render_contract": render_contract,
            "render_contract_sha256": render_contract_sha256,
            "write_policy": WRITE_POLICY,
            "publication": {
                "protocol": PUBLICATION_PROTOCOL,
                "manifest_file": paths.manifest.name,
                "audit_file": paths.audit.name,
                "commit_marker_file": paths.marker.name,
                "state_rule": PUBLICATION_STATE_RULE,
            },
        }
        audit_bytes = (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        marker = {
            "schema_version": "2.0",
            "protocol": PUBLICATION_PROTOCOL,
            "state": "COMMITTED",
            "render_contract_sha256": render_contract_sha256,
            "manifest": {
                "file": paths.manifest.name,
                "bytes": len(manifest_bytes),
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            },
            "audit": {
                "file": paths.audit.name,
                "bytes": len(audit_bytes),
                "sha256": hashlib.sha256(audit_bytes).hexdigest(),
            },
        }
        marker_bytes = (json.dumps(marker, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        require_frozen_catalog = expected_sha256 == CATALOG_SHA256
        # The marker is a semantic commit point, not merely a hash envelope.
        # Run the exact consumer verifier over the in-memory bytes before the
        # first payload byte can become visible.  Post-commit descriptor
        # readback below then proves persistence did not change that snapshot.
        _verify_manifest_publication_bytes(
            paths,
            marker_bytes,
            manifest_bytes,
            audit_bytes,
            require_frozen_catalog=require_frozen_catalog,
        )
        _commit_publication(
            publication,
            manifest_bytes,
            audit_bytes,
            marker_bytes,
        )
        _verify_manifest_publication_locked(
            publication,
            require_frozen_catalog=require_frozen_catalog,
        )
    return audit
