"""Frozen Gate-B/Full selections and Raw identity validation."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import (
    ABI_PRODUCT,
    EXPECTED_CANDIDATE_POOL_SHA256,
    EXPECTED_CENSUS_SHA256,
    EXPECTED_ELIGIBLE_CAPACITY,
    EXPECTED_PRIMARY,
    EXPECTED_RESERVE,
    FRAME_PERIOD_SECONDS,
    FRAMES,
    GLM_FILES_PER_FRAME,
    GLM_PRODUCT,
    LEGACY_GATE_B_CENSUS_SHA256,
    MAX_START_SLOT,
    PRIMARY_SPLIT_COUNTS,
    RESERVE_SPLIT_COUNTS,
    STRIDE_FRAMES,
    TASK_ID,
    TASK_NAME,
    VALIDATION_SAMPLES,
)

SHA256 = re.compile(r"^[0-9a-f]{64}$")
ETAG = re.compile(r"^[0-9a-f]{32}$")
SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_(\d{{9}})$")
GOES_START = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_goes_start(key: str) -> datetime:
    match = GOES_START.search(key)
    if match is None:
        raise ValueError(f"cannot parse GOES start time from {key}")
    year, day, hour, minute, second = map(int, match.groups())
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=day - 1, hours=hour, minutes=minute, seconds=second
    )


@dataclass(frozen=True)
class SourceObject:
    key: str
    size: int
    etag: str
    sha256: str


@dataclass(frozen=True)
class Candidate:
    sample_id: str
    ordinal: int
    source_candidate_id: str
    source_candidate_ordinal: int
    initial_role: str
    role: str
    split: str
    source_day: str
    start_slot: int
    start_utc: str
    end_utc_exclusive: str
    illumination_proxy: str
    tile_index: int
    strata: tuple[str, ...]
    selection_reason: str
    viewing_cues: tuple[str, ...]
    abi_keys: tuple[str, ...]
    glm_keys: tuple[str, ...]


@dataclass(frozen=True)
class Selection:
    path: Path
    sha256: str
    scope: str
    content_qc_report_sha256: str | None
    source_inventory_sha256: str
    objects: Mapping[str, SourceObject]
    samples: tuple[Candidate, ...]
    reserve_samples: tuple[Candidate, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_candidate(
    row: dict[str, Any],
    objects: Mapping[str, SourceObject],
    *,
    expected_role: str,
) -> Candidate:
    match = SAMPLE_ID.fullmatch(str(row.get("sample_id", "")))
    _require(match is not None, "invalid canonical Task_477 sample_id")
    ordinal = int(match.group(1))
    source_candidate_ordinal = int(row.get("source_candidate_ordinal", ordinal))
    source_candidate_id = str(
        row.get(
            "source_candidate_id",
            f"{TASK_ID}_{TASK_NAME}_candidate_{source_candidate_ordinal:09d}",
        )
    )
    _require(
        source_candidate_id
        == f"{TASK_ID}_{TASK_NAME}_candidate_{source_candidate_ordinal:09d}",
        "invalid source candidate identity",
    )
    initial_role = str(row.get("initial_role", expected_role))
    _require(
        initial_role in {"primary", "reserve", "slack"},
        "invalid source candidate initial role",
    )
    _require(row.get("role") == expected_role, f"candidate must be {expected_role}")
    _require(row.get("split") in {"train", "val", "test"}, "invalid split")
    _require(
        row.get("illumination_proxy") in {"day", "night", "transition"}, "invalid proxy"
    )
    start = datetime.fromisoformat(str(row["start_utc"]).replace("Z", "+00:00"))
    end = datetime.fromisoformat(str(row["end_utc_exclusive"]).replace("Z", "+00:00"))
    _require(
        end - start == timedelta(seconds=FRAMES * FRAME_PERIOD_SECONDS),
        f"candidate must span exactly {FRAMES * FRAME_PERIOD_SECONDS} seconds",
    )
    _require(
        start.date() == (end - timedelta(microseconds=1)).date(),
        "candidate crosses UTC day",
    )
    _require(row["source_day"] == start.date().isoformat(), "source_day mismatch")
    start_slot = int(row["start_slot"])
    _require(
        start_slot % STRIDE_FRAMES == 0 and 0 <= start_slot <= MAX_START_SLOT,
        "stride or slot mismatch",
    )
    _require(
        start.second == 0
        and start.microsecond == 0
        and start.minute % 5 == 0
        and start_slot == (start.hour * 60 + start.minute) // 5,
        "start_slot and source time mismatch",
    )
    tile_index = int(row["tile_index"])
    _require(
        tile_index == source_candidate_ordinal % 4,
        "target-independent source-candidate tile rule mismatch",
    )
    abi_keys = tuple(row["abi_keys"])
    glm_keys = tuple(row["glm_keys"])
    _require(
        len(abi_keys) == FRAMES,
        f"candidate must bind {FRAMES} ABI objects",
    )
    _require(
        len(glm_keys) == FRAMES * GLM_FILES_PER_FRAME,
        f"candidate must bind {FRAMES * GLM_FILES_PER_FRAME} GLM objects",
    )
    _require(
        len(set(abi_keys + glm_keys))
        == FRAMES * (1 + GLM_FILES_PER_FRAME),
        "candidate source keys are not unique",
    )
    for index, key in enumerate(abi_keys):
        _require(key.startswith(f"{ABI_PRODUCT}/"), "ABI product mismatch")
        _require("-M6C13_G16_" in key, "ABI mode/band/platform key mismatch")
        stamp = parse_goes_start(key)
        slot = stamp.replace(second=0, microsecond=0) - timedelta(
            minutes=stamp.minute % 5
        )
        _require(
            slot == start + timedelta(minutes=5 * index), "ABI nominal slot mismatch"
        )
        _require(key in objects, "ABI key absent from frozen object inventory")
    for index, key in enumerate(glm_keys):
        _require(key.startswith(f"{GLM_PRODUCT}/"), "GLM product mismatch")
        _require(
            parse_goes_start(key) == start + timedelta(seconds=20 * index),
            "GLM sequence mismatch",
        )
        _require(key in objects, "GLM key absent from frozen object inventory")
    strata = tuple(row["strata"])
    cues = tuple(row["viewing_cues"])
    _require(strata and 1 <= len(cues) <= 3, "selection strata/cues missing")
    return Candidate(
        sample_id=row["sample_id"],
        ordinal=ordinal,
        source_candidate_id=source_candidate_id,
        source_candidate_ordinal=source_candidate_ordinal,
        initial_role=initial_role,
        role=row["role"],
        split=row["split"],
        source_day=row["source_day"],
        start_slot=start_slot,
        start_utc=row["start_utc"],
        end_utc_exclusive=row["end_utc_exclusive"],
        illumination_proxy=row["illumination_proxy"],
        tile_index=tile_index,
        strata=strata,
        selection_reason=row["selection_reason"],
        viewing_cues=cues,
        abi_keys=abi_keys,
        glm_keys=glm_keys,
    )


def load_selection(path: str | Path) -> Selection:
    selection_path = Path(path)
    payload = selection_path.read_bytes()
    document = json.loads(
        gzip.decompress(payload) if selection_path.suffix == ".gz" else payload
    )
    schema = document.get("schema")
    _require(
        schema in {
            "task477-gate-b-selection/2",
            "task477-gate-b-selection/3",
            "task477-full-selection/1",
            "task477-full-selection/2",
            "task477-full-selection/3",
        },
        "selection schema mismatch",
    )
    scope = (
        "validation"
        if schema in {"task477-gate-b-selection/2", "task477-gate-b-selection/3"}
        else "full"
    )
    _require(
        document.get("task") == {"id": TASK_ID, "name": TASK_NAME},
        "selection task mismatch",
    )
    census = document.get("census", {})
    _require(
        census.get("eligible_capacity") == EXPECTED_ELIGIBLE_CAPACITY,
        "eligible capacity drift",
    )
    _require(census.get("primary") == EXPECTED_PRIMARY, "primary count drift")
    _require(census.get("reserve") == EXPECTED_RESERVE, "reserve count drift")
    expected_census = (
        LEGACY_GATE_B_CENSUS_SHA256
        if schema in {"task477-gate-b-selection/2", "task477-full-selection/1"}
        else EXPECTED_CENSUS_SHA256
    )
    _require(census.get("sample_census_sha256") == expected_census, "frozen census digest drift")
    if schema in {
        "task477-gate-b-selection/3",
        "task477-full-selection/2",
        "task477-full-selection/3",
    }:
        _require(
            census.get("candidate_pool_sha256")
            == EXPECTED_CANDIDATE_POOL_SHA256,
            "candidate-pool digest drift",
        )
    _require(
        document.get("source")
        == {"bucket": "noaa-goes16", "access": "public unsigned S3"},
        "source access contract mismatch",
    )
    object_rows = document.get("objects", [])
    _require(
        [str(row.get("key", "")) for row in object_rows]
        == sorted(str(row.get("key", "")) for row in object_rows),
        "source object inventory order drift",
    )
    objects: dict[str, SourceObject] = {}
    for row in object_rows:
        key = str(row["key"])
        _require(
            key not in objects
            and not key.startswith(("/", "\\"))
            and ".." not in Path(key).parts,
            "unsafe or duplicate Raw key",
        )
        _require(int(row["size"]) > 0, "Raw object size must be positive")
        _require(ETAG.fullmatch(str(row["etag"])) is not None, "invalid Raw ETag")
        _require(
            SHA256.fullmatch(str(row["sha256"])) is not None, "invalid Raw SHA-256"
        )
        objects[key] = SourceObject(
            key, int(row["size"]), str(row["etag"]), str(row["sha256"])
        )
    canonical_objects = [
        {"key": item.key, "size": item.size, "etag": item.etag, "sha256": item.sha256}
        for item in sorted(objects.values(), key=lambda item: item.key)
    ]
    inventory_sha = sha256_bytes(canonical_bytes(canonical_objects))
    _require(
        inventory_sha == document.get("source_inventory_sha256"),
        "source inventory digest mismatch",
    )
    _require(document.get("object_count") == len(objects), "object count drift")
    _require(
        document.get("total_bytes") == sum(item.size for item in objects.values()),
        "source byte count drift",
    )
    candidates = tuple(
        _validate_candidate(row, objects, expected_role="primary")
        for row in document.get("samples", [])
    )
    reserve_candidates = tuple(
        _validate_candidate(row, objects, expected_role="reserve")
        for row in document.get("reserve_samples", [])
    )
    _require(
        tuple(sorted(item.ordinal for item in candidates))
        == tuple(item.ordinal for item in candidates),
        "selection order is not ascending canonical ordinal",
    )
    _require(
        len({item.sample_id for item in candidates}) == len(candidates),
        "duplicate selection sample",
    )
    _require(
        not (
            {item.sample_id for item in candidates}
            & {item.sample_id for item in reserve_candidates}
        ),
        "primary and reserve selections overlap",
    )
    _require(
        "no GLM value" in str(document.get("selection_policy", "")),
        "selection policy is not explicitly target-blind",
    )
    if scope == "validation":
        if schema == "task477-gate-b-selection/3":
            provenance = document.get("gate_b_provenance", {})
            _require(
                SHA256.fullmatch(str(provenance.get("full_selection_sha256", "")))
                is not None,
                "invalid parent Full selection digest",
            )
            _require(
                SHA256.fullmatch(
                    str(provenance.get("content_qc_report_sha256", ""))
                )
                is not None,
                "invalid parent content-QC digest",
            )
            _require(
                provenance.get("selected_full_ordinals")
                == [0, 2666, 5334, 7999, 8000, 8999, 9001, 9998],
                "Gate B Full-ordinal rule drift",
            )
            _require(
                provenance.get("target_activity_inspected") is False,
                "Gate B derivation inspected target activity",
            )
        _require(
            len(candidates) == VALIDATION_SAMPLES,
            "Gate B selection must contain exactly eight samples",
        )
        _require(
            document.get("sample_count") == VALIDATION_SAMPLES,
            "Gate B sample count drift",
        )
        _require(not reserve_candidates, "Gate B selection cannot contain reserves")
        _require(
            {item.split for item in candidates} == {"train", "val", "test"},
            "selection misses a split",
        )
        _require(
            {item.illumination_proxy for item in candidates}
            == {"day", "night", "transition"},
            "selection misses illumination proxy coverage",
        )
        _require(
            {item.tile_index for item in candidates} == {0, 1, 2, 3},
            "selection misses a deterministic spatial tile",
        )
    else:
        _require(
            tuple(item.ordinal for item in candidates)
            == tuple(range(EXPECTED_PRIMARY)),
            "Full primary ordinals must be exactly 0..9999",
        )
        _require(
            tuple(item.ordinal for item in reserve_candidates)
            == tuple(range(EXPECTED_PRIMARY, EXPECTED_PRIMARY + EXPECTED_RESERVE)),
            "Full reserve ordinals must be exactly 10000..10599",
        )
        _require(
            len(
                {
                    item.source_candidate_ordinal
                    for item in candidates + reserve_candidates
                }
            )
            == EXPECTED_PRIMARY + EXPECTED_RESERVE,
            "Full source candidate is reused",
        )
        primary_counts = {
            split: sum(item.split == split for item in candidates)
            for split in ("train", "val", "test")
        }
        reserve_counts = {
            split: sum(item.split == split for item in reserve_candidates)
            for split in ("train", "val", "test")
        }
        _require(
            primary_counts == PRIMARY_SPLIT_COUNTS,
            "Full primary split counts drift",
        )
        _require(
            reserve_counts == RESERVE_SPLIT_COUNTS,
            "Full reserve split counts drift",
        )
        expected_primary_splits = tuple(
            split for split, count in PRIMARY_SPLIT_COUNTS.items() for _ in range(count)
        )
        expected_reserve_splits = tuple(
            split for split, count in RESERVE_SPLIT_COUNTS.items() for _ in range(count)
        )
        _require(
            tuple(item.split for item in candidates) == expected_primary_splits,
            "Full primary split order drift",
        )
        _require(
            tuple(item.split for item in reserve_candidates) == expected_reserve_splits,
            "Full reserve split order drift",
        )
        split_days = {
            split: {
                item.source_day
                for item in candidates + reserve_candidates
                if item.split == split
            }
            for split in ("train", "val", "test")
        }
        _require(
            not split_days["train"] & split_days["val"]
            and not split_days["train"] & split_days["test"]
            and not split_days["val"] & split_days["test"],
            "UTC source day crosses splits",
        )
        _require(
            len(
                {
                    (item.source_day, item.start_slot)
                    for item in candidates + reserve_candidates
                }
            )
            == EXPECTED_PRIMARY + EXPECTED_RESERVE,
            "duplicate Full source window",
        )
        _require(
            document.get("sample_count") == EXPECTED_PRIMARY, "Full sample count drift"
        )
        _require(
            document.get("reserve_count") == EXPECTED_RESERVE,
            "Full reserve count drift",
        )
        qc = document.get("content_qc", {})
        expected_qc_schema = {
            "task477-full-selection/1": "task477-source-content-qc/1",
            "task477-full-selection/2": "task477-source-content-qc/2",
            "task477-full-selection/3": "task477-source-content-qc/3",
        }[schema]
        _require(qc.get("schema") == expected_qc_schema, "Full content-QC schema mismatch")
        _require(qc.get("result") == "PASS", "Full content-QC is not PASS")
        _require(
            qc.get("target_activity_inspected") is False,
            "Full content-QC inspected target activity",
        )
        if schema == "task477-full-selection/3":
            _require(
                qc.get("selection_policy_changed_after_qc") is False,
                "Full selection policy changed after content-QC",
            )
            _require(
                qc.get("selection_membership_is_input_quality_derived") is True,
                "Full membership is not explicitly input-quality-derived",
            )
        else:
            _require(
                qc.get("selection_changed_after_qc") is False,
                "Full membership changed after content-QC",
            )
        if schema == "task477-full-selection/1":
            _require(
                qc.get("primary_windows_pass") == EXPECTED_PRIMARY,
                "Full primary content-QC count drift",
            )
            _require(
                qc.get("reserve_windows_pass") == EXPECTED_RESERVE,
                "Full reserve content-QC count drift",
            )
            _require(
                qc.get("rejected_windows") == 0,
                "Full content-QC contains rejected windows",
            )
            _require(
                qc.get("object_count") == len(objects),
                "Full content-QC object count drift",
            )
        else:
            _require(
                qc.get("selection_policy_predeclared") is True,
                "Full source-quality selection was not predeclared",
            )
            _require(
                qc.get("selected_primary_windows_pass") == EXPECTED_PRIMARY,
                "Full selected primary content-QC count drift",
            )
            _require(
                qc.get("selected_reserve_windows_pass") == EXPECTED_RESERVE,
                "Full selected reserve content-QC count drift",
            )
            _require(
                int(qc.get("excluded_candidate_count", -1)) >= 0,
                "Full exclusion count is invalid",
            )
            _require(
                SHA256.fullmatch(str(qc.get("exclusions_sha256", ""))) is not None,
                "invalid Full exclusion-record digest",
            )
        _require(
            SHA256.fullmatch(str(qc.get("report_sha256", ""))) is not None,
            "invalid Full content-QC report digest",
        )
    referenced = {
        key
        for item in candidates + reserve_candidates
        for key in item.abi_keys + item.glm_keys
    }
    _require(
        referenced == set(objects),
        "selection object inventory has missing or extra keys",
    )
    return Selection(
        path=selection_path,
        sha256=sha256_bytes(payload),
        scope=scope,
        content_qc_report_sha256=(
            document.get("content_qc", {}).get("report_sha256")
            if scope == "full"
            else None
        ),
        source_inventory_sha256=inventory_sha,
        objects=MappingProxyType(objects),
        samples=candidates,
        reserve_samples=reserve_candidates,
    )


def verify_local_raw(
    selection: Selection,
    raw_root: str | Path,
    candidates: tuple[Candidate, ...] | None = None,
) -> dict[str, Any]:
    root = Path(raw_root).resolve()
    selected = selection.samples if candidates is None else candidates
    required_keys = {key for item in selected for key in item.abi_keys + item.glm_keys}
    total = 0
    for key in sorted(required_keys):
        item = selection.objects[key]
        path = (root / Path(item.key)).resolve()
        _require(path.is_relative_to(root), f"Raw path escapes root: {item.key}")
        _require(path.is_file(), f"missing Raw object: {item.key}")
        _require(path.stat().st_size == item.size, f"Raw size mismatch: {item.key}")
        _require(sha256_file(path) == item.sha256, f"Raw SHA-256 mismatch: {item.key}")
        total += item.size
    return {
        "object_count": len(required_keys),
        "total_bytes": total,
        "source_inventory_sha256": selection.source_inventory_sha256,
        "all_sha256_verified": True,
    }
