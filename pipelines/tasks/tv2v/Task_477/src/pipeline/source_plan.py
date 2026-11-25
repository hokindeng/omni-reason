"""Validation for the pre-download Task_477 candidate-pool source plan."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    ABI_PRODUCT,
    ELIGIBLE_SPLIT_COUNTS,
    EXPECTED_CANDIDATE_POOL_SHA256,
    EXPECTED_ELIGIBLE_CAPACITY,
    EXPECTED_POOL_RAW_BYTES,
    EXPECTED_POOL_RAW_OBJECTS,
    EXPECTED_PRIMARY,
    EXPECTED_RESERVE,
    FRAME_PERIOD_SECONDS,
    FRAMES,
    GLM_FILES_PER_FRAME,
    GLM_PRODUCT,
    MAX_START_SLOT,
    STRIDE_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from .selection import ETAG, canonical_bytes, parse_goes_start


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def local_raw_path(raw_root: Path, key: str) -> Path:
    """Map one S3 key below Raw without resolving a concurrently created leaf."""

    relative = PurePosixPath(key)
    require(not relative.is_absolute(), f"Raw key must be relative: {key}")
    require("\\" not in key, f"Raw key must use POSIX separators: {key}")
    require(
        bool(relative.parts)
        and all(part not in {"", ".", ".."} for part in relative.parts),
        f"Raw key contains an unsafe component: {key}",
    )
    root = raw_root.resolve()
    destination = root.joinpath(*relative.parts)
    root_text = os.path.normcase(os.path.abspath(root))
    destination_text = os.path.normcase(os.path.abspath(destination))
    require(
        os.path.commonpath((root_text, destination_text)) == root_text,
        f"Raw path escapes root: {key}",
    )
    for parent in destination.parents:
        if parent == root:
            break
        if parent.exists() and parent.is_symlink():
            raise ValueError(f"Raw path traverses a symlink: {key}")
    return destination


def _validate_candidate(row: dict[str, Any], objects: set[str]) -> None:
    ordinal = int(row.get("candidate_ordinal", -1))
    require(
        row.get("candidate_id")
        == f"{TASK_ID}_{TASK_NAME}_candidate_{ordinal:09d}",
        "candidate identity mismatch",
    )
    require(row.get("initial_role") in {"primary", "reserve", "slack"}, "invalid initial role")
    require(row.get("split") in ELIGIBLE_SPLIT_COUNTS, "invalid candidate split")
    start = datetime.fromisoformat(str(row["start_utc"]).replace("Z", "+00:00"))
    end = datetime.fromisoformat(
        str(row["end_utc_exclusive"]).replace("Z", "+00:00")
    )
    require(
        end - start == timedelta(seconds=FRAMES * FRAME_PERIOD_SECONDS),
        "candidate duration mismatch",
    )
    require(start.date() == (end - timedelta(microseconds=1)).date(), "candidate crosses UTC day")
    require(row.get("source_day") == start.date().isoformat(), "candidate source day mismatch")
    start_slot = int(row["start_slot"])
    require(
        start_slot % STRIDE_FRAMES == 0 and 0 <= start_slot <= MAX_START_SLOT,
        "candidate stride mismatch",
    )
    require(
        start_slot == (start.hour * 60 + start.minute) // 5,
        "candidate start slot mismatch",
    )
    tile = int(row["tile_index"])
    require(tile == ordinal % 4, "candidate tile is not ordinal modulo four")
    abi_keys = tuple(row["abi_keys"])
    glm_keys = tuple(row["glm_keys"])
    require(len(abi_keys) == FRAMES, "candidate ABI count mismatch")
    require(
        len(glm_keys) == FRAMES * GLM_FILES_PER_FRAME,
        "candidate GLM count mismatch",
    )
    require(
        len(set(abi_keys + glm_keys)) == FRAMES * (1 + GLM_FILES_PER_FRAME),
        "candidate source keys duplicate",
    )
    for index, key in enumerate(abi_keys):
        require(key.startswith(f"{ABI_PRODUCT}/") and "-M6C13_G16_" in key, "candidate ABI identity mismatch")
        stamp = parse_goes_start(key)
        slot = stamp.replace(second=0, microsecond=0) - timedelta(minutes=stamp.minute % 5)
        require(slot == start + timedelta(minutes=5 * index), "candidate ABI slot mismatch")
        require(key in objects, "candidate ABI absent from inventory")
    for index, key in enumerate(glm_keys):
        require(key.startswith(f"{GLM_PRODUCT}/") and "_G16_" in key, "candidate GLM identity mismatch")
        require(parse_goes_start(key) == start + timedelta(seconds=20 * index), "candidate GLM slot mismatch")
        require(key in objects, "candidate GLM absent from inventory")


def validate_source_plan(document: dict[str, Any]) -> dict[str, int]:
    require(
        document.get("schema") == "task477-full-source-pool/2",
        "source plan schema mismatch",
    )
    require(
        document.get("task") == {"id": TASK_ID, "name": TASK_NAME},
        "source plan task mismatch",
    )
    require(
        document.get("source")
        == {"bucket": "noaa-goes16", "access": "public unsigned S3"},
        "source plan access mismatch",
    )
    census = document.get("census", {})
    require(census.get("eligible_capacity") == EXPECTED_ELIGIBLE_CAPACITY, "source plan capacity drift")
    require(census.get("primary") == EXPECTED_PRIMARY, "source plan primary drift")
    require(census.get("reserve") == EXPECTED_RESERVE, "source plan reserve drift")
    require(census.get("candidate_pool_sha256") == EXPECTED_CANDIDATE_POOL_SHA256, "candidate-pool digest drift")
    policy = str(document.get("selection_policy", ""))
    require("no GLM value" in policy and "input/source quality" in policy, "source plan is not target-blind")
    rows = document.get("objects", [])
    keys = [str(row.get("key", "")) for row in rows]
    require(keys == sorted(keys) and len(keys) == len(set(keys)), "source object order/uniqueness drift")
    require(len(rows) == EXPECTED_POOL_RAW_OBJECTS, "source pool object count drift")
    require(document.get("object_count") == len(rows), "source plan declared object count drift")
    require(all(int(row.get("size", 0)) > 0 for row in rows), "source plan has invalid object size")
    require(all(ETAG.fullmatch(str(row.get("etag", ""))) for row in rows), "source plan has invalid ETag")
    total_bytes = sum(int(row["size"]) for row in rows)
    require(total_bytes == EXPECTED_POOL_RAW_BYTES, "source pool byte count drift")
    require(document.get("total_bytes") == total_bytes, "source plan declared bytes drift")
    require(
        document.get("listing_inventory_sha256")
        == hashlib.sha256(canonical_bytes(rows)).hexdigest(),
        "source plan listing inventory digest drift",
    )
    candidates = document.get("candidates", [])
    require(len(candidates) == EXPECTED_ELIGIBLE_CAPACITY, "candidate row count drift")
    require(document.get("candidate_count") == len(candidates), "declared candidate count drift")
    require(
        [int(row.get("candidate_ordinal", -1)) for row in candidates]
        == list(range(EXPECTED_ELIGIBLE_CAPACITY)),
        "candidate ordinals are not continuous",
    )
    object_keys = set(keys)
    for candidate in candidates:
        _validate_candidate(candidate, object_keys)
    require(
        {
            split: sum(row["split"] == split for row in candidates)
            for split in ELIGIBLE_SPLIT_COUNTS
        }
        == ELIGIBLE_SPLIT_COUNTS,
        "eligible split counts drift",
    )
    split_days = {
        split: {row["source_day"] for row in candidates if row["split"] == split}
        for split in ELIGIBLE_SPLIT_COUNTS
    }
    require(
        not split_days["train"] & split_days["val"]
        and not split_days["train"] & split_days["test"]
        and not split_days["val"] & split_days["test"],
        "source plan UTC day crosses splits",
    )
    require(
        len({(row["source_day"], int(row["start_slot"])) for row in candidates})
        == EXPECTED_ELIGIBLE_CAPACITY,
        "source plan has duplicate windows",
    )
    referenced = {
        key
        for candidate in candidates
        for key in candidate["abi_keys"] + candidate["glm_keys"]
    }
    require(referenced == object_keys, "source plan inventory has missing or extra objects")
    return {
        "candidate_count": len(candidates),
        "object_count": len(rows),
        "total_bytes": total_bytes,
    }
