"""Validate the full case census and expand its exact non-empty slice range."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from .config import (
    NUM_FRAMES,
    REGION_ORDER,
    SPLIT_ORDER,
    WINDOW_EDGE_MARGIN,
    WINDOW_STRIDE,
    Candidate,
)

EXPECTED_ARCHIVE_BYTES = 14_471_900_926
EXPECTED_CASES = 360
EXPECTED_ELIGIBLE_PLANES = 55_550
EXPECTED_TOTAL = 2_594
EXPECTED_REGION_CASES = {"brain": 180, "pelvis": 180}
EXPECTED_REGION_SLICES = {"brain": 34_518, "pelvis": 21_032}
EXPECTED_REGION_WINDOWS = {"brain": 1_713, "pelvis": 881}
EXPECTED_SPLITS = {"train": 2_080, "validation": 257, "test": 257}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_candidates(census_path: Path) -> tuple[list[Candidate], dict[str, object]]:
    census = json.loads(census_path.read_text(encoding="utf-8"))
    if int(census.get("archive_bytes", -1)) != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("archive byte count mismatch")
    if int(census.get("cases", -1)) != EXPECTED_CASES:
        raise ValueError("case count mismatch")
    if census.get("failures") != [] or int(census.get("geometry_mismatches", -1)) != 0:
        raise ValueError("census reports failures or geometry mismatches")
    if census.get("region_cases") != EXPECTED_REGION_CASES:
        raise ValueError("region case counts mismatch")
    if census.get("region_slices") != EXPECTED_REGION_SLICES:
        raise ValueError("region slice counts mismatch")
    if int(census.get("total_valid_slices", -1)) != EXPECTED_ELIGIBLE_PLANES:
        raise ValueError("eligible source plane count mismatch")
    rows = census.get("rows")
    if not isinstance(rows, list) or len(rows) != EXPECTED_CASES:
        raise ValueError("census rows must contain exactly 360 cases")
    seen_cases: set[str] = set()
    candidates: list[Candidate] = []
    for row in rows:
        case_id = str(row["case"])
        region = str(row["region"])
        split = str(row["split"])
        if case_id in seen_cases:
            raise ValueError("case appears more than once")
        seen_cases.add(case_id)
        if region not in REGION_ORDER or split not in SPLIT_ORDER:
            raise ValueError("invalid region or split")
        if row.get("geometry_equal") is not True:
            raise ValueError("case geometry is not equal")
        shape = [int(value) for value in row["shape"]]
        spacing = [float(value) for value in row["pixdim"]]
        if len(shape) != 3 or len(spacing) != 3 or min(shape) <= 0 or min(spacing) <= 0:
            raise ValueError("invalid case geometry")
        first = int(row["first_valid"])
        last = int(row["last_valid"])
        valid = int(row["valid_slices"])
        if first < 0 or last >= shape[2] or valid != last - first + 1:
            raise ValueError("valid slice range mismatch")
        base = f"Task1/{region}/{case_id}"
        first_window_start = first + WINDOW_EDGE_MARGIN
        last_window_start = last - WINDOW_EDGE_MARGIN - NUM_FRAMES + 1
        for window_start in range(
            first_window_start, last_window_start + 1, WINDOW_STRIDE
        ):
            candidates.append(
                Candidate(
                    split=split,
                    region=region,
                    case_id=case_id,
                    window_start=window_start,
                    shape_x=shape[0],
                    shape_y=shape[1],
                    shape_z=shape[2],
                    spacing_x=spacing[0],
                    spacing_y=spacing[1],
                    spacing_z=spacing[2],
                    mr_member=f"{base}/mr.nii.gz",
                    ct_member=f"{base}/ct.nii.gz",
                    mask_member=f"{base}/mask.nii.gz",
                )
            )
    candidates.sort(
        key=lambda row: (
            SPLIT_ORDER[row.split],
            REGION_ORDER[row.region],
            row.case_id,
            row.window_start,
        )
    )
    if len(candidates) != EXPECTED_TOTAL:
        raise ValueError("expanded slice count mismatch")
    split_counts = {
        split: sum(item.split == split for item in candidates) for split in SPLIT_ORDER
    }
    if split_counts != EXPECTED_SPLITS:
        raise ValueError(f"split counts mismatch: {split_counts}")
    region_counts = {
        region: sum(item.region == region for item in candidates)
        for region in REGION_ORDER
    }
    if region_counts != EXPECTED_REGION_WINDOWS:
        raise ValueError(f"region window counts mismatch: {region_counts}")
    summary = {
        "schema": "task612-census/1",
        "source_census_sha256": sha256_file(census_path),
        "archive_bytes": EXPECTED_ARCHIVE_BYTES,
        "cases": EXPECTED_CASES,
        "eligible_source_planes": EXPECTED_ELIGIBLE_PLANES,
        "total": len(candidates),
        "window_frames": NUM_FRAMES,
        "window_stride": WINDOW_STRIDE,
        "window_edge_margin": WINDOW_EDGE_MARGIN,
        "split_counts": split_counts,
        "region_counts": region_counts,
        "cross_split_cases": 0,
    }
    return candidates, summary


def write_manifest(candidates: Iterable[Candidate], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for item in candidates:
            handle.write(
                json.dumps(item.__dict__, sort_keys=True, separators=(",", ":")) + "\n"
            )


def load_manifest(path: Path) -> list[Candidate]:
    rows = [
        Candidate(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not rows:
        raise ValueError("candidate manifest is empty")
    keys = [(row.region, row.case_id, row.window_start) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("candidate manifest contains duplicate windows")
    expected = sorted(
        rows,
        key=lambda row: (
            SPLIT_ORDER[row.split],
            REGION_ORDER[row.region],
            row.case_id,
            row.window_start,
        ),
    )
    if rows != expected:
        raise ValueError("candidate manifest order is not canonical")
    case_splits: dict[str, str] = {}
    for row in rows:
        previous = case_splits.setdefault(row.case_id, row.split)
        if previous != row.split:
            raise ValueError("patient appears in multiple splits")
    return rows
