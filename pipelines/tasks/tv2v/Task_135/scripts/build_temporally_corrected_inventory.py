#!/usr/bin/env python3
"""Bind determinate Task 135 temporal offsets into a new candidate inventory."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

BASE_INVENTORY_SCHEMA = "task-135-two-source-inventory/1"
OUTPUT_INVENTORY_SCHEMA = "task-135-two-source-inventory/2"
TEMPORAL_SCHEMA = "task-135-temporal-candidate-measurements/1"
_FRAME_NAME = re.compile(r"^(?P<number>\d+)(?P<suffix>\.[A-Za-z0-9]+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--temporal", required=True, type=Path)
    parser.add_argument("--sdsd-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return value


def _shift_member(member: object, shift: int) -> str:
    if not isinstance(member, str) or not member:
        raise ValueError("frame member must be a non-empty string")
    path = PurePosixPath(member)
    match = _FRAME_NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"invalid numeric frame member: {member}")
    number = int(match.group("number")) + shift
    if number < 0:
        raise ValueError(f"temporal correction creates a negative frame: {member}")
    width = len(match.group("number"))
    return (
        path.parent / f"{number:0{width}d}{match.group('suffix')}"
    ).as_posix()


def _sdsd_member_exists(root: Path, member: str) -> bool:
    pure = PurePosixPath(member)
    if not pure.parts or pure.parts[0] != "SDSD":
        raise ValueError(f"unexpected SDSD member: {member}")
    relative = PurePosixPath(*pure.parts[1:])
    paths = [root / relative]
    if len(relative.parts) >= 2 and relative.parts[1] == "input":
        paths.append(
            root / relative.parts[0] / "LQ" / PurePosixPath(*relative.parts[2:])
        )
    return sum(path.is_file() for path in paths) == 1


def _candidate_exists(root: Path, row: dict[str, object], delta: int) -> bool:
    for role in ("input", "target"):
        first = str(row[f"first_{role}_frame_name"])
        for frame_offset in range(60):
            member = _shift_member(first, delta + frame_offset)
            if not _sdsd_member_exists(root, member):
                return False
    return True


def _apply_rewindow_delta(row: dict[str, object], delta: int) -> None:
    temporal = row["temporal_correction"]
    if not isinstance(temporal, dict):
        raise AssertionError("constructed temporal correction is missing")
    base_stable_key = str(row["stable_key"])
    base_input_start = int(row["input_start_frame"])
    base_input_end = int(row["input_end_frame"])
    base_corrected_target_start = int(row["target_start_frame"])
    base_corrected_target_end = int(row["target_end_frame"])
    base_publisher_start = int(temporal["publisher_target_start_frame"])
    base_publisher_end = int(temporal["publisher_target_end_frame"])
    row.update(
        {
            "input_start_frame": base_input_start + delta,
            "input_end_frame": base_input_end + delta,
            "target_start_frame": base_corrected_target_start + delta,
            "target_end_frame": base_corrected_target_end + delta,
            "first_input_frame_name": _shift_member(
                row["first_input_frame_name"], delta
            ),
            "last_input_frame_name": _shift_member(
                row["last_input_frame_name"], delta
            ),
            "first_target_frame_name": _shift_member(
                row["first_target_frame_name"], delta
            ),
            "last_target_frame_name": _shift_member(
                row["last_target_frame_name"], delta
            ),
        }
    )
    row["stable_key"] = (
        base_stable_key.rsplit("/start-", 1)[0]
        + f"/start-{base_input_start + delta:06d}"
    )
    temporal.update(
        {
            "base_candidate_stable_key": base_stable_key,
            "rewindow_delta_frames": delta,
            "base_inventory_input_start_frame": base_input_start,
            "base_inventory_input_end_frame": base_input_end,
            "base_inventory_target_start_frame": base_publisher_start,
            "base_inventory_target_end_frame": base_publisher_end,
            "publisher_target_start_frame": base_publisher_start + delta,
            "publisher_target_end_frame": base_publisher_end + delta,
            "publisher_first_target_frame_name": _shift_member(
                temporal["publisher_first_target_frame_name"], delta
            ),
            "publisher_last_target_frame_name": _shift_member(
                temporal["publisher_last_target_frame_name"], delta
            ),
        }
    )


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(f"refusing to overwrite different output: {path}")
        return
    path.write_text(serialized, encoding="utf-8")


def main() -> int:
    args = parse_args()
    inventory = _load_object(args.inventory)
    temporal = _load_object(args.temporal)
    if inventory.get("schema_version") != BASE_INVENTORY_SCHEMA:
        raise ValueError("unsupported base inventory schema")
    if temporal.get("schema_version") != TEMPORAL_SCHEMA:
        raise ValueError("unsupported temporal measurement schema")
    candidates = inventory.get("candidates")
    measurements = temporal.get("measurements")
    if not isinstance(candidates, list) or not isinstance(measurements, list):
        raise ValueError("inventory or temporal measurements are missing")
    temporal_by_key: dict[str, dict[str, object]] = {}
    for row in measurements:
        if not isinstance(row, dict) or not isinstance(row.get("candidate_key"), str):
            raise ValueError("invalid temporal measurement")
        key = str(row["candidate_key"])
        if key in temporal_by_key:
            raise ValueError(f"duplicate temporal measurement: {key}")
        temporal_by_key[key] = row
    candidate_keys = {
        str(row.get("stable_key")) for row in candidates if isinstance(row, dict)
    }
    if set(temporal_by_key) != candidate_keys:
        raise ValueError("inventory and temporal candidate coverage differ")

    corrected: list[dict[str, object]] = []
    offset_counts: dict[str, int] = {}
    indeterminate_count = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("inventory candidate must be an object")
        key = str(candidate["stable_key"])
        measurement = temporal_by_key[key]
        if measurement.get("error_codes"):
            raise ValueError(f"{key}: temporal measurement contains errors")
        indeterminate = measurement.get("temporal_alignment_indeterminate")
        best_offset = measurement.get("best_offset_frames")
        if not isinstance(indeterminate, bool):
            raise ValueError(f"{key}: invalid temporal indeterminate flag")
        if best_offset is not None and (
            isinstance(best_offset, bool) or not isinstance(best_offset, int)
        ):
            raise ValueError(f"{key}: invalid temporal offset")
        if best_offset is not None and not -3 <= best_offset <= 3:
            raise ValueError(f"{key}: temporal offset is outside the frozen radius")
        applied_offset = 0 if indeterminate or best_offset is None else best_offset
        indeterminate_count += indeterminate
        offset_key = str(applied_offset)
        offset_counts[offset_key] = offset_counts.get(offset_key, 0) + 1
        row = dict(candidate)
        target_start = int(candidate["target_start_frame"])
        target_end = int(candidate["target_end_frame"])
        row.update(
            {
                "target_start_frame": target_start + applied_offset,
                "target_end_frame": target_end + applied_offset,
                "first_target_frame_name": _shift_member(
                    candidate["first_target_frame_name"], applied_offset
                ),
                "last_target_frame_name": _shift_member(
                    candidate["last_target_frame_name"], applied_offset
                ),
                "temporal_correction": {
                    "applied_target_offset_frames": applied_offset,
                    "measurement_best_offset_frames": best_offset,
                    "measurement_indeterminate": indeterminate,
                    "publisher_target_start_frame": target_start,
                    "publisher_target_end_frame": target_end,
                    "publisher_first_target_frame_name": candidate[
                        "first_target_frame_name"
                    ],
                    "publisher_last_target_frame_name": candidate[
                        "last_target_frame_name"
                    ],
                },
            }
        )
        corrected.append(row)

    rewindowed_count = 0
    boundary_overlap_count = 0
    source_bounds_verified = all(
        row["temporal_correction"]["applied_target_offset_frames"] == 0
        for row in corrected
    )
    if args.sdsd_root is not None:
        if not args.sdsd_root.is_dir():
            raise ValueError("--sdsd-root must be an existing directory")
        if any(row.get("dataset") != "SDSD" for row in corrected):
            raise ValueError("--sdsd-root can only verify an SDSD inventory")
        grouped: dict[str, list[dict[str, object]]] = collections.defaultdict(list)
        for row in corrected:
            grouped[str(row["stable_key"]).rsplit("/start-", 1)[0]].append(row)
        for rows in grouped.values():
            common = [
                delta
                for delta in range(-3, 4)
                if all(_candidate_exists(args.sdsd_root, row, delta) for row in rows)
            ]
            if common:
                chosen = min(common, key=lambda value: (abs(value), value))
                deltas = [chosen] * len(rows)
            else:
                deltas = []
                boundary_overlap_count += len(rows)
                for row in rows:
                    valid = [
                        delta
                        for delta in range(-3, 4)
                        if _candidate_exists(args.sdsd_root, row, delta)
                    ]
                    if not valid:
                        raise ValueError(
                            f"{row['stable_key']}: no source-valid boundary repair"
                        )
                    deltas.append(min(valid, key=lambda value: (abs(value), value)))
            for row, delta in zip(rows, deltas):
                _apply_rewindow_delta(row, delta)
                rewindowed_count += delta != 0
                if not _candidate_exists(args.sdsd_root, row, 0):
                    raise AssertionError(
                        "rewindowed candidate still has missing members"
                    )
        source_bounds_verified = True
    else:
        for row in corrected:
            _apply_rewindow_delta(row, 0)

    stable_keys = [str(row["stable_key"]) for row in corrected]
    if len(stable_keys) != len(set(stable_keys)):
        raise ValueError("temporal correction creates duplicate stable keys")

    output = dict(inventory)
    output.update(
        {
            "schema_version": OUTPUT_INVENTORY_SCHEMA,
            "base_inventory": {
                "file": args.inventory.name,
                "sha256": _sha256(args.inventory),
                "schema_version": BASE_INVENTORY_SCHEMA,
            },
            "temporal_measurements": {
                "file": args.temporal.name,
                "sha256": _sha256(args.temporal),
                "schema_version": TEMPORAL_SCHEMA,
            },
            "temporal_correction_complete": True,
            "temporal_correction_source_bounds_verified": source_bounds_verified,
            "temporal_indeterminate_candidate_count": indeterminate_count,
            "rewindowed_candidate_count": rewindowed_count,
            "boundary_overlap_repair_candidate_count": boundary_overlap_count,
            "applied_target_offset_counts": dict(
                sorted(offset_counts.items(), key=lambda item: int(item[0]))
            ),
            "candidates": corrected,
        }
    )
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "output": args.output.name,
                "candidate_count": len(corrected),
                "temporal_indeterminate_candidate_count": indeterminate_count,
                "source_bounds_verified": source_bounds_verified,
                "rewindowed_candidate_count": rewindowed_count,
                "boundary_overlap_repair_candidate_count": boundary_overlap_count,
                "applied_target_offset_counts": output[
                    "applied_target_offset_counts"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
