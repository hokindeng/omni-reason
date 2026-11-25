from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .config import (
    ARCHIVE_BYTES,
    ARCHIVE_ETAG,
    ARCHIVE_NAME,
    DATASET,
    DATASET_LICENSE,
    DISPLAY_FPS,
    LICENSE_BYTES,
    LICENSE_NAME,
    MOTION_NAMES,
    SAMPLE_FRAME_COUNT,
    SEQUENCES,
    SOURCE_FRAME_IDS,
)


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _locked_raw(raw_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    objects = raw_manifest.get("objects", [])
    if raw_manifest.get("object_count") != 2 or len(objects) != 2:
        raise ValueError("Task 557 Raw must contain the archive and publisher license")
    by_name = {row.get("relative_path"): row for row in objects}
    expected = {ARCHIVE_NAME: ARCHIVE_BYTES, LICENSE_NAME: LICENSE_BYTES}
    if set(by_name) != set(expected):
        raise ValueError("Raw object names differ from the locked publisher artifacts")
    for name, size in expected.items():
        row = by_name[name]
        if int(row.get("bytes", -1)) != size:
            raise ValueError(f"Raw byte count differs for {name}")
        for field in ("s3_uri", "version_id", "sha256"):
            if not row.get(field):
                raise ValueError(f"Raw {name} is missing {field}")
    if by_name[ARCHIVE_NAME].get("upstream_etag") != ARCHIVE_ETAG:
        raise ValueError("Raw archive ETag differs from the locked publisher response")
    return by_name


def parse_annotations(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for fields in csv.reader(handle):
            if len(fields) < 6 or not fields[1].startswith("/"):
                continue
            parts = fields[1].strip("/").split("/")
            if len(parts) != 2 or not parts[1].endswith(".jpg"):
                continue
            sequence, filename = parts
            shape = json.loads(fields[4])
            metadata = json.loads(fields[5])
            if len(shape) != 5 or int(shape[0]) != 2:
                raise ValueError(f"non-rectangle annotation for {fields[1]}")
            rows.setdefault(sequence, []).append(
                {
                    "frame_id": int(filename.removesuffix(".jpg")),
                    "bbox_xywh": [float(value) for value in shape[1:]],
                    "motion_code": metadata.get("1"),
                }
            )
    for sequence, values in rows.items():
        values.sort(key=lambda row: row["frame_id"])
        current = None
        for row in values:
            if row["motion_code"] is not None:
                current = row["motion_code"]
            row["motion_code"] = current
            row["motion_state"] = MOTION_NAMES.get(current)
    return rows


def enumerate_candidates(
    annotations: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Enumerate the complete deterministic 45-row population."""
    provisional: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    ordered_sequences = list(SEQUENCES) + sorted(set(annotations) - set(SEQUENCES))
    for sequence in ordered_sequences:
        rows = [row for row in annotations.get(sequence, []) if row["motion_state"] is not None]
        if len(rows) < SAMPLE_FRAME_COUNT:
            excluded.append(
                {
                    "sequence": sequence,
                    "reason": "fewer-than-45-rows-after-motion-state-resolution",
                    "eligible_annotated_rows": len(rows),
                }
            )
            continue
        starts = list(range(0, len(rows) - SAMPLE_FRAME_COUNT + 1, SAMPLE_FRAME_COUNT))
        final_start = len(rows) - SAMPLE_FRAME_COUNT
        if starts[-1] != final_start:
            starts.append(final_start)
        for start in starts:
            frames = rows[start : start + SAMPLE_FRAME_COUNT]
            provisional.append(
                {
                    "sequence": sequence,
                    "window_start_row": start,
                    "num_frames": len(frames),
                    "display_fps": DISPLAY_FPS,
                    "frames": frames,
                }
            )

    by_sequence_first = {
        sequence: next(
            (row for row in provisional if row["sequence"] == sequence and row["window_start_row"] == 0),
            None,
        )
        for sequence in SEQUENCES
    }
    if any(row is None for row in by_sequence_first.values()):
        raise ValueError("one or more fixed Gate B sequences lack a complete first window")
    for sequence, row in by_sequence_first.items():
        if [frame["frame_id"] for frame in row["frames"]] != list(SOURCE_FRAME_IDS):
            raise ValueError(f"fixed Gate B cadence differs for {sequence}")

    gate_b = [by_sequence_first[sequence] for sequence in SEQUENCES]
    gate_keys = {(row["sequence"], row["window_start_row"]) for row in gate_b}
    remainder = sorted(
        (
            row
            for row in provisional
            if (row["sequence"], row["window_start_row"]) not in gate_keys
        ),
        key=lambda row: (row["sequence"], row["window_start_row"]),
    )
    candidates = gate_b + remainder
    for index, row in enumerate(candidates):
        row["candidate_index"] = index
        if index < len(SEQUENCES):
            row["gate_b_slot"] = index
    return candidates, excluded


def build_inventory(source_root: Path, raw_manifest: dict[str, Any]) -> dict[str, Any]:
    raw = _locked_raw(raw_manifest)
    annotation_path = source_root / "MoCA" / "Annotations" / "annotations.csv"
    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)
    annotations = parse_annotations(annotation_path)
    candidates, excluded = enumerate_candidates(annotations)
    source_files = [
        {
            "role": "publisher_annotations",
            "relative_path": annotation_path.relative_to(source_root).as_posix(),
            "bytes": annotation_path.stat().st_size,
            "sha256": sha256_file(annotation_path),
        }
    ]
    seen_frames: set[tuple[str, int]] = set()
    for candidate in candidates:
        sequence = candidate["sequence"]
        for row in candidate["frames"]:
            frame_id = row["frame_id"]
            frame_key = (sequence, frame_id)
            if frame_key in seen_frames:
                continue
            seen_frames.add(frame_key)
            image = source_root / "MoCA" / "JPEGImages" / sequence / f"{frame_id:05d}.jpg"
            if not image.is_file():
                raise FileNotFoundError(image)
            source_files.append(
                {
                    "role": "publisher_frame",
                    "sequence": sequence,
                    "frame_id": frame_id,
                    "relative_path": image.relative_to(source_root).as_posix(),
                    "bytes": image.stat().st_size,
                    "sha256": sha256_file(image),
                }
            )
    inventory: dict[str, Any] = {
        "schema_version": "task557-moca-source-inventory/1",
        "inventory_scope": "complete-publisher-annotation-census-with-all-eligible-45-row-windows",
        "dataset": DATASET,
        "source_license": DATASET_LICENSE,
        "publisher_sequence_count": len(annotations),
        "eligible_sequence_count": len({row["sequence"] for row in candidates}),
        "excluded_sequences": excluded,
        "candidate_count": len(candidates),
        "raw_objects": raw,
        "raw_manifest_sha256": canonical_sha256(raw_manifest),
        "source_files": sorted(source_files, key=lambda row: row["relative_path"]),
        "candidates": candidates,
    }
    inventory["inventory_sha256"] = canonical_sha256(inventory)
    return inventory


def select_gate_b(inventory: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = inventory.get("candidates", [])
    selected = [row for row in candidates if row.get("gate_b_slot") is not None]
    selected.sort(key=lambda row: row["gate_b_slot"])
    if len(selected) != 8 or [row["gate_b_slot"] for row in selected] != list(range(8)):
        raise ValueError("Task 557 Gate B requires all eight deterministic review candidates")
    return selected
