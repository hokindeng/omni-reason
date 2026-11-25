"""Deterministic structural candidate inventory for Task 366."""

from __future__ import annotations

import codecs
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Iterator

from .pipeline import plan_windows, split_dense_runs


SPLIT_ORDER = ("train", "val", "test")
TASK_IDENTITY = {
    "id": "Task_366",
    "name": "frame_aligned_bimanual_hand_skeleton_overlay",
}


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def stream_coco_images(source_path: Path) -> Iterator[dict[str, Any]]:
    """Yield the immutable COCO ``images`` array without loading the file."""
    utf8 = codecs.getincrementaldecoder("utf-8")()
    decoder = json.JSONDecoder()
    marker = re.compile(r'"images"\s*:\s*\[')
    buffer = ""
    position = 0
    started = False
    with source_path.open("rb") as body:
        while True:
            raw = body.read(8 * 1024 * 1024)
            buffer += utf8.decode(raw, final=not raw)
            if not started:
                found = marker.search(buffer)
                if found is None:
                    if len(buffer) > 128:
                        buffer = buffer[-128:]
                    if not raw:
                        break
                    continue
                position = found.end()
                started = True
            while True:
                while position < len(buffer) and buffer[position] in " \r\n\t,":
                    position += 1
                if position >= len(buffer):
                    break
                if buffer[position] == "]":
                    return
                try:
                    record, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    break
                if not isinstance(record, dict):
                    raise ValueError(f"COCO images member is not an object in {source_path}")
                yield record
                position = end
            if position:
                buffer = buffer[position:]
                position = 0
            if not raw:
                break
    raise RuntimeError(f"images array did not terminate in {source_path}")


def _group_key(record: dict[str, Any]) -> tuple[int, str, str]:
    return int(record["capture"]), str(record["seq_name"]), str(record["camera"])


def _finalize_group(
    *,
    split: str,
    records: list[dict[str, Any]],
    candidate_index: int,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    if not records:
        return [], candidate_index, {"dense_runs": 0, "windows": 0}
    capture, sequence, camera = _group_key(records[0])
    nominal_step, runs = split_dense_runs(records)
    candidates: list[dict[str, Any]] = []
    for run_index, run in enumerate(runs):
        dimensions = {(int(item["width"]), int(item["height"])) for item in run}
        if len(dimensions) != 1:
            raise ValueError(
                f"geometry changes inside {split}/{capture}/{sequence}/{camera}/run-{run_index}"
            )
        width, height = next(iter(dimensions))
        windows = plan_windows(len(run))
        for window_index, (start, end, kind) in enumerate(windows):
            first = run[start]
            last = run[end - 1]
            candidates.append(
                {
                    "candidate_index": candidate_index,
                    "label": (
                        f"{split}-capture-{capture}-{sequence}-camera-{camera}-"
                        f"run-{run_index}-window-{window_index}"
                    ),
                    "split": split,
                    "capture": capture,
                    "sequence": sequence,
                    "camera": camera,
                    "run_index": run_index,
                    "window_index": window_index,
                    "window_kind": kind,
                    "run_length": len(run),
                    "nominal_frame_idx_step": nominal_step,
                    "start_in_run_inclusive": start,
                    "end_in_run_exclusive": end,
                    "frame_count": end - start,
                    "first_frame_idx": int(first["frame_idx"]),
                    "last_frame_idx": int(last["frame_idx"]),
                    "width": width,
                    "height": height,
                    "subject": first.get("subject"),
                }
            )
            candidate_index += 1
    return candidates, candidate_index, {
        "dense_runs": len(runs),
        "windows": len(candidates),
    }


def build_candidate_inventory(
    data_paths: dict[str, Path],
    source_identities: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build the full structural ordering without trusting COCO record locality.

    The official ``images`` arrays interleave cameras.  A disk-backed SQLite
    sort keeps the result deterministic without retaining millions of image
    records in RAM or incorrectly treating every interleaved record as a new
    dense run.
    """
    if set(data_paths) != set(SPLIT_ORDER) or set(source_identities) != set(SPLIT_ORDER):
        raise ValueError("candidate inventory requires train, val, and test sources")
    candidates: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, int]] = {}
    next_index = 0
    with tempfile.TemporaryDirectory(prefix="task366-candidate-inventory-") as temporary:
        database_path = Path(temporary) / "frames.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-262144")
            for split in SPLIT_ORDER:
                connection.execute("DROP TABLE IF EXISTS frames")
                connection.execute(
                    """
                    CREATE TABLE frames (
                        capture INTEGER NOT NULL,
                        sequence TEXT NOT NULL,
                        camera TEXT NOT NULL,
                        frame_idx INTEGER NOT NULL,
                        image_id INTEGER NOT NULL,
                        width INTEGER NOT NULL,
                        height INTEGER NOT NULL,
                        subject_json TEXT NOT NULL
                    )
                    """
                )
                pending: list[tuple[Any, ...]] = []
                image_count = 0
                for record in stream_coco_images(data_paths[split]):
                    pending.append(
                        (
                            int(record["capture"]),
                            str(record["seq_name"]),
                            str(record["camera"]),
                            int(record["frame_idx"]),
                            int(record["id"]),
                            int(record["width"]),
                            int(record["height"]),
                            json.dumps(record.get("subject"), separators=(",", ":")),
                        )
                    )
                    image_count += 1
                    if len(pending) >= 10_000:
                        connection.executemany(
                            "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)", pending
                        )
                        pending.clear()
                if pending:
                    connection.executemany(
                        "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)", pending
                    )
                connection.commit()
                connection.execute(
                    "CREATE INDEX frames_order ON frames "
                    "(capture, sequence, camera, frame_idx, image_id)"
                )

                current_key: tuple[int, str, str] | None = None
                current_records: list[dict[str, Any]] = []
                group_count = 0
                dense_run_count = 0
                split_start = next_index
                rows = connection.execute(
                    """
                    SELECT capture, sequence, camera, frame_idx, image_id,
                           width, height, subject_json
                    FROM frames
                    ORDER BY capture, sequence, camera, frame_idx, image_id
                    """
                )
                for row in rows:
                    key = int(row[0]), str(row[1]), str(row[2])
                    if current_key is None:
                        current_key = key
                    if key != current_key:
                        group_candidates, next_index, group_summary = _finalize_group(
                            split=split,
                            records=current_records,
                            candidate_index=next_index,
                        )
                        candidates.extend(group_candidates)
                        dense_run_count += group_summary["dense_runs"]
                        group_count += 1
                        current_key = key
                        current_records = []
                    current_records.append(
                        {
                            "capture": int(row[0]),
                            "seq_name": str(row[1]),
                            "camera": str(row[2]),
                            "frame_idx": int(row[3]),
                            "id": int(row[4]),
                            "width": int(row[5]),
                            "height": int(row[6]),
                            "subject": json.loads(row[7]),
                        }
                    )
                if current_key is not None:
                    group_candidates, next_index, group_summary = _finalize_group(
                        split=split,
                        records=current_records,
                        candidate_index=next_index,
                    )
                    candidates.extend(group_candidates)
                    dense_run_count += group_summary["dense_runs"]
                    group_count += 1
                summaries[split] = {
                    "image_records": image_count,
                    "camera_sequence_groups": group_count,
                    "dense_runs": dense_run_count,
                    "candidate_start_inclusive": split_start,
                    "candidate_end_exclusive": next_index,
                    "candidate_count": next_index - split_start,
                }
                connection.execute("DROP TABLE frames")
                connection.commit()
        finally:
            connection.close()
    inventory: dict[str, Any] = {
        "schema_version": "task366-candidate-inventory/1",
        "task": TASK_IDENTITY,
        "order": (
            "split train,val,test; then lexicographic (capture,sequence,camera); "
            "then sorted (frame_idx,image_id) dense-run index and frozen window ordinal"
        ),
        "sources": source_identities,
        "summary": {
            "splits": summaries,
            "image_records": sum(item["image_records"] for item in summaries.values()),
            "camera_sequence_groups": sum(
                item["camera_sequence_groups"] for item in summaries.values()
            ),
            "dense_runs": sum(item["dense_runs"] for item in summaries.values()),
            "candidate_count": len(candidates),
        },
        "candidates": candidates,
    }
    inventory["inventory_sha256"] = canonical_sha256(inventory)
    return inventory


def validate_candidate_inventory(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.get("schema_version") != "task366-candidate-inventory/1":
        raise ValueError("unsupported Task 366 candidate inventory schema")
    if payload.get("task") != TASK_IDENTITY:
        raise ValueError("candidate inventory task identity mismatch")
    digest = payload.get("inventory_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "inventory_sha256"}
    if digest != canonical_sha256(unsigned):
        raise ValueError("candidate inventory digest mismatch")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate inventory is empty")
    indexes = [int(item["candidate_index"]) for item in candidates]
    if indexes != list(range(len(candidates))):
        raise ValueError("candidate inventory indexes are not continuous from zero")
    return candidates


def validate_candidate_selection(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate a representative subset cryptographically bound to an inventory."""
    if payload.get("schema_version") != "task366-candidate-selection/1":
        raise ValueError("unsupported Task 366 candidate selection schema")
    if payload.get("task") != TASK_IDENTITY:
        raise ValueError("candidate selection task identity mismatch")
    inventory_digest = payload.get("source_inventory_sha256")
    if not isinstance(inventory_digest, str) or not re.fullmatch(
        r"[0-9a-f]{64}", inventory_digest
    ):
        raise ValueError("candidate selection has no valid source inventory digest")
    inventory_count = payload.get("source_inventory_candidate_count")
    if not isinstance(inventory_count, int) or inventory_count <= 0:
        raise ValueError("candidate selection has no valid source inventory count")
    digest = payload.get("selection_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "selection_sha256"}
    if digest != canonical_sha256(unsigned):
        raise ValueError("candidate selection digest mismatch")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate selection is empty")
    indexes = [int(item["candidate_index"]) for item in candidates]
    if indexes != sorted(indexes) or len(indexes) != len(set(indexes)):
        raise ValueError("candidate selection indexes must be unique and sorted")
    if indexes[-1] >= inventory_count:
        raise ValueError("candidate selection index exceeds source inventory")
    return candidates
