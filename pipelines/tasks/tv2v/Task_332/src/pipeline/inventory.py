"""Load and select the complete frozen Goal Force candidate population."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from . import config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_inventory(path: Path) -> list[dict[str, Any]]:
    if sha256_file(path) != config.CANDIDATE_INVENTORY_SHA256:
        raise ValueError("candidate inventory SHA-256 differs from frozen Raw evidence")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid inventory JSON at line {line_number}") from exc
            if row.get("eligible") is not True or row.get("media_ok") is not True:
                raise ValueError("canonical inventory contains an ineligible row")
            rows.append(row)
    if len(rows) != config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT:
        raise ValueError("canonical inventory count differs from 7,492")
    ordinals = [int(row["ordinal"]) for row in rows]
    if len(set(ordinals)) != len(rows) or set(ordinals) != set(range(1, len(rows) + 1)):
        raise ValueError("canonical ordinals are not exactly 1..7,492")
    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(set(sample_ids)) != len(rows):
        raise ValueError("canonical sample IDs are not unique")
    for row in rows:
        expected_id = f"{config.SAMPLE_PREFIX}{int(row['ordinal']):09d}"
        if row["sample_id"] != expected_id:
            raise ValueError("sample ID does not bind its stable global ordinal")
        if row["domain"] not in config.SUPPORTED_DOMAINS:
            raise ValueError("canonical inventory contains an out-of-contract domain")
        if row["split"] not in config.EXPECTED_CANDIDATE_SPLIT_COUNTS:
            raise ValueError("canonical inventory contains an unknown derived split")
    if Counter(row["domain"] for row in rows) != Counter(
        config.EXPECTED_CANDIDATE_DOMAIN_COUNTS
    ):
        raise ValueError("canonical domain counts differ")
    if Counter(row["split"] for row in rows) != Counter(
        config.EXPECTED_CANDIDATE_SPLIT_COUNTS
    ):
        raise ValueError("canonical split counts differ")
    return sorted(rows, key=lambda item: int(item["ordinal"]))


def load_gate_b_selection(path: Path) -> list[str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "task332-gate-b-selection/1":
        raise ValueError("unsupported Gate B selection schema")
    ids = value.get("sample_ids")
    if not isinstance(ids, list) or len(ids) != config.FORMAL_VALIDATION_COUNT:
        raise ValueError("Gate B selection must contain exactly eight sample IDs")
    if len(set(ids)) != len(ids) or not all(isinstance(item, str) for item in ids):
        raise ValueError("Gate B sample IDs must be unique strings")
    return ids


def select_records(
    rows: list[dict[str, Any]],
    *,
    default_ids: list[str],
    first_n: int | None = None,
    ordinals: Iterable[int] | None = None,
    all_candidates: bool = False,
) -> list[dict[str, Any]]:
    selectors = sum((first_n is not None, ordinals is not None, all_candidates))
    if selectors > 1:
        raise ValueError("first-N, explicit ordinals, and all-candidates are mutually exclusive")
    by_id = {row["sample_id"]: row for row in rows}
    by_ordinal = {int(row["ordinal"]): row for row in rows}
    if all_candidates:
        selected = rows
        if len(selected) != config.EXPECTED_GENERATION_COUNT:
            raise ValueError("Full count differs from the frozen Goal Force population")
        if Counter(row["domain"] for row in selected) != Counter(
            config.EXPECTED_GENERATION_DOMAIN_COUNTS
        ):
            raise ValueError("Full domain counts differ")
        if Counter(row["split"] for row in selected) != Counter(
            config.EXPECTED_GENERATION_SPLIT_COUNTS
        ):
            raise ValueError("Full split counts differ")
        return selected
    if ordinals is not None:
        values = list(ordinals)
        if len(values) != len(set(values)) or any(value not in by_ordinal for value in values):
            raise ValueError("explicit ordinals must be unique Goal Force candidates")
        return [by_ordinal[value] for value in values]
    selected_ids = default_ids
    if first_n is not None:
        if not 1 <= first_n <= len(default_ids):
            raise ValueError("first-N must be between one and the Gate B roster size")
        selected_ids = default_ids[:first_n]
    if any(sample_id not in by_id for sample_id in selected_ids):
        raise ValueError("Gate B selection is not a subset of the canonical inventory")
    return [by_id[sample_id] for sample_id in selected_ids]


def read_csv_row(csv_path: Path, row_number: int) -> dict[str, str]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for observed, row in enumerate(reader, start=2):
            if observed == row_number:
                return dict(row)
    raise ValueError(f"CSV row {row_number} does not exist: {csv_path.name}")


def verify_csv_record(record: dict[str, Any], raw_root: Path) -> None:
    csv_file = str(record["csv_file"])
    if csv_file not in {"balls_6k.csv", "dominos_3k.csv"}:
        raise ValueError("selected record is not backed by a Goal Force CSV")
    csv_path = raw_root / csv_file
    row = read_csv_row(csv_path, int(record["csv_row_number"]))
    if canonical_hash(row) != record["csv_row_sha256"]:
        raise ValueError("CSV row digest differs from canonical inventory")
    if row.get("video") != record["video"]:
        raise ValueError("CSV video identity differs from canonical inventory")
    for key, value in record["force"].items():
        observed = float(row[key])
        if not math.isfinite(observed) or observed != float(value):
            raise ValueError(f"CSV force field differs: {key}")


def verify_raw_files(raw_root: Path, *, verify_zip: bool = True) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, expected in config.UPSTREAM_SHA256.items():
        if name == "dataset_videos.zip" and not verify_zip:
            continue
        path = raw_root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"pinned Raw file is missing or not regular: {name}")
        observed[name] = sha256_file(path)
        if observed[name] != expected:
            raise ValueError(f"pinned Raw SHA-256 differs: {name}")
    return observed
