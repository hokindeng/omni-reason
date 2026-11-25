"""Frozen Quick, Draw! census and Raw record access."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from .config import (
    CENSUS_SHA256,
    EXPECTED_CANDIDATE_COUNT,
    RAW_BUCKET,
    RAW_PREFIX,
    RAW_URI_PREFIX,
    TASK_ID,
    TASK_NAME,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_census(path: Path) -> dict:
    if sha256_file(path) != CENSUS_SHA256:
        raise ValueError("source census SHA-256 mismatch")
    census = json.loads(path.read_text(encoding="utf-8"))
    if census.get("schema_version") != "task565-quickdraw-source-census/1":
        raise ValueError("unsupported source census schema")
    if census.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source census task identity mismatch")
    if census.get("counts", {}).get("eligible_multi_stroke") != EXPECTED_CANDIDATE_COUNT:
        raise ValueError("source census candidate count mismatch")
    if census.get("global_duplicate_key_audit", {}).get("duplicate_key_count") != 0:
        raise ValueError("source census reports duplicate Quick, Draw! key IDs")
    categories = census.get("categories")
    if not isinstance(categories, list) or len(categories) != 345:
        raise ValueError("source census must bind all 345 categories")
    names = [category.get("source_name") for category in categories]
    if len(names) != len(set(names)):
        raise ValueError("source census contains duplicate source objects")
    return census


def validate_drawing(record: dict, expected_category: str | None = None) -> None:
    if not isinstance(record.get("key_id"), str) or not record["key_id"].isdigit():
        raise ValueError("Quick, Draw! key_id must be a decimal string")
    if not isinstance(record.get("word"), str) or not record["word"]:
        raise ValueError("Quick, Draw! word must be non-empty")
    if expected_category is not None and record["word"] != expected_category:
        raise ValueError("Quick, Draw! category does not match the bound Raw object")
    strokes = record.get("drawing")
    if not isinstance(strokes, list) or len(strokes) < 2:
        raise ValueError("drawing must contain at least two complete strokes")
    for stroke in strokes:
        if not isinstance(stroke, list) or len(stroke) != 3:
            raise ValueError("each stroke must contain x, y, and t arrays")
        xs, ys, times = stroke
        if not all(isinstance(values, list) for values in (xs, ys, times)):
            raise ValueError("stroke coordinate arrays must be lists")
        if not xs or len(xs) != len(ys) or len(xs) != len(times):
            raise ValueError("stroke arrays must be non-empty and aligned")
        for value in (*xs, *ys, *times):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("stroke arrays must contain numeric values")
            if not math.isfinite(float(value)):
                raise ValueError("stroke arrays must contain finite values")


def is_eligible(record: dict, expected_category: str) -> bool:
    try:
        validate_drawing(record, expected_category)
    except (TypeError, ValueError):
        return False
    return True


def derived_split(key_id: str) -> str:
    bucket = int(hashlib.sha256(key_id.encode("ascii")).hexdigest()[:8], 16) % 10000
    if bucket < 9000:
        return "train"
    if bucket < 9500:
        return "validation"
    return "test"


def ordered_categories(census: dict) -> list[dict]:
    return sorted(census["categories"], key=lambda item: item["source_name"].encode("utf-8"))


def category_offsets(census: dict) -> dict[str, int]:
    offsets: dict[str, int] = {}
    offset = 0
    for category in ordered_categories(census):
        offsets[category["source_name"]] = offset
        offset += int(category["counts"]["eligible_multi_stroke"])
    if offset != EXPECTED_CANDIDATE_COUNT:
        raise ValueError("category candidate counts do not sum to the frozen total")
    return offsets


def source_uri(source_name: str, version_id: str, line_number: int) -> str:
    return (
        f"{RAW_URI_PREFIX}{source_name}?versionId={version_id}"
        f"#line={line_number}"
    )


def _line_stream(category: dict, raw_root: Path | None = None):
    source_name = category["source_name"]
    if raw_root is not None:
        path = raw_root / source_name
        handle = path.open("rb")
        return (line.rstrip(b"\r\n") for line in handle), handle
    import boto3

    response = boto3.client("s3", region_name="us-east-2").get_object(
        Bucket=RAW_BUCKET,
        Key=RAW_PREFIX + source_name,
        VersionId=category["source_version_id"],
    )
    return response["Body"].iter_lines(), response["Body"]


def _scan_category(
    category: dict,
    wanted_lines: set[int] | None,
    offset: int,
    raw_root: Path | None,
) -> Iterator[tuple[int, dict, dict]]:
    stream, closer = _line_stream(category, raw_root)
    digest = hashlib.sha256()
    eligible_index = 0
    found: set[int] = set()
    try:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line:
                continue
            digest.update(raw_line)
            digest.update(b"\n")
            record = json.loads(raw_line)
            eligible = is_eligible(record, category["category"])
            if wanted_lines is None or line_number in wanted_lines:
                if line_number in (wanted_lines or ()):
                    if not eligible:
                        raise ValueError(
                            f"selected Raw line is not eligible: "
                            f"{category['source_name']}:{line_number}"
                        )
                    found.add(line_number)
                if eligible:
                    locator = {
                        "category": category["category"],
                        "source_name": category["source_name"],
                        "source_version_id": category["source_version_id"],
                        "source_sha256": category["source_sha256"],
                        "source_line_number": line_number,
                        "key_id": record["key_id"],
                    }
                    yield offset + eligible_index, locator, record
            if eligible:
                eligible_index += 1
    finally:
        if closer is not None:
            closer.close()
        elif hasattr(stream, "close"):
            stream.close()
    if digest.hexdigest() != category["source_sha256"]:
        raise ValueError(f"Raw object SHA-256 mismatch: {category['source_name']}")
    if eligible_index != int(category["counts"]["eligible_multi_stroke"]):
        raise ValueError(f"Raw object eligible count mismatch: {category['source_name']}")
    if wanted_lines is not None and found != wanted_lines:
        raise ValueError(
            f"selected lines absent from {category['source_name']}: {sorted(wanted_lines - found)}"
        )


def iter_candidates(
    census: dict,
    *,
    num_samples: int | None = None,
    selection: list[dict] | None = None,
    raw_root: Path | None = None,
) -> Iterator[tuple[int, dict, dict]]:
    if num_samples is not None and selection is not None:
        raise ValueError("num_samples and selection are mutually exclusive")
    if num_samples is not None and not 0 < num_samples <= EXPECTED_CANDIDATE_COUNT:
        raise ValueError("num_samples is outside the frozen candidate range")
    categories = ordered_categories(census)
    by_name = {item["source_name"]: item for item in categories}
    offsets = category_offsets(census)
    if selection is not None:
        grouped: dict[str, set[int]] = defaultdict(set)
        for locator in selection:
            source_name = locator.get("source_name")
            line_number = locator.get("source_line_number")
            if source_name not in by_name or not isinstance(line_number, int) or line_number <= 0:
                raise ValueError("selection contains an invalid source locator")
            grouped[source_name].add(line_number)
        observed: dict[tuple[str, int], tuple[int, dict, dict]] = {}
        for source_name in sorted(grouped, key=lambda value: value.encode("utf-8")):
            category = by_name[source_name]
            for item in _scan_category(
                category, grouped[source_name], offsets[source_name], raw_root
            ):
                key = (item[1]["source_name"], item[1]["source_line_number"])
                observed[key] = item
        for expected in selection:
            key = (expected["source_name"], expected["source_line_number"])
            item = observed[key]
            if item[1]["source_version_id"] != expected.get("source_version_id"):
                raise ValueError("selection Raw VersionId mismatch")
            if item[1]["key_id"] != expected.get("key_id"):
                raise ValueError("selection key_id mismatch")
            yield item
        return
    remaining = num_samples if num_samples is not None else EXPECTED_CANDIDATE_COUNT
    for category in categories:
        for item in _scan_category(category, None, offsets[category["source_name"]], raw_root):
            if remaining <= 0:
                return
            yield item
            remaining -= 1
        if remaining <= 0:
            return
