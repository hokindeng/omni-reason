"""Quick, Draw! source validation and deterministic manifest selection."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import ssl
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

import certifi

from .config import CATEGORIES, PER_CATEGORY, SCAN_LIMIT, UPSTREAM_URL_TEMPLATE


def category_url(category: str) -> str:
    encoded = urllib.parse.quote(category, safe="")
    return UPSTREAM_URL_TEMPLATE.format(category=encoded)


def validate_drawing(record: dict) -> None:
    if not isinstance(record.get("key_id"), str) or not record["key_id"].isdigit():
        raise ValueError("Quick, Draw! key_id must be a decimal string")
    if not isinstance(record.get("word"), str) or not record["word"]:
        raise ValueError("Quick, Draw! word must be non-empty")
    strokes = record.get("drawing")
    if not isinstance(strokes, list) or not strokes:
        raise ValueError("drawing must contain at least one stroke")
    previous_time = -1
    total_points = 0
    for stroke in strokes:
        if not isinstance(stroke, list) or len(stroke) != 3:
            raise ValueError("each stroke must contain x, y, and t arrays")
        xs, ys, times = stroke
        if not (isinstance(xs, list) and isinstance(ys, list) and isinstance(times, list)):
            raise ValueError("stroke coordinate arrays must be lists")
        if len(xs) != len(ys) or len(xs) != len(times) or len(xs) < 2:
            raise ValueError("stroke arrays must be aligned and contain at least two points")
        values = [*xs, *ys, *times]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError("stroke arrays must contain numeric values")
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("stroke arrays must contain finite values")
        integer_times = [int(value) for value in times]
        if any(current < previous for previous, current in zip(integer_times, integer_times[1:])):
            raise ValueError("stroke timestamps must be nondecreasing")
        if integer_times[0] < previous_time:
            raise ValueError("timestamps must be globally nondecreasing across strokes")
        previous_time = integer_times[-1]
        total_points += len(xs)
    if total_points < 4 or previous_time <= 0:
        raise ValueError("drawing has insufficient temporal geometry")


def selection_score(category: str, key_id: str) -> str:
    return hashlib.sha256(f"{category}\0{key_id}".encode("utf-8")).hexdigest()


def _selected_records(category: str, per_category: int, scan_limit: int) -> list[dict]:
    if per_category <= 0 or scan_limit < per_category:
        raise ValueError("invalid manifest selection limits")
    url = category_url(category)
    heap: list[tuple[int, str, dict]] = []
    tls_context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=60, context=tls_context) as response:
        for scanned, raw_line in enumerate(response, start=1):
            if scanned > scan_limit:
                break
            try:
                upstream = json.loads(raw_line)
                if upstream.get("recognized") is not True or upstream.get("word") != category:
                    continue
                validate_drawing(upstream)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            key_id = upstream["key_id"]
            score = selection_score(category, key_id)
            compact = {
                "key_id": key_id,
                "word": category,
                "recognized": True,
                "drawing": upstream["drawing"],
                "source_url": url,
                "selection_score_sha256": score,
            }
            numeric = int(score, 16)
            item = (-numeric, key_id, compact)
            if len(heap) < per_category:
                heapq.heappush(heap, item)
            elif numeric < -heap[0][0]:
                heapq.heapreplace(heap, item)
    selected = [item[2] for item in heap]
    selected.sort(key=lambda record: (record["selection_score_sha256"], int(record["key_id"])))
    if len(selected) != per_category:
        raise ValueError(f"only selected {len(selected)} valid records for {category}")
    for rank, record in enumerate(selected):
        record["selection_rank_in_category"] = rank
    return selected


def build_manifest(
    output: Path,
    categories: Iterable[str] = CATEGORIES,
    per_category: int = PER_CATEGORY,
    scan_limit: int = SCAN_LIMIT,
) -> dict[str, int]:
    ordered_categories = tuple(categories)
    if len(ordered_categories) != len(set(ordered_categories)) or not ordered_categories:
        raise ValueError("categories must be a unique non-empty sequence")
    records: list[dict] = []
    for category in ordered_categories:
        records.extend(_selected_records(category, per_category, scan_limit))
    key_ids = [record["key_id"] for record in records]
    if len(key_ids) != len(set(key_ids)):
        raise ValueError("selected manifest contains duplicate key IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(output)
    return {"categories": len(ordered_categories), "records": len(records)}


def load_manifest(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            validate_drawing(record)
            if record.get("recognized") is not True:
                raise ValueError(f"manifest line {line_number} is not recognized")
            expected_score = selection_score(record["word"], record["key_id"])
            if record.get("selection_score_sha256") != expected_score:
                raise ValueError(f"manifest line {line_number} selection score mismatch")
            if record.get("source_url") != category_url(record["word"]):
                raise ValueError(f"manifest line {line_number} source URL mismatch")
            records.append(record)
    if not records:
        raise ValueError("manifest is empty")
    key_ids = [record["key_id"] for record in records]
    if len(key_ids) != len(set(key_ids)):
        raise ValueError("manifest contains duplicate key IDs")
    return records


def derived_split(key_id: str) -> str:
    bucket = int(hashlib.sha256(key_id.encode("ascii")).hexdigest()[:8], 16) % 10000
    if bucket < 9000:
        return "train"
    if bucket < 9500:
        return "validation"
    return "test"
