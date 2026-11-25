"""Frozen-manifest loading and source verification."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.pipeline.config import CATEGORY_BY_ID, ROLE_ORDER

REQUIRED_RECORD_KEYS = {
    "ordinal",
    "split",
    "image_id",
    "file_name",
    "relative_path",
    "source_uri",
    "image_sha256",
    "width",
    "height",
    "doc_category",
    "collection",
    "doc_name",
    "page_no",
    "annotations",
    "annotations_sha256",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_annotations(annotations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    annotation_ids: set[int] = set()
    for annotation in annotations:
        if not isinstance(annotation, dict):
            raise ValueError("each annotation must be an object")
        category_id = int(annotation.get("category_id", -1))
        category = annotation.get("category")
        if CATEGORY_BY_ID.get(category_id) != category:
            raise ValueError("annotation category ID/name mismatch")
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("annotation bbox must contain x, y, width, height")
        if any(isinstance(value, bool) for value in bbox):
            raise ValueError("annotation bbox values must be finite numbers")
        values = [float(value) for value in bbox]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("annotation bbox values must be finite numbers")
        if values[2] <= 0 or values[3] <= 0:
            raise ValueError("annotation bbox width and height must be positive")
        if (
            values[0] >= 1025
            or values[1] >= 1025
            or values[0] + values[2] <= 0
            or values[1] + values[3] <= 0
        ):
            raise ValueError("annotation bbox must intersect the page canvas")
        annotation_id = int(annotation["id"])
        if annotation_id in annotation_ids:
            raise ValueError("annotation IDs must be unique within a page")
        annotation_ids.add(annotation_id)
        normalized.append(
            {
                "id": annotation_id,
                "category_id": category_id,
                "category": category,
                "bbox": values,
            }
        )
    role_index = {name: index for index, name in enumerate(ROLE_ORDER)}
    return sorted(
        normalized,
        key=lambda item: (
            role_index[item["category"]],
            item["bbox"][1],
            item["bbox"][0],
            item["id"],
        ),
    )


def annotation_digest(annotations: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(
            {"annotations": canonical_annotations(annotations)},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_RECORD_KEYS - set(record)
    if missing:
        raise ValueError(f"manifest record missing keys: {sorted(missing)}")
    if record["split"] != "train":
        raise ValueError("Task 239 formal candidates must use the DocLayNet train split")
    if int(record["width"]) != 1025 or int(record["height"]) != 1025:
        raise ValueError("DocLayNet page geometry must be 1025 x 1025")
    file_name = str(record["file_name"])
    if not file_name.endswith(".png") or Path(file_name).name != file_name:
        raise ValueError("file_name must be one PNG basename")
    if record["relative_path"] != f"pages/{file_name}":
        raise ValueError("relative_path must use the canonical pages/<file_name> layout")
    page_hash = Path(file_name).stem
    if len(page_hash) != 64 or any(char not in "0123456789abcdef" for char in page_hash):
        raise ValueError("DocLayNet file_name must use its lowercase SHA-256 page hash")
    for key in ("image_sha256", "annotations_sha256"):
        value = str(record[key])
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"{key} must be one lowercase SHA-256")
    if not isinstance(record["source_uri"], str) or not record["source_uri"]:
        raise ValueError("source_uri must be non-empty")
    for key in ("doc_category", "collection", "doc_name"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"{key} must be a non-empty string")
    if int(record["ordinal"]) <= 0 or int(record["image_id"]) <= 0:
        raise ValueError("ordinal and image_id must be positive")
    if int(record["page_no"]) < 0:
        raise ValueError("page_no must be non-negative")
    annotations = canonical_annotations(record["annotations"])
    if not annotations:
        raise ValueError("unannotated pages are excluded")
    if annotation_digest(annotations) != record["annotations_sha256"]:
        raise ValueError("annotation digest mismatch")
    normalized = dict(record)
    normalized["ordinal"] = int(record["ordinal"])
    normalized["image_id"] = int(record["image_id"])
    normalized["width"] = int(record["width"])
    normalized["height"] = int(record["height"])
    normalized["page_no"] = int(record["page_no"])
    normalized["annotations"] = annotations
    return normalized


def validate_frozen_source_uri(record: dict[str, Any]) -> None:
    """Require the exact versioned canonical Raw URI used by formal generation."""
    parsed = urlparse(record["source_uri"])
    expected_key = (
        "raw/taxonomy/"
        "Task_239_document_layout_role_visualization_data-pipeline/"
        f"{record['relative_path']}"
    )
    query = parse_qs(parsed.query, keep_blank_values=True)
    versions = query.get("versionId", [])
    if (
        parsed.scheme != "s3"
        or parsed.netloc != "__OMNI_TV2V_BUCKET__"
        or parsed.path.lstrip("/") != expected_key
        or set(query) != {"versionId"}
        or len(versions) != 1
        or not versions[0]
        or versions[0] == "null"
    ):
        raise ValueError("formal generation requires the exact versioned canonical Raw URI")


def load_manifest(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at line {line_number}") from error
            records.append(validate_record(record))
    if not records:
        raise ValueError("manifest is empty")
    ordinals = [record["ordinal"] for record in records]
    if ordinals != list(range(1, len(records) + 1)):
        raise ValueError("manifest ordinals must be unique, ordered, and contiguous")
    if len({record["image_id"] for record in records}) != len(records):
        raise ValueError("manifest image_id values must be unique")
    if len({record["file_name"] for record in records}) != len(records):
        raise ValueError("manifest PNG files must be unique")
    if len({record["image_sha256"] for record in records}) != len(records):
        raise ValueError("manifest image content must be unique")
    return records


def resolve_image(record: dict[str, Any], raw_root: Path) -> Path:
    root = raw_root.resolve()
    image = (root / str(record["relative_path"])).resolve()
    if root not in image.parents:
        raise ValueError("manifest image path escapes Raw root")
    if not image.is_file():
        raise FileNotFoundError(image)
    if sha256_file(image) != record["image_sha256"]:
        raise ValueError(f"source image SHA-256 mismatch: {image}")
    return image
