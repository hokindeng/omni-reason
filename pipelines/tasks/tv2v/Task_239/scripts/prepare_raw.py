#!/usr/bin/env python3
"""Prepare a fail-closed 1,200-page DocLayNet train census from the core ZIP."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    CATEGORY_BY_ID,
    UPSTREAM_CORE_BYTES,
    UPSTREAM_CORE_ETAG,
    UPSTREAM_CORE_URL,
)
from src.pipeline.source import annotation_digest, canonical_annotations

DOCUMENT_CATEGORIES = (
    "financial_reports",
    "government_tenders",
    "laws_and_regulations",
    "manuals",
    "patents",
    "scientific_articles",
)


def _load_train(archive: zipfile.ZipFile) -> dict[str, Any]:
    with archive.open("COCO/train.json") as handle:
        value = json.load(handle)
    if set(value) < {"images", "annotations", "categories"}:
        raise ValueError("COCO/train.json is incomplete")
    observed_categories = {
        int(item["id"]): str(item["name"]) for item in value["categories"]
    }
    if observed_categories != CATEGORY_BY_ID:
        raise ValueError("official category map drifted")
    return value


def _candidate_groups(coco: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    annotations_by_image: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for annotation in coco["annotations"]:
        category_id = int(annotation["category_id"])
        reduced = {
            "id": int(annotation["id"]),
            "category_id": category_id,
            "category": CATEGORY_BY_ID.get(category_id),
            "bbox": annotation["bbox"],
        }
        annotations_by_image[int(annotation["image_id"])].append(reduced)
    groups: dict[str, list[dict[str, Any]]] = {
        category: [] for category in DOCUMENT_CATEGORIES
    }
    seen_ids: set[int] = set()
    seen_files: set[str] = set()
    for image in coco["images"]:
        image_id = int(image["id"])
        file_name = str(image["file_name"])
        if image_id in seen_ids or file_name in seen_files:
            raise ValueError("duplicate train image identity")
        seen_ids.add(image_id)
        seen_files.add(file_name)
        if int(image.get("precedence", 0)) != 0:
            continue
        category = str(image["doc_category"])
        if category not in groups:
            raise ValueError(f"unknown document category: {category}")
        annotations = annotations_by_image.get(image_id, [])
        if not annotations:
            continue
        try:
            normalized = canonical_annotations(annotations)
        except ValueError:
            continue
        candidate = dict(image)
        candidate["annotations"] = normalized
        groups[category].append(candidate)
    for category in groups:
        groups[category].sort(key=lambda item: str(item["file_name"]))
    return groups


def _round_robin(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    positions = {category: 0 for category in DOCUMENT_CATEGORIES}
    while True:
        advanced = False
        for category in DOCUMENT_CATEGORIES:
            position = positions[category]
            if position < len(groups[category]):
                yield groups[category][position]
                positions[category] += 1
                advanced = True
        if not advanced:
            return


def prepare(archive_path: Path, output_root: Path, count: int) -> dict[str, Any]:
    if count <= 0:
        raise ValueError("--count must be positive")
    if archive_path.stat().st_size != UPSTREAM_CORE_BYTES:
        raise ValueError("DocLayNet core archive byte size differs from frozen identity")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError("Raw preparation output must be absent or empty")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=output_root.parent)
    )
    page_root = staging / "pages"
    page_root.mkdir()
    temporary_manifest = staging / ".selected.jsonl"
    selected: list[dict[str, Any]] = []
    content_hashes: set[str] = set()
    try:
        with zipfile.ZipFile(archive_path) as archive:
            coco = _load_train(archive)
            groups = _candidate_groups(coco)
            with temporary_manifest.open("w", encoding="utf-8") as manifest:
                for candidate in _round_robin(groups):
                    member = f"PNG/{candidate['file_name']}"
                    try:
                        payload = archive.read(member)
                    except KeyError:
                        continue
                    image_sha256 = hashlib.sha256(payload).hexdigest()
                    if image_sha256 in content_hashes:
                        continue
                    decoded = cv2.imdecode(
                        np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if decoded is None or decoded.shape[:2] != (1025, 1025):
                        continue
                    content_hashes.add(image_sha256)
                    ordinal = len(selected) + 1
                    annotations = candidate["annotations"]
                    record = {
                        "ordinal": ordinal,
                        "split": "train",
                        "image_id": int(candidate["id"]),
                        "file_name": str(candidate["file_name"]),
                        "relative_path": f"pages/{candidate['file_name']}",
                        "source_uri": f"{UPSTREAM_CORE_URL}#{member}",
                        "image_sha256": image_sha256,
                        "width": int(candidate["width"]),
                        "height": int(candidate["height"]),
                        "doc_category": str(candidate["doc_category"]),
                        "collection": str(candidate["collection"]),
                        "doc_name": str(candidate["doc_name"]),
                        "page_no": int(candidate["page_no"]),
                        "annotations": annotations,
                        "annotations_sha256": annotation_digest(annotations),
                    }
                    destination = page_root / str(candidate["file_name"])
                    with destination.open("xb") as page_handle:
                        page_handle.write(payload)
                    manifest.write(
                        json.dumps(
                            record,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    selected.append(record)
                    if len(selected) == count:
                        break
        if len(selected) != count:
            raise ValueError(f"only {len(selected)} valid unique train pages available")
        os.rename(temporary_manifest, staging / f"selected_{count}.jsonl")
        category_counts = collections.Counter(
            record["doc_category"] for record in selected
        )
        report = {
            "schema_version": "task239-raw-selection/1",
            "upstream": {
                "url": UPSTREAM_CORE_URL,
                "bytes": UPSTREAM_CORE_BYTES,
                "etag": UPSTREAM_CORE_ETAG,
                "member": "COCO/train.json",
            },
            "selection": {
                "algorithm": (
                    "category round-robin in fixed DOCUMENT_CATEGORIES order; "
                    "within category ascending page-hash filename"
                ),
                "requested": count,
                "selected": len(selected),
                "unique_image_ids": len({item["image_id"] for item in selected}),
                "unique_file_names": len({item["file_name"] for item in selected}),
                "unique_image_sha256": len(content_hashes),
                "category_counts": dict(sorted(category_counts.items())),
            },
        }
        report_path = staging / "selection-report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if output_root.exists():
            output_root.rmdir()
        os.rename(staging, output_root)
        return report
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1200)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output_root, args.count), indent=2))


if __name__ == "__main__":
    main()
