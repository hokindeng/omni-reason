#!/usr/bin/env python3
"""Bind a checked Task 37 preinventory to current versioned Raw objects."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_PREFIX, TARGET_SAMPLE_COUNT, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.pipeline import INVENTORY_SCHEMA, SOURCE_FRAME_POLICY, _load_inventory  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
KEY_PREFIX = RAW_PREFIX.removeprefix(f"s3://{BUCKET}/")
PREINVENTORY_SCHEMA = "task37-recorded-regime-preinventory/4"


def _version_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    latest_delete_markers = [
        item
        for item in payload.get("DeleteMarkers", [])
        if item.get("Key", "").startswith(KEY_PREFIX) and item.get("IsLatest")
    ]
    if latest_delete_markers:
        raise ValueError("Task 37 Raw prefix contains current delete markers")
    versions: dict[str, dict[str, Any]] = {}
    for item in payload.get("Versions", []):
        key = item.get("Key", "")
        if not key.startswith(KEY_PREFIX) or not item.get("IsLatest"):
            continue
        if key in versions:
            raise ValueError("Task 37 Raw prefix contains duplicate current keys")
        versions[key] = item
    return versions


def _bind(record: dict[str, Any], versions: dict[str, dict[str, Any]], *, label: str) -> dict[str, Any]:
    relative_key = record.get("relative_key")
    if not isinstance(relative_key, str) or not relative_key:
        raise ValueError(f"{label} relative_key is missing")
    key = KEY_PREFIX + relative_key
    version = versions.get(key)
    if version is None:
        raise ValueError(f"missing current S3 version for {key}")
    if record.get("bytes") != version.get("Size"):
        raise ValueError(f"byte-size mismatch for {key}")
    if not isinstance(record.get("sha256"), str) or len(record["sha256"]) != 64:
        raise ValueError(f"preinventory SHA-256 is invalid for {key}")
    return {
        **record,
        "version_id": version["VersionId"],
        "etag": str(version.get("ETag", "")).strip('"'),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preinventory", type=Path, required=True)
    parser.add_argument("--s3-versions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    value = json.loads(args.preinventory.read_text(encoding="utf-8"))
    if value.get("schema_version") != PREINVENTORY_SCHEMA:
        raise ValueError("unexpected Task 37 preinventory schema")
    if value.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("preinventory task identity mismatch")
    if value.get("raw_prefix") != RAW_PREFIX:
        raise ValueError("preinventory Raw prefix mismatch")
    if value.get("frame_policy") != SOURCE_FRAME_POLICY:
        raise ValueError("preinventory frame policy mismatch")
    sources = value.get("sources")
    if not isinstance(sources, list) or len(sources) != TARGET_SAMPLE_COUNT:
        raise ValueError("preinventory must contain exactly 1,000 selected sources")

    versions = _version_map(json.loads(args.s3_versions.read_text(encoding="utf-8")))
    releases = value.get("source_releases")
    if not isinstance(releases, list) or not releases:
        raise ValueError("preinventory source releases are missing")
    bound_releases = []
    for release in releases:
        bound_releases.append(
            {
                **release,
                "archive": _bind(release["archive"], versions, label="source archive"),
            }
        )

    bound_sources = []
    for source in sources:
        regime = {
            **source["regime"],
            "record": _bind(source["regime"]["record"], versions, label="regime record"),
        }
        frames = []
        for frame in source["input_frames"] + source["target_frames"]:
            frames.append(_bind(frame, versions, label="source frame"))
        bound_sources.append(
            {
                **source,
                "regime": regime,
                "input_frames": frames[:24],
                "target_frames": frames[24:],
            }
        )

    result = {
        **value,
        "schema_version": INVENTORY_SCHEMA,
        "status": "frozen",
        "expected_count": TARGET_SAMPLE_COUNT,
        "selected_raw_frame_count": TARGET_SAMPLE_COUNT * 48,
        "release_counts": dict(
            sorted(Counter(source["release_id"] for source in bound_sources).items())
        ),
        "regime_type_counts": dict(
            sorted(Counter(source["regime"]["type"] for source in bound_sources).items())
        ),
        "split_counts": dict(sorted(Counter(source["split"] for source in bound_sources).items())),
        "source_releases": bound_releases,
        "source_catalog": _bind(value["source_catalog"], versions, label="source catalog"),
        "dataset_card": _bind(value["dataset_card"], versions, label="dataset card"),
        "historical_records": [
            _bind(record, versions, label="historical Raw record")
            for record in value.get("historical_records", [])
        ],
        "sources": bound_sources,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _load_inventory(args.output)
    print(
        json.dumps(
            {
                "schema": "task37-source-inventory-build/4",
                "status": "PASS",
                "sources": len(bound_sources),
                "source_frames": len(bound_sources) * 48,
                "releases": len(bound_releases),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
