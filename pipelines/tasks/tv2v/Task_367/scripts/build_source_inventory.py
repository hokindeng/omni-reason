#!/usr/bin/env python3
"""Build Task 367's exact local or immutable-S3 Raw source inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import PipelineError, canonical_sha256, sha256_file, write_json  # noqa: E402


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PipelineError(f"JSON root must be an object: {path}")
    return payload


def _expected_video_names(splits_path: Path) -> list[str]:
    payload = _load_json(splits_path)
    if set(payload) != {"train", "test"}:
        raise PipelineError("splits.json must contain exactly train and test")
    train = payload["train"]
    test = payload["test"]
    if not isinstance(train, list) or not isinstance(test, list):
        raise PipelineError("split values must be arrays")
    names = [*train, *test]
    if len(train) != 138 or len(test) != 98 or len(names) != DEFAULT_CONFIG.expected_source_videos:
        raise PipelineError("official PersonPath22 split census differs")
    if len(set(names)) != len(names):
        raise PipelineError("official PersonPath22 splits overlap or contain duplicates")
    for name in names:
        if not isinstance(name, str):
            raise PipelineError("split video names must be strings")
        DEFAULT_CONFIG._validate_video_name(name)
    return sorted(names)


def _expected_objects(raw_root: Path, video_names: list[str]) -> list[tuple[str, Path]]:
    objects: list[tuple[str, Path]] = []
    for video_name in video_names:
        objects.append((f"videos/{video_name}", raw_root / "videos" / video_name))
        for modality in ("visible", "amodal"):
            key = f"annotations/anno_{modality}_2022/{video_name}.json"
            objects.append((key, raw_root / key))
    for modality in ("visible", "amodal"):
        key = f"annotations/anno_{modality}_2022.json"
        objects.append((key, raw_root / key))
    objects.append(("metadata/splits.json", raw_root / "metadata" / "splits.json"))
    return sorted(objects)


def _load_s3_receipt(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    payload = _load_json(path)
    if payload.get("schema_version") != "task-367-s3-head-receipt/1":
        raise PipelineError("S3 receipt schema differs")
    if payload.get("raw_s3_prefix") != DEFAULT_CONFIG.raw_s3_prefix:
        raise PipelineError("S3 receipt Raw prefix differs")
    rows = payload.get("objects")
    if not isinstance(rows, list):
        raise PipelineError("S3 receipt objects must be an array")
    by_key: dict[str, dict[str, Any]] = {}
    required = {
        "key",
        "size_bytes",
        "sha256",
        "version_id",
        "etag",
        "server_side_encryption",
        "owner_tag",
    }
    for row in rows:
        if not isinstance(row, dict) or set(row) != required:
            raise PipelineError("S3 receipt object fields differ")
        key = row["key"]
        if not isinstance(key, str) or key in by_key:
            raise PipelineError("S3 receipt contains an invalid or duplicate key")
        by_key[key] = row
    return by_key


def build_source_inventory(
    raw_root: Path,
    *,
    s3_receipt_path: Path | None = None,
) -> dict[str, Any]:
    raw_root = raw_root.resolve()
    splits_path = raw_root / "metadata" / "splits.json"
    if not splits_path.is_file() or splits_path.is_symlink():
        raise PipelineError(f"official splits file is missing or unsafe: {splits_path}")
    video_names = _expected_video_names(splits_path)
    expected_objects = _expected_objects(raw_root, video_names)
    missing = [key for key, path in expected_objects if not path.is_file() or path.is_symlink()]
    if missing:
        raise PipelineError(
            f"Raw source is incomplete: {len(missing)} required object(s) missing; first={missing[:10]}"
        )
    s3_rows = _load_s3_receipt(s3_receipt_path)
    if s3_rows and set(s3_rows) != {key for key, _ in expected_objects}:
        raise PipelineError("S3 receipt key set differs from the exact 711-object Raw contract")

    rows: list[dict[str, Any]] = []
    total_bytes = 0
    for key, path in expected_objects:
        size = path.stat().st_size
        if size <= 0:
            raise PipelineError(f"Raw object is empty: {key}")
        digest = sha256_file(path)
        total_bytes += size
        receipt = s3_rows.get(key)
        if receipt is not None:
            if (receipt["size_bytes"], receipt["sha256"]) != (size, digest):
                raise PipelineError(f"S3 receipt bytes differ from local Raw: {key}")
            if (
                not receipt["version_id"]
                or not receipt["etag"]
                or receipt["server_side_encryption"] != "AES256"
                or receipt["owner_tag"] != "task-owner"
            ):
                raise PipelineError(f"S3 receipt lacks immutable identity or required controls: {key}")
        rows.append(
            {
                "key": key,
                "uri": f"{DEFAULT_CONFIG.raw_s3_prefix}{key}",
                "size_bytes": size,
                "sha256": digest,
                "version_id": receipt["version_id"] if receipt else None,
                "etag": receipt["etag"] if receipt else None,
                "server_side_encryption": receipt["server_side_encryption"] if receipt else None,
                "owner_tag": receipt["owner_tag"] if receipt else None,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "task-367-source-inventory/1",
        "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name},
        "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
        "state": "immutable-s3" if s3_rows else "local-prestage",
        "video_count": len(video_names),
        "object_count": len(rows),
        "total_bytes": total_bytes,
        "objects": rows,
    }
    if len(rows) != 711:
        raise PipelineError(f"Raw object census is {len(rows)}, expected 711")
    payload["source_inventory_sha256"] = canonical_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--s3-head-receipt", type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise PipelineError(f"refusing to overwrite existing inventory: {args.output}")
        payload = build_source_inventory(args.raw_root, s3_receipt_path=args.s3_head_receipt)
        write_json(args.output, payload)
    except (OSError, ValueError, json.JSONDecodeError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "PASS",
                "state": payload["state"],
                "video_count": payload["video_count"],
                "object_count": payload["object_count"],
                "total_bytes": payload["total_bytes"],
                "source_inventory_sha256": payload["source_inventory_sha256"],
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
