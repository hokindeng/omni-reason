#!/usr/bin/env python3
"""Build the frozen Task 276 manifest from an already materialized exact snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import (  # noqa: E402
    DATASET_NAME,
    HF_REVISION,
    VITEX_EXPECTED_RECORDS,
    VITEX_LICENSE,
    VITEX_TARGET_PROVENANCE,
)
from pipeline.pipeline import sha256_file  # noqa: E402
from pipeline.source import load_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.revision != HF_REVISION:
        parser.error(f"--revision must equal {HF_REVISION}")
    metadata_path = args.snapshot_root / "train" / "metadata.jsonl"
    records = load_manifest(
        metadata_path,
        VITEX_EXPECTED_RECORDS,
        normalize_upstream_instruction=True,
    )
    output_rows = []
    for record in records:
        row = dict(record) | {
            "source_kind": "vitex",
            "source_id": record["id"],
            "dataset_name": DATASET_NAME,
            "split": "train",
            "revision": HF_REVISION,
            "license": VITEX_LICENSE,
            "target_provenance": VITEX_TARGET_PROVENANCE,
        }
        for path_field, hash_field, size_field in (
            ("file_name", "input_sha256", "input_bytes"),
            ("edited_video", "target_sha256", "target_bytes"),
            ("mask_video", "mask_sha256", "mask_bytes"),
        ):
            path = args.snapshot_root / "train" / row[path_field]
            if not path.is_file():
                raise SystemExit(f"missing source asset: {row[path_field]}")
            row[hash_field] = sha256_file(path)
            row[size_field] = path.stat().st_size
        output_rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    print(json.dumps({"revision": HF_REVISION, "records": len(output_rows), "manifest_sha256": sha256_file(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
