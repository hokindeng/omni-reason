#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.full_design import validate_full_source_lock  # noqa: E402


def verify_object(arguments: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    raw_root, expected = arguments
    path = Path(raw_root) / expected["path"]
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise ValueError(f"missing or size-drifted Full source object: {expected['path']}")
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected["md5_hex"]:
        raise ValueError(f"MD5 drift for Full source object: {expected['path']}")
    return {
        "path": expected["path"],
        "bytes": expected["bytes"],
        "generation": expected["generation"],
        "md5_hex": expected["md5_hex"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source_lock = json.loads(args.source_lock.read_text(encoding="utf-8"))
    validate_full_source_lock(source_lock)
    work = [(str(args.raw_root), item) for item in source_lock["gcs_objects"]]
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for complete, record in enumerate(executor.map(verify_object, work, chunksize=1), 1):
            records.append(record)
            if complete % 100 == 0:
                print(json.dumps({"verified": complete, "total": len(work)}), flush=True)
    value = {
        "schema_version": "rv2v-task383-full-local-source-verification/1",
        "source_lock_digest": source_lock["source_lock_digest"],
        "status": "PASS",
        "object_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "objects": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value[key] for key in value if key != "objects"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
