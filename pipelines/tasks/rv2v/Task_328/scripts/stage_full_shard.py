#!/usr/bin/env python3
"""Download and verify only the immutable Raw videos required by one Full shard."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any

from generate import validate_selection


SOURCE_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_328_robot_object_contact_slip_correction_data-pipeline/upstream/"
    "2376c2eb477685ac5da47d3b634fbed31c0ccef5/"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_one(item: tuple[str, dict[str, Any]], *, destination: Path) -> dict[str, Any]:
    relative, identity = item
    posix = PurePosixPath(relative)
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
        raise ValueError(f"unsafe source path: {relative}")
    path = destination.joinpath(*posix.parts)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        if temporary.exists():
            temporary.unlink()
        subprocess.run(
            [
                "aws",
                "s3",
                "cp",
                "--only-show-errors",
                SOURCE_PREFIX + relative,
                str(temporary),
            ],
            check=True,
            timeout=1_800,
        )
        temporary.rename(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"staged source is not a regular file: {relative}")
    if path.stat().st_size != identity["bytes"] or sha256_file(path) != identity["sha256"]:
        raise ValueError(f"staged source identity differs: {relative}")
    return {"path": relative, "bytes": identity["bytes"], "sha256": identity["sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sample-start", type=int, required=True)
    parser.add_argument("--sample-stop", type=int, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    samples = validate_selection(selection)
    if not 0 <= args.sample_start < args.sample_stop <= len(samples):
        raise ValueError("stage sample range is outside the validated selection")
    identities: dict[str, dict[str, Any]] = {}
    for sample in samples[args.sample_start : args.sample_stop]:
        for identity in sample["source_assets"].values():
            previous = identities.setdefault(identity["path"], identity)
            if previous != identity:
                raise ValueError(f"source identity collision: {identity['path']}")
    args.destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(
            pool.map(
                lambda item: stage_one(item, destination=args.destination),
                sorted(identities.items()),
            )
        )
    report = {
        "schema": "task328-full-source-stage/1",
        "sample_range": [args.sample_start, args.sample_stop],
        "source_object_count": len(records),
        "source_bytes": sum(record["bytes"] for record in records),
        "objects": records,
        "pass": True,
    }
    encoded = (json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if args.receipt.exists() and args.receipt.read_bytes() != encoded:
        raise ValueError("existing source stage receipt differs")
    if not args.receipt.exists():
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_bytes(encoded)
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_range": report["sample_range"],
                "source_objects": len(records),
                "source_bytes": report["source_bytes"],
                "receipt_sha256": hashlib.sha256(encoded).hexdigest(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
