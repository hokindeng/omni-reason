#!/usr/bin/env python3
"""Compare two Task 367 sample roots byte-for-byte without trusting Metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_directories(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("--observed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError(f"refusing to overwrite {args.output}")
        expected_dirs = sample_directories(args.expected)
        observed_dirs = sample_directories(args.observed)
        expected_names = [path.name for path in expected_dirs]
        observed_names = [path.name for path in observed_dirs]
        if not expected_names or observed_names != expected_names:
            raise ValueError("sample directory sets differ")
        rows = []
        for sample_name in expected_names:
            expected_dir = args.expected / sample_name
            observed_dir = args.observed / sample_name
            if sorted(path.name for path in expected_dir.iterdir()) != sorted(FILES):
                raise ValueError(f"expected sample contract differs: {sample_name}")
            if sorted(path.name for path in observed_dir.iterdir()) != sorted(FILES):
                raise ValueError(f"observed sample contract differs: {sample_name}")
            for filename in FILES:
                expected_path = expected_dir / filename
                observed_path = observed_dir / filename
                expected_sha = sha256_file(expected_path)
                observed_sha = sha256_file(observed_path)
                if expected_sha != observed_sha:
                    raise ValueError(f"byte mismatch: {sample_name}/{filename}")
                rows.append(
                    {
                        "key": f"{sample_name}/{filename}",
                        "bytes": expected_path.stat().st_size,
                        "sha256": expected_sha,
                    }
                )
        report = {
            "schema_version": "task-367-byte-reproduction/1",
            "result": "PASS",
            "sample_count": len(expected_names),
            "object_count": len(rows),
            "total_bytes": sum(row["bytes"] for row in rows),
            "objects": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({key: value for key, value in report.items() if key != "objects"}, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
