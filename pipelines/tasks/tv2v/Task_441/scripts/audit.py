#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata_set  # noqa: E402
from src.pipeline.pipeline import FOUR_FILES, _validate_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Task 441 four-file samples")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    directories = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if len(directories) != args.expected_count:
        raise ValueError(
            f"sample count mismatch: expected {args.expected_count}, got {len(directories)}"
        )
    payload_bytes = 0
    band_axes: dict[str, int] = {}
    sample_ids: list[str] = []
    for directory in directories:
        metadata = _validate_sample(directory, args.expected_commit)
        payload_bytes += sum((directory / name).stat().st_size for name in FOUR_FILES)
        axis = str(metadata["optional"]["band_axis"])
        band_axes[axis] = band_axes.get(axis, 0) + 1
        sample_ids.append(directory.name)
    metadata_audit = validate_metadata_set(
        [directory / "metadata.json" for directory in directories],
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    result = {
        "schema": "task441-output-audit/1",
        "status": "PASS",
        "sample_count": len(directories),
        "four_file_object_count": len(directories) * 4,
        "payload_bytes": payload_bytes,
        "band_axes": band_axes,
        "sample_ids": sample_ids,
        "metadata_audit": metadata_audit,
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
