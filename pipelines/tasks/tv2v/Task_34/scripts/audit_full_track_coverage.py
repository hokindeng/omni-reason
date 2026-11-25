#!/usr/bin/env python3
"""Audit Task 34's complete deterministic Penn window census without inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config as defaults  # noqa: E402
from src.pipeline.pipeline import enumerate_candidates  # noqa: E402


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    observed_sha = sha256_path(args.archive)
    expected_sha = "e3e41bd99deb7b3beb9785f78b209de272bb0fa60ff4432ffa88118907a797de"
    if observed_sha != expected_sha:
        raise ValueError(f"Raw archive SHA differs: {observed_sha}")
    with tarfile.open(args.archive, "r:gz") as archive:
        candidates = enumerate_candidates(archive)
    report = {
        "schema_version": "task34-penn-window-census/2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_sha256": observed_sha,
        "source_sequence_count": len({item.sequence_id for item in candidates}),
        "raw_window_candidate_count": defaults.RAW_WINDOW_CANDIDATE_COUNT,
        "selected_window_count": len(candidates),
        "unique_source_window_count": len({item.source_id for item in candidates}),
        "full_64_frame_window_count": sum(item.frame_count == defaults.WINDOW_SIZE for item in candidates),
        "native_short_window_count": sum(item.frame_count < defaults.WINDOW_SIZE for item in candidates),
        "tail_aligned_window_count": sum(item.tail_aligned for item in candidates),
        "bbox_tail_repair_sequences": sorted({
            item.sequence_id for item in candidates if item.bbox_tail_repaired
        }),
        "bbox_tail_repair_selected_window_count": sum(
            item.bbox_tail_repaired for item in candidates
        ),
        "first_source_window_id": candidates[0].source_id,
        "last_source_window_id": candidates[-1].source_id,
        "window_size_max_frames": defaults.WINDOW_SIZE,
        "window_stride_frames": defaults.STRIDE,
        "window_selection_salt": defaults.WINDOW_SELECTION_SALT,
    }
    expected = {
        "source_sequence_count": 2326,
        "selected_window_count": 3386,
        "unique_source_window_count": 3386,
        "full_64_frame_window_count": 1942,
        "native_short_window_count": 1444,
        "tail_aligned_window_count": 507,
        "bbox_tail_repair_sequences": ["1154", "1865"],
        "bbox_tail_repair_selected_window_count": 2,
        "first_source_window_id": "0001:frames=000001-000064",
        "last_source_window_id": "2326:frames=000001-000052",
    }
    if any(report[key] != value for key, value in expected.items()):
        raise ValueError(f"Penn window census differs: expected={expected}, observed={report}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
