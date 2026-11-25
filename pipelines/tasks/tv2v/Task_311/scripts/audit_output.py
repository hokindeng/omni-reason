#!/usr/bin/env python3
"""Audit Task 311 packages and prove completed resume is a zero-write no-op."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import NExTQASource, PipelineConfig, Task311Pipeline  # noqa: E402
from src.pipeline.composite_raw import load_inventory  # noqa: E402
from src.pipeline.config import EXPECTED_SAMPLE_FILES  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_same_or_fail(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different audit: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def parse_indices(value: str) -> tuple[int, ...]:
    result = tuple(sorted(int(item.strip()) for item in value.split(",") if item.strip()))
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise ValueError("sample indices must be unique non-negative integers")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sample-indices", type=parse_indices, required=True)
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--source-screening", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        raw_inventory_path=(
            None if args.raw_inventory is None else args.raw_inventory.resolve()
        ),
        source_screening_path=(
            None if args.source_screening is None else args.source_screening.resolve()
        ),
        formal=args.formal,
        require_official_counts=not args.allow_fixture_counts,
    )
    raw_inventory = (
        None
        if config.raw_inventory_path is None
        else load_inventory(config.raw_inventory_path)
    )
    screening = (
        None
        if config.source_screening_path is None
        else load_source_screening(
            config.source_screening_path,
            raw_inventory=raw_inventory,
        )
    )
    source = NExTQASource(
        config.dataset_root,
        require_official_counts=config.require_official_counts,
        require_media=False,
        source_screening=screening,
    )
    pipeline = Task311Pipeline(config, source)
    selected = pipeline.select(
        pipeline.candidates(), sample_indices=args.sample_indices
    )
    before = {
        candidate.sample_id: {
            name: (
                (config.output_root / candidate.sample_id / name).stat().st_size,
                (config.output_root / candidate.sample_id / name).stat().st_mtime_ns,
                sha256_file(config.output_root / candidate.sample_id / name),
            )
            for name in sorted(EXPECTED_SAMPLE_FILES)
        }
        for candidate in selected
    }
    report = pipeline.audit_outputs(selected)
    resume = pipeline.generate(selected)
    if any(result["status"] != "SKIPPED_EXACT" for result in resume):
        raise ValueError("Completed resume was not an exact no-op")
    for candidate in selected:
        for name, expected in before[candidate.sample_id].items():
            path = config.output_root / candidate.sample_id / name
            actual = (path.stat().st_size, path.stat().st_mtime_ns, sha256_file(path))
            if actual != expected:
                raise ValueError(f"Resume changed {candidate.sample_id}/{name}")
    report["resume_noop"] = {
        "status": "PASS",
        "skipped_exact": len(resume),
        "created": 0,
        "changed_files": 0,
    }
    payload = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"
    write_same_or_fail(args.output.resolve(), payload)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "schema",
                    "status",
                    "formal",
                    "generation_commit",
                    "sample_count",
                    "object_count",
                    "byte_count",
                    "inventory_sha256",
                    "audit_sha256",
                    "resume_noop",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
