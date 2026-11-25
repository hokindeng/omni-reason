#!/usr/bin/env python3
"""Audit Task 308 packages against source GT and prove resume is a no-op."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import PipelineConfig, RepCountSource, Task308Pipeline  # noqa: E402
from src.pipeline.config import EXPECTED_SAMPLE_FILES  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def write_same_or_fail(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def parse_indices(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    result = tuple(sorted(int(item.strip()) for item in value.split(",") if item.strip()))
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise ValueError("sample indices must be unique non-negative integers")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--sample-indices")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.expected_count <= 0:
        raise ValueError("expected-count must be positive")
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        formal=args.formal,
        require_official_count=not args.allow_fixture_counts,
    )
    source = RepCountSource(
        config.dataset_root,
        require_official_count=config.require_official_count,
    )
    pipeline = Task308Pipeline(config, source)
    candidates = pipeline.candidates()
    requested = parse_indices(args.sample_indices)
    if requested is None:
        selected_dirs = sorted(
            path for path in config.output_root.iterdir() if path.is_dir()
        )
        selected_ids = {path.name for path in selected_dirs}
        selected = tuple(
            candidate for candidate in candidates if candidate.sample_id in selected_ids
        )
        if {candidate.sample_id for candidate in selected} != selected_ids:
            raise ValueError("Output root contains a noncanonical sample directory")
    else:
        selected = pipeline.select(candidates, sample_indices=requested)
    if len(selected) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} samples; selected {len(selected)}"
        )
    rows = []
    before: dict[str, dict[str, tuple[int, int, str]]] = {}
    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    for candidate in selected:
        source_media, frames, indices, cycles = pipeline._facts(candidate)
        metadata = pipeline._metadata(
            candidate,
            source_media,
            frames,
            indices,
            cycles,
        )
        destination = config.output_root / candidate.sample_id
        result = pipeline._validate_existing(destination, metadata, cycles, frames)
        if result["status"] != "SKIPPED_EXACT":
            raise ValueError("Existing-sample validator returned an unexpected state")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"Duplicate logical fingerprint: {fingerprint}")
        if candidate.source_sample_id in source_ids:
            raise ValueError(f"Duplicate source video: {candidate.source_sample_id}")
        fingerprints.add(fingerprint)
        source_ids.add(candidate.source_sample_id)
        files = {}
        before[candidate.sample_id] = {}
        for name in sorted(EXPECTED_SAMPLE_FILES):
            path = destination / name
            digest = sha256_file(path)
            stat = path.stat()
            files[name] = {"bytes": stat.st_size, "sha256": digest}
            before[candidate.sample_id][name] = (
                stat.st_size,
                stat.st_mtime_ns,
                digest,
            )
        rows.append(
            {
                "sample_id": candidate.sample_id,
                "ordinal": candidate.ordinal,
                "source_sample_id": candidate.source_sample_id,
                "split": candidate.split,
                "action_class": candidate.action_class,
                "canonical_action_class": candidate.canonical_action_class,
                "total_repetitions": len(cycles),
                "output_frames": frames,
                "logical_fingerprint": fingerprint,
                "counter_gt_alignment": result["media"]["counter_gt_alignment"],
                "max_outside_overlay_rgb_error": result["media"][
                    "max_outside_overlay_rgb_error"
                ],
                "max_target_render_rgb_error": result["media"][
                    "max_target_render_rgb_error"
                ],
                "files": files,
            }
        )
    resume_results = pipeline.generate(selected)
    if any(result["status"] != "SKIPPED_EXACT" for result in resume_results):
        raise ValueError("Completed resume was not an exact no-op")
    for candidate in selected:
        destination = config.output_root / candidate.sample_id
        for name, expected in before[candidate.sample_id].items():
            path = destination / name
            stat = path.stat()
            current = (stat.st_size, stat.st_mtime_ns, sha256_file(path))
            if current != expected:
                raise ValueError(
                    f"Resume changed existing object: {candidate.sample_id}/{name}"
                )
    inventory = [
        {
            "path": f"{row['sample_id']}/{name}",
            **facts,
        }
        for row in rows
        for name, facts in sorted(row["files"].items())
    ]
    report = {
        "schema": "task308-output-audit/1",
        "status": "PASS",
        "formal": args.formal,
        "generation_commit": pipeline.generation_commit,
        "source_inventory_sha256": pipeline.inventory_report()["inventory_sha256"],
        "sample_count": len(rows),
        "object_count": len(inventory),
        "byte_count": sum(item["bytes"] for item in inventory),
        "split_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "canonical_action_counts": dict(
            sorted(Counter(row["canonical_action_class"] for row in rows).items())
        ),
        "total_repetitions": sum(row["total_repetitions"] for row in rows),
        "resume_noop": {
            "status": "PASS",
            "skipped_exact": len(resume_results),
            "created": 0,
            "changed_files": 0,
        },
        "rows": rows,
        "inventory": inventory,
        "inventory_sha256": hashlib.sha256(canonical_bytes(inventory)).hexdigest(),
    }
    report["audit_sha256"] = hashlib.sha256(canonical_bytes(report)).hexdigest()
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
                    "total_repetitions",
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
    except (FileExistsError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
