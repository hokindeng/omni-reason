#!/usr/bin/env python3
"""Independently audit an already-generated local Task 309 sample set."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline import PipelineConfig, Task309Pipeline, VidORSource  # noqa: E402


def indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def hash_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument(
        "--video-archive-name",
        action="append",
        dest="video_archive_names",
        required=True,
    )
    parser.add_argument("--raw-source-receipt", type=Path, required=True)
    parser.add_argument("--sample-indices", type=indices, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.sample_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        video_archive_names=tuple(args.video_archive_names),
        raw_source_receipt=args.raw_source_receipt.resolve(),
        formal=True,
        require_official_counts=not args.allow_fixture_counts,
    )
    source = VidORSource(
        config.dataset_root,
        require_official_counts=config.require_official_counts,
    )
    pipeline = Task309Pipeline(config, source)
    if pipeline.generation_commit != args.expected_commit:
        raise ValueError("Expected commit differs from the clean audit checkout HEAD")
    selected = pipeline.select(
        pipeline.candidates(),
        sample_indices=args.sample_indices,
    )
    expected_ids = {candidate.sample_id for candidate in selected}
    actual_ids = {
        path.name for path in config.output_root.iterdir() if path.is_dir()
    }
    if actual_ids != expected_ids:
        raise ValueError(
            f"Sample directory set differs; missing={sorted(expected_ids-actual_ids)}, "
            f"unexpected={sorted(actual_ids-expected_ids)}"
        )
    results = []
    fingerprints: set[str] = set()
    sources: set[str] = set()
    payload_count = payload_bytes = 0
    for candidate in selected:
        result = pipeline.generate_one(candidate)
        if result["status"] != "SKIPPED_EXACT":
            raise ValueError("Audit must not create or modify a sample")
        sample = config.output_root / candidate.sample_id
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=args.expected_commit,
            require_1_2=True,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in sources:
            raise ValueError("Duplicate sample fingerprint or source ID")
        fingerprints.add(fingerprint)
        sources.add(source_id)
        files = {}
        for name in sorted(path.name for path in sample.iterdir()):
            facts = hash_file(sample / name)
            files[name] = facts
            payload_count += 1
            payload_bytes += facts["bytes"]
        results.append(
            {
                "ordinal": candidate.ordinal,
                "sample_id": candidate.sample_id,
                "source_sample_id": source_id,
                "sample_fingerprint": fingerprint,
                "files": files,
                "media": result["media"],
                "status": "PASS",
            }
        )
    report: dict[str, Any] = {
        "schema": "task309-output-audit/1",
        "status": "PASS",
        "generation_commit": args.expected_commit,
        "candidate_inventory_sha256": source.inventory_report()["inventory_sha256"],
        "raw_source_receipt_sha256": pipeline.raw_source_receipt[
            "receipt_sha256"
        ],
        "video_archive_names": sorted(args.video_archive_names),
        "sample_count": len(results),
        "sample_ids": [item["sample_id"] for item in results],
        "candidate_ordinals": [item["ordinal"] for item in results],
        "payload_object_count": payload_count,
        "payload_bytes": payload_bytes,
        "unique_fingerprint_count": len(fingerprints),
        "unique_source_count": len(sources),
        "resume_status": "SKIPPED_EXACT",
        "outside_overlay_identity": True,
        "relation_boundary_tolerance_frames": 0,
        "results": results,
    }
    report["audit_sha256"] = hashlib.sha256(
        json.dumps(
            report,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    output = args.output.resolve()
    if output.exists() and output.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite a different output audit: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        output.write_bytes(payload)
    print(json.dumps({
        "status": "PASS",
        "sample_count": len(results),
        "payload_object_count": payload_count,
        "payload_bytes": payload_bytes,
        "audit_sha256": report["audit_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
