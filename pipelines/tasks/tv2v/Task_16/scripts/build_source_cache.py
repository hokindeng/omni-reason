#!/usr/bin/env python3
"""Build verified full-source Task 16 cache entries on an authorized Mac path."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.cache import (  # noqa: E402
    load_source_cache_entry,
    publish_source_cache_entry,
)
from src.pipeline.mapping import (  # noqa: E402
    CandidateRejected,
    selected_indices,
    sparse_view_count,
)
from src.pipeline.media import retrieve_video  # noqa: E402
from src.pipeline.source import RealEstate10KArchive, SourceCandidate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build exact-ID verified full-source Task 16 cache entries"
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        help="Local exact RealEstate10K.tar.gz; default reads Raw S3",
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument(
        "--num-samples",
        type=int,
        help="Inspect the first N deterministic train inventory members",
    )
    parser.add_argument(
        "--candidate-indices",
        help="Comma-separated one-based deterministic inventory indices",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--result",
        type=Path,
        default=Path("task16_source_cache_acquisition.json"),
    )
    return parser.parse_args()


def selected_ordinals(
    candidate_count: int,
    *,
    num_samples: int | None,
    candidate_indices: set[int] | None,
) -> list[int]:
    if candidate_indices is not None:
        if (
            not candidate_indices
            or min(candidate_indices) < 1
            or max(candidate_indices) > candidate_count
        ):
            raise ValueError(
                "candidate index is outside the deterministic train inventory"
            )
        if num_samples is not None and len(candidate_indices) != num_samples:
            raise ValueError(
                "--num-samples must equal the number of --candidate-indices"
            )
        return sorted(candidate_indices)
    limit = (
        candidate_count if num_samples is None else min(num_samples, candidate_count)
    )
    return list(range(1, limit + 1))


def build_one(candidate: SourceCandidate, cache_root: Path) -> dict[str, object]:
    started = time.monotonic()
    try:
        existing = load_source_cache_entry(cache_root, candidate)
    except CandidateRejected as exc:
        if (cache_root / candidate.video_id).exists():
            return {
                "video_id": candidate.video_id,
                "status": "rejected",
                "reason_codes": list(exc.reason_codes),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        existing = None
    if existing is not None:
        return {
            "video_id": candidate.video_id,
            "status": "already_cached",
            "bytes": existing.bytes,
            "sha256": existing.sha256,
            "format_id": existing.format_id,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    try:
        with tempfile.TemporaryDirectory(
            prefix="task16-source-cache-build-"
        ) as temporary:
            retrieved = retrieve_video(candidate, Path(temporary))
            entry = publish_source_cache_entry(
                cache_root,
                candidate,
                retrieved.path,
                resolved_video_id=retrieved.resolved_video_id,
                format_id=retrieved.format_id,
            )
    except CandidateRejected as exc:
        return {
            "video_id": candidate.video_id,
            "status": "rejected",
            "reason_codes": list(exc.reason_codes),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    return {
        "video_id": candidate.video_id,
        "status": "cached",
        "bytes": entry.bytes,
        "sha256": entry.sha256,
        "format_id": entry.format_id,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def main() -> None:
    args = parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    try:
        candidate_indices = (
            {int(value) for value in args.candidate_indices.split(",")}
            if args.candidate_indices
            else None
        )
    except ValueError as exc:
        raise SystemExit(
            "--candidate-indices must be comma-separated positive integers"
        ) from exc
    if candidate_indices and min(candidate_indices) < 1:
        raise SystemExit(
            "--candidate-indices must be comma-separated positive integers"
        )

    started = time.monotonic()
    inventory_records: list[dict[str, object]] = []
    first_candidate_by_video_id: dict[str, SourceCandidate] = {}
    ordinals_by_video_id: dict[str, list[int]] = {}
    with RealEstate10KArchive(args.archive_path) as archive:
        names = archive.member_names()
        ordinals = selected_ordinals(
            len(names),
            num_samples=args.num_samples,
            candidate_indices=candidate_indices,
        )
        for ordinal in ordinals:
            member_name = names[ordinal - 1]
            clip_id = f"train/{Path(member_name).stem}"
            try:
                candidate = archive.parse_candidate(member_name, ordinal)
                selected_indices(
                    len(candidate.timestamps_us),
                    candidate.timestamps_us[-1] - candidate.timestamps_us[0],
                    sparse_view_count(candidate.clip_id),
                )
            except CandidateRejected as exc:
                inventory_records.append(
                    {
                        "ordinal": ordinal,
                        "clip_id": clip_id,
                        "status": "metadata_ineligible",
                        "reason_codes": list(exc.reason_codes),
                    }
                )
                continue
            first_candidate_by_video_id.setdefault(candidate.video_id, candidate)
            ordinals_by_video_id.setdefault(candidate.video_id, []).append(ordinal)

    source_results: list[dict[str, object]] = []
    candidates = list(first_candidate_by_video_id.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(build_one, candidate, args.cache_root): candidate
            for candidate in candidates
        }
        for completed, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            result = future.result()
            result["ordinals"] = ordinals_by_video_id[str(result["video_id"])]
            source_results.append(result)
            if completed % 10 == 0 or completed == len(futures):
                counts = Counter(str(record["status"]) for record in source_results)
                print(
                    json.dumps(
                        {
                            "completed_unique_sources": completed,
                            "total_unique_sources": len(futures),
                            "counts": dict(sorted(counts.items())),
                            "elapsed_seconds": round(time.monotonic() - started, 3),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    source_results.sort(key=lambda record: min(record["ordinals"]))
    counts = Counter(str(record["status"]) for record in source_results)
    payload = {
        "schema": "task16-source-cache-acquisition/1",
        "inventory_members_selected": len(ordinals),
        "metadata_ineligible": len(inventory_records),
        "unique_metadata_eligible_sources": len(candidates),
        "source_status_counts": dict(sorted(counts.items())),
        "workers": args.workers,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "s3_writes": 0,
        "final_writes": 0,
        "inventory_records": inventory_records,
        "source_records": source_results,
    }
    args.result.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=args.result.parent,
        prefix=".task16-source-cache-result-",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary_result = Path(handle.name)
    os.replace(temporary_result, args.result)
    print(
        json.dumps(
            {
                key: value
                for key, value in payload.items()
                if not key.endswith("_records")
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
