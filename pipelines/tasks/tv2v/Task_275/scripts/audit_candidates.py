#!/usr/bin/env python3
"""Audit the complete annotation-backed Task 275 candidate contract."""

from __future__ import annotations

import argparse
import faulthandler
import json
import signal
import sys
import tempfile
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.pipeline import TaskPipeline  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    OBJECT_REPAIR,
    PROGRAM,
    CandidateExclusion,
    camera_serial,
    frame_positions,
    load_annotation,
    load_object_catalog,
    load_program_window,
    object_names_for_window,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--temporary-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ordinal", type=int, default=1)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.start_ordinal <= 0:
        raise ValueError("start-ordinal must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    faulthandler.register(signal.SIGUSR1)
    args.temporary_root.mkdir(parents=True, exist_ok=True)
    pipeline = TaskPipeline({"cache_root": args.cache_root})
    start = args.start_ordinal - 1
    stop = None if args.limit is None else start + args.limit
    candidates = pipeline.candidates[start:stop]
    if not candidates:
        raise ValueError("candidate audit shard is empty")
    program_path = pipeline._cache(PROGRAM, args.cache_root / "program.tar")
    catalogue_path = pipeline._cache(
        OBJECT_REPAIR,
        args.cache_root / "object_repair.tar",
    )
    catalogue = load_object_catalog(catalogue_path)
    eligible = []
    excluded = []

    for index, candidate in enumerate(candidates, 1):
        if index == 1 or index % 25 == 0 or index == len(candidates):
            print(
                f"audit {index}/{len(candidates)}",
                file=sys.stderr,
                flush=True,
            )
        with tempfile.TemporaryDirectory(
            prefix="task275-annotation-audit-",
            dir=args.temporary_root,
        ) as temporary:
            annotation_path = pipeline._cache(
                candidate.annotation,
                Path(temporary) / "annotation.pkl",
            )
            annotation = load_annotation(annotation_path)
            try:
                window = load_program_window(
                    program_path,
                    candidate.sequence,
                    annotation,
                    candidate.preferred_program,
                )
                object_names = object_names_for_window(catalogue, window)
                prompt_spec = pipeline._prompt(candidate, window, object_names)
            except CandidateExclusion as exclusion:
                excluded.append(
                    {
                        "ordinal": candidate.ordinal,
                        "sequence": candidate.sequence,
                        "reason": exclusion.reason_code,
                    }
                )
                continue
            serial = camera_serial(
                annotation,
                (
                    candidate.preferred_program.camera_serial
                    if candidate.preferred_program is not None
                    else None
                ),
            )
            positions = frame_positions(annotation, window)
            eligible.append(
                {
                    "ordinal": candidate.ordinal,
                    "sample_id": pipeline._sample_id(candidate),
                    "sequence": candidate.sequence,
                    "camera_serial": serial,
                    "primitive": window.primitive,
                    "interaction_mode": window.interaction_mode,
                    "object_ids": list(window.interacting_object_ids),
                    "object_names": list(object_names),
                    "input_source_positions": list(positions[:config.FRAMES_PER_SIDE]),
                    "target_source_positions": list(positions[config.FRAMES_PER_SIDE:]),
                    "prompt": prompt_spec.text,
                    "selection_reason": window.selection_reason,
                }
            )

    exclusion_counts = Counter(item["reason"] for item in excluded)
    report = {
        "schema": "task275-candidate-audit/1",
        "pipeline_version": config.PIPELINE_VERSION,
        "candidate_count": len(pipeline.candidates),
        "audited_count": len(candidates),
        "first_audited_ordinal": candidates[0].ordinal,
        "last_audited_ordinal": candidates[-1].ordinal,
        "eligible_count": len(eligible),
        "excluded_count": len(excluded),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "eligible": eligible,
        "excluded": excluded,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate_count": report["candidate_count"],
                "eligible_count": report["eligible_count"],
                "excluded_count": report["excluded_count"],
                "exclusion_counts": report["exclusion_counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
