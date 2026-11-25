#!/usr/bin/env python3
"""Summarize Task 135 machine-only exclusions before human dispositions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_PREQUALITY_CANDIDATES,
    WINDOW_FRAMES,
)
from src.pipeline.quality import (  # noqa: E402
    FRAME_METRICS_SCHEMA,
    FramePairMetric,
    evaluate_candidate_machine,
    frozen_thresholds,
)

MACHINE_SUMMARY_SCHEMA = "task-135-machine-quality-upper-bound/2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count Task 135 machine passes before lens/privacy review"
    )
    parser.add_argument("--frame-metrics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    grouped: dict[str, list[FramePairMetric]] = {}
    seen: set[tuple[str, int]] = set()
    row_count = 0
    with args.frame_metrics.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{args.frame_metrics.name}:{line_number}: blank line")
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("frame metric must be an object")
            if payload.get("schema_version") != FRAME_METRICS_SCHEMA:
                raise ValueError("unsupported frame metric schema")
            metric = FramePairMetric.from_dict(payload)
            identity = (metric.candidate_key, metric.frame_offset)
            if identity in seen:
                raise ValueError("duplicate candidate/frame metric")
            seen.add(identity)
            grouped.setdefault(metric.candidate_key, []).append(metric)
            row_count += 1
    if len(grouped) != EXPECTED_PREQUALITY_CANDIDATES:
        raise ValueError("frame metrics must cover exactly 700 candidates")
    if row_count != EXPECTED_PREQUALITY_CANDIDATES * WINDOW_FRAMES:
        raise ValueError("frame metrics must contain exactly 42,000 rows")

    candidates: list[dict[str, object]] = []
    reason_counts: Counter[str] = Counter()
    source_machine_pass: Counter[str] = Counter()
    temporal_disposition_counts: Counter[str] = Counter()
    output_crop_fraction_counts: Counter[str] = Counter()
    similarity_frame_count = 0
    similarity_candidate_count = 0
    translation_frame_count = 0
    translation_candidate_count = 0
    for candidate_key, metrics in grouped.items():
        dataset = candidate_key.split("/", 1)[0]
        if dataset not in {"SDSD", "DID"}:
            raise ValueError("unsupported candidate dataset")
        ordered = sorted(metrics, key=lambda item: item.frame_offset)
        if [metric.frame_offset for metric in ordered] != list(range(WINDOW_FRAMES)):
            raise ValueError(f"{candidate_key}: incomplete frame coverage")
        evaluation = evaluate_candidate_machine(
            candidate_key,
            dataset,
            ordered,
            None,
            require_normal_exposure=False,
        )
        reasons = list(evaluation.exclusion_reasons)
        machine_pass = not reasons
        source_machine_pass[dataset] += machine_pass
        reason_counts.update(reasons)
        temporal_disposition_counts.update(
            [evaluation.temporal_alignment_disposition]
        )
        output_crop_fraction_counts.update(
            [f"{evaluation.output_crop_fraction:.2f}"]
        )
        similarity_frame_count += len(evaluation.similarity_frame_offsets)
        similarity_candidate_count += bool(evaluation.similarity_frame_offsets)
        translation_frame_count += len(evaluation.translation_frame_offsets)
        translation_candidate_count += bool(
            evaluation.translation_frame_offsets
        )
        candidates.append(
            {
                "stable_key": candidate_key,
                "dataset": dataset,
                "machine_status": "pass" if machine_pass else "excluded",
                "machine_exclusion_reasons": reasons,
                "temporal_alignment_disposition": (
                    evaluation.temporal_alignment_disposition
                ),
                "output_crop_fraction": evaluation.output_crop_fraction,
                "similarity_frame_offsets": list(
                    evaluation.similarity_frame_offsets
                ),
                "translation_frame_offsets": list(
                    evaluation.translation_frame_offsets
                ),
            }
        )
    machine_pass_count = sum(row["machine_status"] == "pass" for row in candidates)
    report = {
        "schema_version": MACHINE_SUMMARY_SCHEMA,
        "final_quality_disposition": False,
        "human_lens_dispositions_applied": False,
        "human_privacy_dispositions_applied": False,
        "meaning": (
            "Machine-pass upper bound before responsible-human DID lens and "
            "two-source privacy dispositions"
        ),
        "implementation": [
            {
                "file": "scripts/summarize_machine_quality.py",
                "sha256": _sha256(Path(__file__).resolve()),
            },
            {
                "file": "src/pipeline/quality.py",
                "sha256": _sha256(
                    PIPELINE_ROOT / "src" / "pipeline" / "quality.py"
                ),
            },
            {
                "file": "src/pipeline/config.py",
                "sha256": _sha256(
                    PIPELINE_ROOT / "src" / "pipeline" / "config.py"
                ),
            },
        ],
        "thresholds": frozen_thresholds(),
        "input": {
            "file": args.frame_metrics.name,
            "bytes": args.frame_metrics.stat().st_size,
            "sha256": _sha256(args.frame_metrics),
            "row_count": row_count,
        },
        "prequality_candidate_count": len(candidates),
        "machine_pass_upper_bound": machine_pass_count,
        "machine_excluded_candidate_count": len(candidates) - machine_pass_count,
        "source_machine_pass_upper_bounds": {
            "SDSD": source_machine_pass["SDSD"],
            "DID": source_machine_pass["DID"],
        },
        "temporal_alignment_disposition_counts": {
            disposition: temporal_disposition_counts[disposition]
            for disposition in sorted(temporal_disposition_counts)
        },
        "output_crop_fraction_counts": {
            fraction: output_crop_fraction_counts[fraction]
            for fraction in sorted(output_crop_fraction_counts, reverse=True)
        },
        "similarity_candidate_count": similarity_candidate_count,
        "similarity_frame_count": similarity_frame_count,
        "translation_candidate_count": translation_candidate_count,
        "translation_frame_count": translation_frame_count,
        "machine_exclusion_reason_counts": {
            reason: reason_counts[reason] for reason in sorted(reason_counts)
        },
        "candidates": candidates,
    }
    payload = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _safe_write(args.output, payload)
    print(
        json.dumps(
            {
                "schema_version": MACHINE_SUMMARY_SCHEMA,
                "final_quality_disposition": False,
                "prequality_candidate_count": len(candidates),
                "machine_pass_upper_bound": machine_pass_count,
                "source_machine_pass_upper_bounds": report[
                    "source_machine_pass_upper_bounds"
                ],
                "machine_exclusion_reason_counts": report[
                    "machine_exclusion_reason_counts"
                ],
                "temporal_alignment_disposition_counts": report[
                    "temporal_alignment_disposition_counts"
                ],
                "output_crop_fraction_counts": report[
                    "output_crop_fraction_counts"
                ],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
