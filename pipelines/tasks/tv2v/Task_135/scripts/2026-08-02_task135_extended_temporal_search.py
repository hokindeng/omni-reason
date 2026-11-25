#!/usr/bin/env python3
"""Audit residual SDSD temporal offsets beyond the frozen +/-3 frame radius."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-root", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--temporal", required=True, type=Path)
    parser.add_argument("--sdsd-root", required=True, type=Path)
    parser.add_argument("--radius", default=12, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.radius <= 3 or args.radius >= 30:
        parser.error("--radius must be between 4 and 29")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(f"refusing to overwrite different output: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.task_root))
    sys.path.insert(0, str(args.task_root / "scripts"))

    from measure_spatial_quality import _decode_pair
    from src.pipeline.config import TEMPORAL_OFFSET_SCORE_MARGIN_MIN, WINDOW_FRAMES
    import src.pipeline.temporal as temporal_module

    inventory_payload = json.loads(args.inventory.read_text(encoding="utf-8"))
    candidates = inventory_payload.get("candidates")
    if not isinstance(candidates, list) or any(
        not isinstance(row, dict) or row.get("dataset") != "SDSD"
        for row in candidates
    ):
        raise ValueError("expected one SDSD inventory")
    by_key = {str(row["stable_key"]): row for row in candidates}
    temporal_report = json.loads(args.temporal.read_text(encoding="utf-8"))
    selected_measurements = [
        row
        for row in temporal_report["measurements"]
        if not bool(row["temporal_alignment_indeterminate"])
        and row["best_offset_frames"] not in (None, 0)
    ]
    selected_keys = [str(row["candidate_key"]) for row in selected_measurements]
    if len(selected_keys) != len(set(selected_keys)):
        raise ValueError("duplicate selected candidate key")
    if any(key not in by_key for key in selected_keys):
        raise ValueError("temporal report and inventory differ")

    original_radius = temporal_module.TEMPORAL_OFFSET_RADIUS
    temporal_module.TEMPORAL_OFFSET_RADIUS = args.radius
    rows: list[dict[str, object]] = []
    try:
        for index, old in enumerate(selected_measurements, start=1):
            key = str(old["candidate_key"])
            candidate = by_key[key]
            input_frames = []
            target_frames = []
            errors: list[str] = []
            for frame_offset in range(WINDOW_FRAMES):
                input_frame, target_frame, _, _, frame_errors = _decode_pair(
                    candidate,
                    frame_offset,
                    sdsd_root=args.sdsd_root,
                    did_archive=None,
                    did_name_counts=Counter(),
                )
                errors.extend(frame_errors)
                if input_frame is None or target_frame is None:
                    continue
                input_frames.append(input_frame)
                target_frames.append(target_frame)
            if errors or len(input_frames) != WINDOW_FRAMES:
                raise ValueError(f"{key}: decode failure: {sorted(set(errors))}")
            measurement = temporal_module.measure_temporal_alignment(
                input_frames, target_frames
            )
            cumulative_before = int(
                candidate["temporal_correction"]["applied_target_offset_frames"]
            )
            residual = measurement.best_offset_frames
            cumulative_after = (
                None if residual is None else cumulative_before + residual
            )
            rows.append(
                {
                    "candidate_key": key,
                    "frozen_radius_residual_offset_frames": old[
                        "best_offset_frames"
                    ],
                    "expanded_radius_best_offset_frames": residual,
                    "expanded_radius_runner_up_score": measurement.runner_up_score,
                    "expanded_radius_best_score_margin": measurement.best_score_margin,
                    "expanded_radius_indeterminate": (
                        measurement.temporal_alignment_indeterminate
                    ),
                    "expanded_radius_indeterminate_reason": (
                        measurement.temporal_indeterminate_reason
                    ),
                    "expanded_radius_boundary_saturated": (
                        residual is not None and abs(residual) == args.radius
                    ),
                    "cumulative_offset_before_frames": cumulative_before,
                    "cumulative_offset_after_frames": cumulative_after,
                    "offset_scores": [
                        {
                            "offset_frames": score.offset_frames,
                            "score": score.score,
                            "informative_transition_count": (
                                score.informative_transition_count
                            ),
                        }
                        for score in measurement.offset_scores
                    ],
                }
            )
            print(f"measured {index}/{len(selected_measurements)}: {key}")
    finally:
        temporal_module.TEMPORAL_OFFSET_RADIUS = original_radius

    determinate_rows = [
        row for row in rows if not bool(row["expanded_radius_indeterminate"])
    ]
    output: dict[str, object] = {
        "schema_version": "task-135-extended-temporal-search-audit/1",
        "purpose": (
            "diagnose determinate residual offsets that saturated the frozen "
            "+/-3 frame search after first-pass correction"
        ),
        "decision_scope": "audit_only_not_a_quality_disposition",
        "radius_frames": args.radius,
        "offset_score_margin_min": TEMPORAL_OFFSET_SCORE_MARGIN_MIN,
        "inputs": {
            "inventory": {
                "file": args.inventory.name,
                "sha256": sha256(args.inventory),
            },
            "temporal": {
                "file": args.temporal.name,
                "sha256": sha256(args.temporal),
            },
            "script": {
                "file": Path(__file__).name,
                "sha256": sha256(Path(__file__)),
            },
        },
        "selected_candidate_count": len(rows),
        "expanded_determinate_candidate_count": len(determinate_rows),
        "expanded_indeterminate_candidate_count": len(rows) - len(determinate_rows),
        "expanded_boundary_saturated_candidate_count": sum(
            bool(row["expanded_radius_boundary_saturated"]) for row in rows
        ),
        "residual_offset_counts": dict(
            sorted(
                Counter(
                    str(row["expanded_radius_best_offset_frames"])
                    for row in determinate_rows
                ).items(),
                key=lambda item: int(item[0]),
            )
        ),
        "measurements": rows,
    }
    safe_write(args.output, output)
    print(json.dumps({key: output[key] for key in (
        "selected_candidate_count",
        "expanded_determinate_candidate_count",
        "expanded_indeterminate_candidate_count",
        "expanded_boundary_saturated_candidate_count",
        "residual_offset_counts",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
