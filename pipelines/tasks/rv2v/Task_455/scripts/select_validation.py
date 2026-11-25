#!/usr/bin/env python3
"""Select a deterministic risk-oriented Task 455 Gate B cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.source import (  # noqa: E402
    Candidate,
    candidate_as_dict,
    plan_candidates,
    resolve_layout,
    sha256_canonical,
    verify_source_report,
)
from src.pipeline.config import (  # noqa: E402
    MAX_STABLE_TRANSLATION_METRES,
    MAX_STABLE_YAW_RADIANS,
)


def select_risk_candidates(
    candidates: list[Candidate], *, count: int
) -> list[tuple[Candidate, list[str]]]:
    if count < 6 or count > 8:
        raise ValueError("Gate B risk cohort count must be between 6 and 8")
    if len(candidates) < count:
        raise ValueError("eligible candidate count is smaller than the risk cohort")
    reasons: dict[int, list[str]] = {}
    selected_ordinals: list[int] = []

    def record(candidate: Candidate, reason: str, *, select: bool) -> None:
        reasons.setdefault(candidate.ordinal, []).append(reason)
        if (
            select
            and candidate.ordinal not in selected_ordinals
            and len(selected_ordinals) < count
        ):
            selected_ordinals.append(candidate.ordinal)

    def target_frames(candidate: Candidate) -> int:
        return candidate.target_end - candidate.boundary

    metrics = (
        ("shortest_target", min, target_frames),
        ("longest_target", max, target_frames),
        (
            "goal_position_settling_lead_edge",
            max,
            lambda candidate: candidate.goal_position_settled_lead_frames,
        ),
        ("smallest_translation", min, lambda candidate: candidate.translation_metres),
        ("largest_translation", max, lambda candidate: candidate.translation_metres),
        ("smallest_yaw", min, lambda candidate: candidate.yaw_radians),
        ("largest_yaw", max, lambda candidate: candidate.yaw_radians),
        (
            "stability_translation_edge",
            max,
            lambda candidate: candidate.stable_translation_metres,
        ),
        (
            "stability_yaw_edge",
            max,
            lambda candidate: candidate.stable_yaw_radians,
        ),
    )
    metric_candidates: list[tuple[str, Candidate]] = []
    for label, operation, key in metrics:
        tie_break = (
            (lambda item: (key(item), item.ordinal))
            if operation is min
            else (lambda item: (key(item), -item.ordinal))
        )
        candidate = operation(candidates, key=tie_break)
        metric_candidates.append((label, candidate))

    for label, candidate in metric_candidates[:3]:
        record(candidate, label, select=True)

    by_stratum: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        by_stratum.setdefault(candidate.motion_stratum, []).append(candidate)
    for stratum, members in sorted(by_stratum.items()):
        already_selected = [
            candidate for candidate in members if candidate.ordinal in selected_ordinals
        ]
        if already_selected:
            candidate = min(already_selected, key=lambda item: item.ordinal)
        else:
            candidate = max(
                members,
                key=lambda item: (
                    max(
                        item.stable_translation_metres / MAX_STABLE_TRANSLATION_METRES,
                        item.stable_yaw_radians / MAX_STABLE_YAW_RADIANS,
                    ),
                    -item.ordinal,
                ),
            )
        record(candidate, f"stratum:{stratum}", select=True)

    for label, candidate in metric_candidates[3:]:
        if candidate.ordinal in selected_ordinals or len(selected_ordinals) < count:
            record(candidate, label, select=True)

    if len(selected_ordinals) < count:
        ranked = sorted(
            candidates,
            key=lambda item: hashlib.sha256(
                f"task455-gate-b-fill:{item.episode_id}".encode("ascii")
            ).digest(),
        )
        for candidate in ranked:
            if candidate.ordinal not in selected_ordinals:
                record(candidate, "deterministic_fill", select=True)
            if len(selected_ordinals) >= count:
                break

    return sorted(
        (
            (candidate, sorted(reasons[candidate.ordinal]))
            for candidate in candidates
            if candidate.ordinal in selected_ordinals
        ),
        key=lambda item: item[0].ordinal,
    )


def write_new_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        written = 0
        while written < len(payload):
            count = os.write(descriptor, payload[written:])
            if count <= 0:
                raise OSError("short write while creating Gate B selection")
            written += count
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument(
        "--source-report",
        type=Path,
        default=PIPELINE_ROOT / "reference" / "raw-source-v2.json",
    )
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected_report = json.loads(args.source_report.read_text(encoding="utf-8"))
    verify_source_report(args.source_h5.resolve(), expected_report)
    with h5py.File(args.source_h5.resolve(), "r", swmr=True) as handle:
        layout = resolve_layout(handle)
        candidates, _ = plan_candidates(handle, layout)
    selected = select_risk_candidates(candidates, count=args.count)
    report = {
        "schema_version": "task455-gate-b-selection/1",
        "source_census_sha256": expected_report["census_sha256"],
        "count": len(selected),
        "ordinals": [candidate.ordinal for candidate, _ in selected],
        "samples": [
            {"candidate": candidate_as_dict(candidate), "reasons": reasons}
            for candidate, reasons in selected
        ],
    }
    report["selection_sha256"] = sha256_canonical(report)
    write_new_json(args.output.resolve(), report)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
