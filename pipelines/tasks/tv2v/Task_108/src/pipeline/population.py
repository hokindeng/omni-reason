"""Deterministic full-population audit for Task 108."""

from __future__ import annotations

import copy
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import config as defaults


# MOT17 train sequence dimensions. The retained Raw mirror contains the original
# frames but not seqinfo.ini, so these stable source properties are explicit.
SEQUENCE_DIMENSIONS = {
    "MOT17-02": (1920, 1080),
    "MOT17-04": (1920, 1080),
    "MOT17-05": (640, 480),
    "MOT17-09": (1920, 1080),
    "MOT17-10": (1920, 1080),
    "MOT17-11": (1920, 1080),
    "MOT17-13": (1920, 1080),
}

TERMINAL_REASON_ORDER = (
    "low_visibility",
    "image_boundary",
    "other_pedestrian_overlap",
    "low_motion_or_current_future_overlap",
)

AUDIT_SCHEMA = "task108-population-audit/2"
AUDIT_ORDERING = "sequence, track_id, raw_frame_start"

CANDIDATE_ID_PATTERN = re.compile(
    r"^train/(?P<sequence>MOT17-\d+):track-(?P<track_id>\d+):"
    r"input-(?P<start>\d+)-(?P<input_end>\d+):"
    r"output-(?P<output_start>\d+)-(?P<output_end>\d+):"
    r"horizon-(?P<horizon>\d+)$"
)


def _candidate_fields(candidate_id: str) -> dict[str, str]:
    match = CANDIDATE_ID_PATTERN.fullmatch(candidate_id)
    if not match:
        raise ValueError(f"Malformed eligible candidate ID: {candidate_id}")
    fields = match.groupdict()
    start = int(fields["start"])
    if (
        fields["sequence"] not in SEQUENCE_DIMENSIONS
        or int(fields["input_end"]) != start + defaults.INPUT_FRAME_COUNT - 1
        or int(fields["output_start"]) != start
        or int(fields["output_end"]) != start + defaults.TARGET_FRAME_COUNT - 1
        or int(fields["horizon"]) != defaults.FUTURE_HORIZON_RAW_FRAMES
    ):
        raise ValueError(
            f"Annotation-eligible candidate window is inconsistent: {candidate_id}"
        )
    return fields


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _window_all(values: np.ndarray, width: int) -> np.ndarray:
    if len(values) < width:
        return np.zeros(0, dtype=bool)
    failures = np.concatenate(([0], np.cumsum(~values)))
    return (failures[width:] - failures[:-width]) == 0


def _load_pedestrians(gt_path: Path) -> tuple[list[dict], int]:
    table = pq.read_table(gt_path)
    columns = table.to_pydict()
    rows: list[dict] = []
    for index in range(table.num_rows):
        if (
            int(columns["class_id"][index]) != 1
            or float(columns["conf"][index]) != 1.0
        ):
            continue
        rows.append(
            {
                "sequence": str(columns["sequence"][index]),
                "frame": int(columns["frame"][index]),
                "track_id": int(columns["track_id"][index]),
                "x": float(columns["bbox_left"][index]),
                "y": float(columns["bbox_top"][index]),
                "w": float(columns["bbox_width"][index]),
                "h": float(columns["bbox_height"][index]),
                "visibility": float(columns["visibility"][index]),
                "max_other_iou": 0.0,
            }
        )
    return rows, table.num_rows


def _assign_maximum_other_ious(rows: list[dict]) -> None:
    by_frame: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        by_frame[(row["sequence"], row["frame"])].append(row)
    for group in by_frame.values():
        if len(group) < 2:
            continue
        x = np.asarray([row["x"] for row in group], dtype=float)
        y = np.asarray([row["y"] for row in group], dtype=float)
        w = np.asarray([row["w"] for row in group], dtype=float)
        h = np.asarray([row["h"] for row in group], dtype=float)
        x2, y2 = x + w, y + h
        intersection_width = np.maximum(
            0.0,
            np.minimum(x2[:, None], x2[None, :])
            - np.maximum(x[:, None], x[None, :]),
        )
        intersection_height = np.maximum(
            0.0,
            np.minimum(y2[:, None], y2[None, :])
            - np.maximum(y[:, None], y[None, :]),
        )
        intersection = intersection_width * intersection_height
        area = w * h
        union = area[:, None] + area[None, :] - intersection
        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection),
            where=union > 0,
        )
        np.fill_diagonal(iou, 0.0)
        for row, maximum in zip(group, iou.max(axis=1)):
            row["max_other_iou"] = float(maximum)


def _candidate_id(sequence: str, track_id: int, start: int) -> str:
    input_end = start + defaults.INPUT_FRAME_COUNT - 1
    target_end = start + defaults.TARGET_FRAME_COUNT - 1
    return (
        f"train/{sequence}:track-{track_id}:input-{start}-{input_end}:"
        f"output-{start}-{target_end}:horizon-{defaults.FUTURE_HORIZON_RAW_FRAMES}"
    )


def _representative_eligible_candidates(candidates: list[dict]) -> list[dict]:
    """Choose one deterministic near-threshold candidate per annotation-eligible sequence."""
    by_sequence: dict[str, list[dict]] = defaultdict(list)
    for candidate in candidates:
        by_sequence[str(candidate["sequence"])].append(candidate)

    representatives: list[dict] = []
    for sequence, sequence_candidates in sorted(by_sequence.items()):
        ranked: list[tuple[float, str, str, dict]] = []
        for candidate in sequence_candidates:
            metrics = candidate["metrics"]
            margins = {
                "minimum_visibility": (
                    metrics["minimum_visibility"] - defaults.MINIMUM_VISIBILITY
                ),
                "minimum_bbox_visible_fraction": (
                    metrics["minimum_bbox_visible_fraction"]
                    - defaults.MINIMUM_BBOX_VISIBLE_FRACTION
                ),
                "maximum_other_pedestrian_iou": (
                    0.05 - metrics["maximum_other_pedestrian_iou"]
                ),
                "minimum_normalized_future_displacement": (
                    metrics["minimum_normalized_future_displacement"]
                    - defaults.MINIMUM_NORMALIZED_FUTURE_DISPLACEMENT
                ),
                "maximum_current_future_iou": (
                    defaults.MAXIMUM_CURRENT_FUTURE_IOU
                    - metrics["maximum_current_future_iou"]
                ),
            }
            limiting_rule, margin = min(
                margins.items(),
                key=lambda item: (item[1], item[0]),
            )
            if margin < -1e-9:
                raise AssertionError(
                    f"Annotation-eligible candidate violates {limiting_rule}: "
                    f"{candidate['candidate_id']}"
                )
            ranked.append(
                (
                    max(0.0, float(margin)),
                    limiting_rule,
                    str(candidate["candidate_id"]),
                    candidate,
                )
            )
        margin, limiting_rule, _, selected = min(ranked)
        representatives.append(
            {
                "candidate_id": selected["candidate_id"],
                "sequence": sequence,
                "selection_stratum": (
                    f"{sequence.lower()}-nearest-eligibility-boundary"
                ),
                "selection_reason": (
                    f"Annotation-eligible {sequence} candidate with the smallest margin to "
                    f"the {limiting_rule} threshold (margin={margin:.6f})."
                ),
                "limiting_rule": limiting_rule,
                "threshold_margin": margin,
                "metrics": selected["metrics"],
            }
        )
    return representatives


def audit_population(gt_path: Path) -> dict:
    """Audit every stride-1 continuous pedestrian window and return exact counts."""
    gt_path = Path(gt_path)
    rows, source_annotation_rows = _load_pedestrians(gt_path)
    _assign_maximum_other_ious(rows)
    by_track: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        by_track[(row["sequence"], row["track_id"])].append(row)

    totals = Counter()
    reason_memberships = Counter()
    by_sequence: dict[str, Counter] = defaultdict(Counter)
    example_candidates: dict[str, list[dict]] = defaultdict(list)
    eligible_candidates: list[dict] = []

    for (sequence, track_id), group in sorted(by_track.items()):
        if sequence not in SEQUENCE_DIMENSIONS:
            raise ValueError(f"Missing source dimensions for {sequence}")
        group.sort(key=lambda row: row["frame"])
        frames = np.asarray([row["frame"] for row in group], dtype=int)
        cuts = np.concatenate(
            (
                [0],
                np.flatnonzero(np.diff(frames) != 1) + 1,
                [len(frames)],
            )
        )
        for first, last in zip(cuts[:-1], cuts[1:]):
            segment = group[int(first) : int(last)]
            if len(segment) < defaults.INPUT_FRAME_COUNT:
                continue
            frame_numbers = np.asarray([row["frame"] for row in segment], dtype=int)
            x = np.asarray([row["x"] for row in segment], dtype=float)
            y = np.asarray([row["y"] for row in segment], dtype=float)
            w = np.asarray([row["w"] for row in segment], dtype=float)
            h = np.asarray([row["h"] for row in segment], dtype=float)
            visibility = np.asarray(
                [row["visibility"] for row in segment], dtype=float
            )
            maximum_other_iou = np.asarray(
                [row["max_other_iou"] for row in segment], dtype=float
            )
            foot_x, foot_y = x + w / 2.0, y + h
            source_width, source_height = SEQUENCE_DIMENSIONS[sequence]
            clipped_width = np.maximum(
                0.0,
                np.minimum(float(source_width), x + w) - np.maximum(0.0, x),
            )
            clipped_height = np.maximum(
                0.0,
                np.minimum(float(source_height), y + h) - np.maximum(0.0, y),
            )
            visible_fraction = (clipped_width * clipped_height) / (w * h)
            horizon = defaults.FUTURE_HORIZON_RAW_FRAMES
            normalized_displacement = (
                np.hypot(
                    foot_x[horizon:] - foot_x[:-horizon],
                    foot_y[horizon:] - foot_y[:-horizon],
                )
                / h[:-horizon]
            )
            intersection_width = np.maximum(
                0.0,
                np.minimum(x[horizon:] + w[horizon:], x[:-horizon] + w[:-horizon])
                - np.maximum(x[horizon:], x[:-horizon]),
            )
            intersection_height = np.maximum(
                0.0,
                np.minimum(y[horizon:] + h[horizon:], y[:-horizon] + h[:-horizon])
                - np.maximum(y[horizon:], y[:-horizon]),
            )
            intersection = intersection_width * intersection_height
            union = (
                w[horizon:] * h[horizon:]
                + w[:-horizon] * h[:-horizon]
                - intersection
            )
            current_future_iou = np.divide(
                intersection,
                union,
                out=np.zeros_like(intersection),
                where=union > 0,
            )

            visibility_ok = _window_all(
                visibility >= defaults.MINIMUM_VISIBILITY,
                defaults.INPUT_FRAME_COUNT,
            )
            boundary_ok = _window_all(
                visible_fraction >= defaults.MINIMUM_BBOX_VISIBLE_FRACTION,
                defaults.INPUT_FRAME_COUNT,
            )
            other_overlap_ok = _window_all(
                maximum_other_iou <= 0.05,
                defaults.INPUT_FRAME_COUNT,
            )
            motion_ok = _window_all(
                (normalized_displacement >= defaults.MINIMUM_NORMALIZED_FUTURE_DISPLACEMENT)
                & (current_future_iou <= defaults.MAXIMUM_CURRENT_FUTURE_IOU),
                defaults.TARGET_FRAME_COUNT,
            )
            candidate_count = len(segment) - defaults.INPUT_FRAME_COUNT + 1
            if not (
                len(visibility_ok)
                == len(boundary_ok)
                == len(other_overlap_ok)
                == len(motion_ok)
                == candidate_count
            ):
                raise AssertionError("Population window arrays are inconsistent")

            for offset in range(candidate_count):
                start = int(frame_numbers[offset])
                metrics = {
                    "minimum_visibility": float(
                        visibility[offset : offset + defaults.INPUT_FRAME_COUNT].min()
                    ),
                    "minimum_bbox_visible_fraction": float(
                        visible_fraction[
                            offset : offset + defaults.INPUT_FRAME_COUNT
                        ].min()
                    ),
                    "maximum_other_pedestrian_iou": float(
                        maximum_other_iou[
                            offset : offset + defaults.INPUT_FRAME_COUNT
                        ].max()
                    ),
                    "minimum_normalized_future_displacement": float(
                        normalized_displacement[
                            offset : offset + defaults.TARGET_FRAME_COUNT
                        ].min()
                    ),
                    "maximum_current_future_iou": float(
                        current_future_iou[
                            offset : offset + defaults.TARGET_FRAME_COUNT
                        ].max()
                    ),
                }
                reasons: list[str] = []
                if not visibility_ok[offset]:
                    reasons.append("low_visibility")
                if not boundary_ok[offset]:
                    reasons.append("image_boundary")
                if not other_overlap_ok[offset]:
                    reasons.append("other_pedestrian_overlap")
                if not motion_ok[offset]:
                    reasons.append("low_motion_or_current_future_overlap")

                candidate = {
                    "candidate_id": _candidate_id(sequence, track_id, start),
                    "sequence": sequence,
                    "track_id": int(track_id),
                    "raw_frame_start": start,
                    "metrics": metrics,
                    "exclusion_reasons": reasons,
                }
                totals["candidate_windows"] += 1
                by_sequence[sequence]["candidate_windows"] += 1
                for reason in reasons:
                    reason_memberships[reason] += 1
                    example_candidates[reason].append(candidate)
                if reasons:
                    terminal_reason = next(
                        reason for reason in TERMINAL_REASON_ORDER if reason in reasons
                    )
                    totals[f"excluded_{terminal_reason}"] += 1
                    by_sequence[sequence][f"excluded_{terminal_reason}"] += 1
                else:
                    totals["eligible"] += 1
                    by_sequence[sequence]["eligible"] += 1
                    if not example_candidates["annotation_eligible"]:
                        example_candidates["annotation_eligible"].append(candidate)
                    eligible_candidates.append(candidate)

    excluded = totals["candidate_windows"] - totals["eligible"]
    terminal_sum = sum(
        totals[f"excluded_{reason}"] for reason in TERMINAL_REASON_ORDER
    )
    if excluded != terminal_sum:
        raise AssertionError("Terminal exclusion counts do not partition the population")
    examples = {
        reason: min(
            candidates,
            key=lambda candidate: (
                len(candidate["exclusion_reasons"]),
                candidate["candidate_id"],
            ),
        )
        for reason, candidates in example_candidates.items()
    }

    return {
        "schema": AUDIT_SCHEMA,
        "groundtruth": {
            "file": gt_path.name,
            "sha256": _sha256_file(gt_path),
            "all_annotation_rows": source_annotation_rows,
            "pedestrian_confidence_one_rows": len(rows),
        },
        "candidate_definition": {
            "split": "train",
            "ordering": AUDIT_ORDERING,
            "stride_raw_frames": 1,
            "input_frames": defaults.INPUT_FRAME_COUNT,
            "target_frames": defaults.TARGET_FRAME_COUNT,
            "future_horizon_raw_frames": defaults.FUTURE_HORIZON_RAW_FRAMES,
            "unit": (
                "one 51-frame continuous class-1/confidence-1 pedestrian-track "
                "window that may produce one canonical four-file V2V sample "
                "only after the complete RVM renderability audit passes"
            ),
        },
        "thresholds": {
            "minimum_visibility": defaults.MINIMUM_VISIBILITY,
            "minimum_bbox_visible_fraction": defaults.MINIMUM_BBOX_VISIBLE_FRACTION,
            "maximum_other_pedestrian_iou": 0.05,
            "minimum_normalized_future_displacement": (
                defaults.MINIMUM_NORMALIZED_FUTURE_DISPLACEMENT
            ),
            "maximum_current_future_iou": defaults.MAXIMUM_CURRENT_FUTURE_IOU,
        },
        "source_dimensions": {
            sequence: {"width": width, "height": height}
            for sequence, (width, height) in SEQUENCE_DIMENSIONS.items()
        },
        "counts": {
            "candidate_windows": totals["candidate_windows"],
            "annotation_eligible": totals["eligible"],
            "excluded": excluded,
            "maximum_annotation_eligible_samples_stride_1": totals["eligible"],
            "maximum_potential_four_file_payload_objects": totals["eligible"] * 4,
            "terminal_exclusions": {
                reason: totals[f"excluded_{reason}"]
                for reason in TERMINAL_REASON_ORDER
            },
            "reason_memberships_overlapping": {
                reason: reason_memberships[reason]
                for reason in TERMINAL_REASON_ORDER
            },
        },
        "by_sequence": {
            sequence: {
                "candidate_windows": counts["candidate_windows"],
                "annotation_eligible": counts["eligible"],
                **{
                    f"excluded_{reason}": counts[f"excluded_{reason}"]
                    for reason in TERMINAL_REASON_ORDER
                },
            }
            for sequence, counts in sorted(by_sequence.items())
        },
        "deterministic_examples": examples,
        "representative_annotation_eligible_candidates": (
            _representative_eligible_candidates(eligible_candidates)
        ),
        "annotation_eligible_candidate_ids": [
            candidate["candidate_id"] for candidate in eligible_candidates
        ],
    }


def verify_exclusion_cases(report: dict, case_spec: dict) -> list[dict]:
    """Verify named exclusion cases against the deterministic audit result."""
    if case_spec.get("schema") != "task108-exclusion-cases/1":
        raise ValueError("Unsupported Task 108 exclusion-case schema")
    cases = list(case_spec.get("cases", []))
    names = [str(case.get("name", "")) for case in cases]
    candidate_ids = [str(case.get("candidate_id", "")) for case in cases]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("Exclusion-case names must be non-empty and unique")
    if (
        any(not candidate_id for candidate_id in candidate_ids)
        or len(candidate_ids) != len(set(candidate_ids))
    ):
        raise ValueError("Exclusion-case candidate IDs must be non-empty and unique")
    indexed = {
        candidate["candidate_id"]: candidate
        for candidate in report["deterministic_examples"].values()
    }
    results: list[dict] = []
    for case in cases:
        candidate_id = str(case["candidate_id"])
        if candidate_id not in indexed:
            raise ValueError(
                f"Exclusion case is not a deterministic audit example: {candidate_id}"
            )
        observed = indexed[candidate_id]
        expected_reasons = [str(reason) for reason in case["expected_exclusion_reasons"]]
        if expected_reasons != [
            reason for reason in TERMINAL_REASON_ORDER if reason in expected_reasons
        ] or len(expected_reasons) != len(set(expected_reasons)):
            raise ValueError(
                f"Exclusion reasons must be unique and canonical for {candidate_id}"
            )
        if observed["exclusion_reasons"] != expected_reasons:
            raise ValueError(
                f"Exclusion reasons changed for {candidate_id}: "
                f"{observed['exclusion_reasons']} != {expected_reasons}"
            )
        if not expected_reasons:
            raise ValueError(f"Exclusion case has no expected reason: {candidate_id}")
        results.append(
            {
                "name": str(case["name"]),
                "candidate_id": candidate_id,
                "expected_exclusion_reasons": expected_reasons,
                "status": "verified_excluded",
            }
        )
    required = set(TERMINAL_REASON_ORDER)
    covered = {
        reason
        for result in results
        for reason in result["expected_exclusion_reasons"]
    }
    missing = required - covered
    if missing:
        raise ValueError(f"Required exclusion coverage is missing: {sorted(missing)}")
    return results


def _validate_population_report_contract(report: dict) -> None:
    if report.get("schema") != AUDIT_SCHEMA:
        raise ValueError("Unsupported Task 108 population-audit schema")
    candidate_definition = report.get("candidate_definition", {})
    expected_candidate_definition = {
        "split": "train",
        "ordering": AUDIT_ORDERING,
        "stride_raw_frames": 1,
        "input_frames": defaults.INPUT_FRAME_COUNT,
        "target_frames": defaults.TARGET_FRAME_COUNT,
        "future_horizon_raw_frames": defaults.FUTURE_HORIZON_RAW_FRAMES,
    }
    for key, expected in expected_candidate_definition.items():
        if candidate_definition.get(key) != expected:
            raise ValueError(
                f"Population audit candidate definition changed for {key}"
            )

    expected_thresholds = {
        "minimum_visibility": defaults.MINIMUM_VISIBILITY,
        "minimum_bbox_visible_fraction": defaults.MINIMUM_BBOX_VISIBLE_FRACTION,
        "maximum_other_pedestrian_iou": 0.05,
        "minimum_normalized_future_displacement": (
            defaults.MINIMUM_NORMALIZED_FUTURE_DISPLACEMENT
        ),
        "maximum_current_future_iou": defaults.MAXIMUM_CURRENT_FUTURE_IOU,
    }
    thresholds = report.get("thresholds", {})
    for key, expected in expected_thresholds.items():
        if thresholds.get(key) != expected:
            raise ValueError(f"Population audit threshold changed for {key}")

    groundtruth_sha256 = str(report.get("groundtruth", {}).get("sha256", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", groundtruth_sha256):
        raise ValueError("Population audit ground-truth SHA-256 is invalid")

    eligible_ids = list(report.get("annotation_eligible_candidate_ids", []))
    if len(eligible_ids) != len(set(eligible_ids)):
        raise ValueError(
            "Population audit contains duplicate annotation-eligible candidate IDs"
        )
    parsed = [
        (
            fields["sequence"],
            int(fields["track_id"]),
            int(fields["start"]),
        )
        for fields in (_candidate_fields(str(candidate_id)) for candidate_id in eligible_ids)
    ]
    if parsed != sorted(parsed):
        raise ValueError(
            "Population audit annotation-eligible candidate order is not canonical"
        )

    counts = report.get("counts", {})
    maximum = int(
        counts.get("maximum_annotation_eligible_samples_stride_1", -1)
    )
    candidate_windows = int(counts.get("candidate_windows", -1))
    eligible = int(counts.get("annotation_eligible", -1))
    excluded = int(counts.get("excluded", -1))
    if (
        maximum != len(eligible_ids)
        or eligible != maximum
        or candidate_windows != eligible + excluded
        or int(
            counts.get("maximum_potential_four_file_payload_objects", -1)
        )
        != eligible * 4
    ):
        raise ValueError("Population audit counts are inconsistent")
    terminal = counts.get("terminal_exclusions", {})
    if set(terminal) != set(TERMINAL_REASON_ORDER) or sum(
        int(terminal[reason]) for reason in TERMINAL_REASON_ORDER
    ) != excluded:
        raise ValueError("Population audit terminal exclusions are inconsistent")

    representatives = list(
        report.get("representative_annotation_eligible_candidates", [])
    )
    representative_ids = [
        str(representative.get("candidate_id", ""))
        for representative in representatives
    ]
    representative_sequences = [
        str(representative.get("sequence", ""))
        for representative in representatives
    ]
    if (
        len(representative_ids) != len(set(representative_ids))
        or len(representative_sequences) != len(set(representative_sequences))
        or any(candidate_id not in set(eligible_ids) for candidate_id in representative_ids)
        or any(
            not representative.get("selection_stratum")
            or not representative.get("selection_reason")
            for representative in representatives
        )
    ):
        raise ValueError("Population audit representative candidates are inconsistent")


def build_population_configs(report: dict, pinned_configs: list[dict]) -> list[dict]:
    """Expand an annotation-eligible population while preserving pinned sample numbers."""
    _validate_population_report_contract(report)
    eligible_ids = list(report.get("annotation_eligible_candidate_ids", []))
    maximum = int(
        report.get("counts", {}).get(
            "maximum_annotation_eligible_samples_stride_1",
            -1,
        )
    )
    if not pinned_configs:
        raise ValueError("At least one pinned Task 108 config is required")
    pinned = sorted(pinned_configs, key=lambda config: int(config["sample_number"]))
    pinned_numbers = [int(config["sample_number"]) for config in pinned]
    if pinned_numbers != list(range(1, len(pinned) + 1)):
        raise ValueError("Pinned Task 108 sample numbers must be continuous from one")
    pinned_ids = [str(config["candidate_id"]) for config in pinned]
    if len(pinned_ids) != len(set(pinned_ids)):
        raise ValueError("Pinned Task 108 candidate IDs must be unique")
    missing = set(pinned_ids) - set(eligible_ids)
    if missing:
        raise ValueError(
            "Pinned Task 108 candidates are not annotation-eligible: "
            f"{sorted(missing)}"
        )

    configs = [copy.deepcopy(config) for config in pinned]
    base = pinned[0]
    representatives = {
        str(representative["candidate_id"]): representative
        for representative in report.get(
            "representative_annotation_eligible_candidates",
            [],
        )
    }
    for candidate_id in eligible_ids:
        if candidate_id in pinned_ids:
            continue
        fields = _candidate_fields(candidate_id)
        start = int(fields["start"])
        representative = representatives.get(candidate_id)
        config = copy.deepcopy(base)
        config.update(
            {
                "candidate_id": candidate_id,
                "sample_number": len(configs) + 1,
                "selection_stratum": (
                    representative["selection_stratum"]
                    if representative
                    else "eligible-stride-1-population"
                ),
                "selection_reason": (
                    representative["selection_reason"]
                    if representative
                    else (
                        "Passed the exact annotation-population visibility, boundary, "
                        "other-pedestrian-overlap, displacement, and "
                        "current/future-overlap rules."
                    )
                ),
                "split": "train",
                "sequence": fields["sequence"],
                "track_id": int(fields["track_id"]),
                "raw_frame_start": start,
            }
        )
        configs.append(config)
    if len(configs) != maximum:
        raise AssertionError("Expanded Task 108 config count changed from the audit maximum")
    recorded_order = (
        report.get("annotation_eligible_population", {})
        .get("candidate_ids_in_sample_number_order")
    )
    observed_order = [str(config["candidate_id"]) for config in configs]
    if recorded_order is not None and list(recorded_order) != observed_order:
        raise ValueError(
            "Population audit annotation-eligible order does not match pinned configs"
        )
    return configs
