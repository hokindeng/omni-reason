#!/usr/bin/env python3
"""Build the deterministic Task 135 eligible/excluded candidate manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import WINDOW_FRAMES  # noqa: E402
from src.pipeline.exposure import (  # noqa: E402
    NORMAL_EXPOSURE_MEASUREMENTS_SCHEMA,
    CandidateExposureEvaluation,
    normal_exposure_thresholds,
)
from src.pipeline.quality import (  # noqa: E402
    BASE_QUALITY_REPORT_SCHEMA,
    NOT_EVALUATED_MACHINE_EXCLUDED,
    QUALITY_REPORT_SCHEMA,
    SEQUENCE_DISPOSITIONS_SCHEMA,
    FramePairMetric,
    SequenceDisposition,
    evaluate_candidate,
    frozen_thresholds,
    sequence_key_for_candidate,
)

INVENTORY_SCHEMA = "task-135-two-source-inventory/2"
_NATURAL_ID = re.compile(r"^(?:pair|video)(\d+)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply frozen Task 135 fail-closed quality rules to complete frame "
            "metrics and sequence dispositions"
        )
    )
    parser.add_argument(
        "--inventory",
        action="append",
        required=True,
        type=Path,
        help="Repeat for the SDSD and DID pre-quality inventory reports",
    )
    parser.add_argument("--frame-metrics", required=True, type=Path)
    parser.add_argument("--normal-exposure-measurements", type=Path)
    parser.add_argument("--sequence-dispositions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return payload


def _pair_number(value: object) -> tuple[int, str]:
    if not isinstance(value, str):
        raise ValueError("candidate pair_id must be a string")
    match = _NATURAL_ID.fullmatch(value)
    if match is None:
        return (2**31 - 1, value)
    return (int(match.group(1)), value)


def _candidate_order(candidate: dict[str, object]) -> tuple[object, ...]:
    return (
        {"SDSD": 0, "DID": 1}.get(candidate.get("dataset"), 99),
        candidate.get("stratum"),
        {"train": 0, "test": 1}.get(candidate.get("split"), 99),
        _pair_number(candidate.get("pair_id")),
        candidate.get("input_start_frame"),
    )


def _load_candidates(
    paths: list[Path],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    candidates: list[dict[str, object]] = []
    identities: list[dict[str, object]] = []
    observed_datasets: set[str] = set()
    for path in paths:
        payload = _load_json(path)
        if payload.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError(f"{path.name}: unsupported inventory schema")
        if (
            payload.get("temporal_correction_complete") is not True
            or payload.get("temporal_correction_source_bounds_verified") is not True
        ):
            raise ValueError(
                f"{path.name}: temporal correction is incomplete or unverified"
            )
        rows = payload.get("candidates")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path.name}: inventory has no candidates")
        inventory_datasets = {
            row.get("dataset") for row in rows if isinstance(row, dict)
        }
        if len(inventory_datasets) != 1:
            raise ValueError(f"{path.name}: inventory must contain one dataset")
        dataset = next(iter(inventory_datasets))
        if dataset not in {"SDSD", "DID"} or dataset in observed_datasets:
            raise ValueError(f"{path.name}: duplicate or unsupported dataset")
        observed_datasets.add(dataset)
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: candidate must be an object")
            if row.get("num_frames") != WINDOW_FRAMES:
                raise ValueError(
                    f"{row.get('stable_key')}: candidate must have "
                    f"{WINDOW_FRAMES} frames"
                )
            candidates.append(row)
        accepted_sequence_count = payload.get("accepted_sequence_count")
        if (
            isinstance(accepted_sequence_count, bool)
            or not isinstance(accepted_sequence_count, int)
            or accepted_sequence_count < 1
        ):
            raise ValueError(f"{path.name}: invalid accepted_sequence_count")
        identities.append(
            {
                "dataset": dataset,
                "file": path.name,
                "sha256": _sha256(path),
                "accepted_source_sequence_count": accepted_sequence_count,
                "candidate_source_sequence_count": len(
                    {sequence_key_for_candidate(str(row["stable_key"])) for row in rows}
                ),
                "candidate_count": len(rows),
            }
        )
    if observed_datasets != {"SDSD", "DID"}:
        raise ValueError("inventories must cover exactly SDSD and DID")
    ordered = sorted(candidates, key=_candidate_order)
    keys = [candidate.get("stable_key") for candidate in ordered]
    if any(not isinstance(key, str) for key in keys):
        raise ValueError("candidate stable_key must be a string")
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate candidate stable_key")
    return ordered, sorted(
        identities,
        key=lambda item: {"SDSD": 0, "DID": 1}.get(item["dataset"], 99),
    )


def _load_metrics(
    path: Path, candidate_keys: frozenset[str]
) -> dict[str, list[FramePairMetric]]:
    grouped: dict[str, list[FramePairMetric]] = {}
    seen: set[tuple[str, int]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(
                    f"{path.name}:{line_number}: blank JSONL lines are forbidden"
                )
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path.name}:{line_number}: metric must be an object")
            metric = FramePairMetric.from_dict(payload)
            if metric.candidate_key not in candidate_keys:
                raise ValueError(f"{path.name}:{line_number}: unknown candidate_key")
            identity = (metric.candidate_key, metric.frame_offset)
            if identity in seen:
                raise ValueError(
                    f"{path.name}:{line_number}: duplicate candidate/frame metric"
                )
            seen.add(identity)
            grouped.setdefault(metric.candidate_key, []).append(metric)
    if set(grouped) != set(candidate_keys):
        missing = sorted(set(candidate_keys) - set(grouped))
        raise ValueError(
            f"frame metrics lack candidate coverage: {len(missing)} missing"
        )
    return grouped


def _load_sequence_dispositions(
    path: Path, expected_keys: frozenset[str]
) -> dict[str, SequenceDisposition]:
    payload = _load_json(path)
    if payload.get("schema_version") != SEQUENCE_DISPOSITIONS_SCHEMA:
        raise ValueError("unsupported sequence-disposition schema")
    if payload.get("complete") is not True:
        raise ValueError("sequence dispositions must declare complete=true")
    rows = payload.get("sequences")
    if not isinstance(rows, list):
        raise ValueError("sequence dispositions must contain a sequences list")
    output: dict[str, SequenceDisposition] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("sequence disposition must be an object")
        disposition = SequenceDisposition.from_dict(row)
        if disposition.stable_key in output:
            raise ValueError("duplicate sequence disposition")
        output[disposition.stable_key] = disposition
    if set(output) != set(expected_keys):
        missing = sorted(set(expected_keys) - set(output))
        extra = sorted(set(output) - set(expected_keys))
        raise ValueError(
            "sequence disposition coverage mismatch:"
            f" missing={len(missing)}, extra={len(extra)}"
        )
    return output


def _load_normal_exposure_measurements(
    path: Path,
    expected_candidate_keys: frozenset[str],
    expected_crop_fractions: dict[str, float],
    inventory_identities: list[dict[str, object]],
) -> dict[str, CandidateExposureEvaluation]:
    payload = _load_json(path)
    if (
        payload.get("schema_version") != NORMAL_EXPOSURE_MEASUREMENTS_SCHEMA
        or payload.get("complete") is not True
        or payload.get("thresholds") != normal_exposure_thresholds()
    ):
        raise ValueError("normal-exposure measurements are incomplete or unsupported")
    if payload.get("measurement_domain") != (
        "publisher_pair_after_shared_candidate_crop_before_target_registration"
    ):
        raise ValueError("normal-exposure measurement domain is unsupported")
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("normal-exposure measurement inputs are missing")
    measured_inventories = inputs.get("inventories")
    expected_inventory_files = {
        (str(item["file"]), str(item["sha256"])) for item in inventory_identities
    }
    if not isinstance(measured_inventories, list) or {
        (str(item.get("file")), str(item.get("sha256")))
        for item in measured_inventories
        if isinstance(item, dict)
    } != expected_inventory_files:
        raise ValueError("normal-exposure inventory identities disagree")
    rows = payload.get("candidates")
    if not isinstance(rows, list):
        raise ValueError("normal-exposure candidate rows are missing")
    evaluations: dict[str, CandidateExposureEvaluation] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("normal-exposure candidate row must be an object")
        evaluation = CandidateExposureEvaluation.from_dict(row)
        if evaluation.stable_key in evaluations:
            raise ValueError("duplicate normal-exposure candidate")
        if row.get("output_crop_fraction") != expected_crop_fractions.get(
            evaluation.stable_key
        ):
            raise ValueError(
                f"{evaluation.stable_key}: normal-exposure crop fraction disagrees"
            )
        evaluations[evaluation.stable_key] = evaluation
    if set(evaluations) != set(expected_candidate_keys):
        missing = sorted(set(expected_candidate_keys) - set(evaluations))
        extra = sorted(set(evaluations) - set(expected_candidate_keys))
        raise ValueError(
            "normal-exposure candidate coverage mismatch:"
            f" missing={len(missing)}, extra={len(extra)}"
        )
    pass_count = sum(item.passes for item in evaluations.values())
    if (
        payload.get("measured_candidate_count") != len(evaluations)
        or payload.get("measured_frame_pair_count")
        != len(evaluations) * WINDOW_FRAMES
        or payload.get("passing_candidate_count") != pass_count
        or payload.get("failing_candidate_count") != len(evaluations) - pass_count
        or payload.get("failing_candidate_keys")
        != sorted(
            item.stable_key for item in evaluations.values() if not item.passes
        )
    ):
        raise ValueError("normal-exposure summary counts do not reconcile")
    return evaluations


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    path.write_text(serialized, encoding="utf-8")


def _machine_pass_sequence_keys(
    candidates: list[dict[str, object]],
    metrics: dict[str, list[FramePairMetric]],
    normal_exposure: dict[str, CandidateExposureEvaluation],
    *,
    require_normal_exposure: bool,
) -> frozenset[str]:
    passed: set[str] = set()
    for candidate in candidates:
        stable_key = str(candidate["stable_key"])
        dataset = str(candidate["dataset"])
        sequence_key = sequence_key_for_candidate(stable_key)
        neutral = SequenceDisposition(
            stable_key=sequence_key,
            lens_contamination="clear" if dataset == "DID" else "not_applicable",
            privacy="clear",
            rationale="Machine-only preflight disposition.",
        )
        if (
            evaluate_candidate(
                candidate,
                metrics[stable_key],
                neutral,
                normal_exposure.get(stable_key),
                require_normal_exposure=require_normal_exposure,
            ).status
            == "eligible"
        ):
            passed.add(sequence_key)
    return frozenset(passed)


def _pre_exposure_machine_pass_candidate_keys(
    candidates: list[dict[str, object]],
    metrics: dict[str, list[FramePairMetric]],
) -> frozenset[str]:
    passed: set[str] = set()
    for candidate in candidates:
        stable_key = str(candidate["stable_key"])
        dataset = str(candidate["dataset"])
        neutral = SequenceDisposition(
            stable_key=sequence_key_for_candidate(stable_key),
            lens_contamination="clear" if dataset == "DID" else "not_applicable",
            privacy="clear",
            rationale="Pre-exposure machine-only coverage disposition.",
        )
        if (
            evaluate_candidate(
                candidate,
                metrics[stable_key],
                neutral,
                None,
                require_normal_exposure=False,
            ).status
            == "eligible"
        ):
            passed.add(stable_key)
    return frozenset(passed)


def _validate_sequence_audit_scope(
    sequence_keys: frozenset[str],
    machine_pass_sequence_keys: frozenset[str],
    sequences: dict[str, SequenceDisposition],
) -> None:
    for stable_key in sorted(sequence_keys):
        disposition = sequences[stable_key]
        dataset = stable_key.split("/", 1)[0]
        if stable_key in machine_pass_sequence_keys:
            if disposition.privacy in {
                "unresolved",
                NOT_EVALUATED_MACHINE_EXCLUDED,
            }:
                raise ValueError(
                    f"{stable_key}: a machine-pass sequence requires a resolved "
                    "privacy media disposition"
                )
            if dataset == "DID" and disposition.lens_contamination in {
                "unresolved",
                NOT_EVALUATED_MACHINE_EXCLUDED,
            }:
                raise ValueError(
                    f"{stable_key}: a machine-pass DID sequence requires a resolved "
                    "lens media disposition"
                )
            continue
        if disposition.privacy == NOT_EVALUATED_MACHINE_EXCLUDED:
            expected_lens = (
                NOT_EVALUATED_MACHINE_EXCLUDED
                if dataset == "DID"
                else "not_applicable"
            )
            if disposition.lens_contamination != expected_lens:
                raise ValueError(
                    f"{stable_key}: an unreviewed machine-excluded sequence must use "
                    f"lens_contamination={expected_lens}"
                )


def main() -> int:
    args = parse_args()
    candidates, inventory_identities = _load_candidates(args.inventory)
    candidate_keys = frozenset(str(candidate["stable_key"]) for candidate in candidates)
    sequence_keys = frozenset(sequence_key_for_candidate(key) for key in candidate_keys)
    metrics = _load_metrics(args.frame_metrics, candidate_keys)
    sequences = _load_sequence_dispositions(args.sequence_dispositions, sequence_keys)
    pre_exposure_candidate_keys = _pre_exposure_machine_pass_candidate_keys(
        candidates, metrics
    )
    require_normal_exposure = args.normal_exposure_measurements is not None
    if require_normal_exposure:
        normal_exposure = _load_normal_exposure_measurements(
            args.normal_exposure_measurements,
            pre_exposure_candidate_keys,
            {
                key: metrics[key][0].output_crop_fraction
                for key in pre_exposure_candidate_keys
            },
            inventory_identities,
        )
    else:
        normal_exposure = {}
    machine_pass_sequence_keys = _machine_pass_sequence_keys(
        candidates,
        metrics,
        normal_exposure,
        require_normal_exposure=require_normal_exposure,
    )
    _validate_sequence_audit_scope(
        sequence_keys,
        machine_pass_sequence_keys,
        sequences,
    )
    rows: list[dict[str, object]] = []
    summary_counts: Counter[tuple[str, str, str, str]] = Counter()
    reason_counts: Counter[str] = Counter()
    temporal_disposition_counts: Counter[str] = Counter()
    output_crop_fraction_counts: Counter[str] = Counter()
    private_count = 0
    for candidate in candidates:
        stable_key = str(candidate["stable_key"])
        disposition = evaluate_candidate(
            candidate,
            metrics[stable_key],
            sequences[sequence_key_for_candidate(stable_key)],
            normal_exposure.get(stable_key),
            require_normal_exposure=require_normal_exposure,
        )
        sequence_disposition = sequences[sequence_key_for_candidate(stable_key)]
        row = disposition.to_dict(
            include_normal_exposure=require_normal_exposure
        )
        row.update(
            {
                "dataset": candidate["dataset"],
                "stratum": candidate["stratum"],
                "split": candidate["split"],
                "pair_id": candidate["pair_id"],
                "input_start_frame": candidate["input_start_frame"],
                "target_start_frame": candidate["target_start_frame"],
                "lens_contamination": (sequence_disposition.lens_contamination),
                "privacy": sequence_disposition.privacy,
            }
        )
        rows.append(row)
        summary_counts[
            (
                str(candidate["dataset"]),
                str(candidate["stratum"]),
                str(candidate["split"]),
                disposition.status,
            )
        ] += 1
        reason_counts.update(disposition.exclusion_reasons)
        temporal_disposition_counts.update(
            [disposition.temporal_alignment_disposition]
        )
        output_crop_fraction_counts.update(
            [f"{disposition.output_crop_fraction:.2f}"]
        )
        private_count += (
            disposition.status == "eligible" and disposition.requires_private_evidence
        )
    eligible_count = sum(row["status"] == "eligible" for row in rows)
    report_schema = (
        QUALITY_REPORT_SCHEMA
        if require_normal_exposure
        else BASE_QUALITY_REPORT_SCHEMA
    )
    implementation: dict[str, object] = {
        "builder": {
            "file": f"scripts/{Path(__file__).name}",
            "sha256": _sha256(Path(__file__)),
        },
        "quality_engine": {
            "file": "src/pipeline/quality.py",
            "sha256": _sha256(PIPELINE_ROOT / "src" / "pipeline" / "quality.py"),
        },
    }
    report_inputs: dict[str, object] = {
        "inventories": inventory_identities,
        "frame_metrics": {
            "file": args.frame_metrics.name,
            "sha256": _sha256(args.frame_metrics),
            "row_count": sum(len(value) for value in metrics.values()),
        },
        "sequence_dispositions": {
            "file": args.sequence_dispositions.name,
            "sha256": _sha256(args.sequence_dispositions),
            "sequence_count": len(sequences),
        },
    }
    if require_normal_exposure:
        implementation["normal_exposure_engine"] = {
            "file": "src/pipeline/exposure.py",
            "sha256": _sha256(PIPELINE_ROOT / "src" / "pipeline" / "exposure.py"),
        }
        report_inputs["normal_exposure_measurements"] = {
            "file": args.normal_exposure_measurements.name,
            "sha256": _sha256(args.normal_exposure_measurements),
            "candidate_count": len(normal_exposure),
            "frame_pair_count": len(normal_exposure) * WINDOW_FRAMES,
        }
    report: dict[str, object] = {
        "schema_version": report_schema,
        "quality_audit_complete": True,
        "normal_exposure_audit_complete": require_normal_exposure,
        "implementation": implementation,
        "thresholds": frozen_thresholds(),
        "inputs": report_inputs,
        "accepted_source_sequence_count": sum(
            int(item["accepted_source_sequence_count"]) for item in inventory_identities
        ),
        "candidate_source_sequence_count": len(sequence_keys),
        "machine_pass_source_sequence_count": len(machine_pass_sequence_keys),
        "machine_excluded_source_sequence_count": (
            len(sequence_keys) - len(machine_pass_sequence_keys)
        ),
        "prequality_candidate_count": len(candidates),
        "pre_exposure_machine_pass_candidate_count": len(
            pre_exposure_candidate_keys
        ),
        "eligible_candidate_count": eligible_count,
        "excluded_candidate_count": len(candidates) - eligible_count,
        "private_evidence_candidate_count": private_count,
        "summaries": [
            {
                "dataset": dataset,
                "stratum": stratum,
                "split": split,
                "eligible_candidate_count": summary_counts[
                    (dataset, stratum, split, "eligible")
                ],
                "excluded_candidate_count": summary_counts[
                    (dataset, stratum, split, "excluded")
                ],
            }
            for dataset, stratum, split in sorted(
                {(key[0], key[1], key[2]) for key in summary_counts},
                key=lambda item: (
                    {"SDSD": 0, "DID": 1}.get(item[0], 99),
                    item[1],
                    {"train": 0, "test": 1}.get(item[2], 99),
                ),
            )
        ],
        "exclusion_reason_counts": {
            reason: reason_counts[reason] for reason in sorted(reason_counts)
        },
        "temporal_alignment_disposition_counts": {
            temporal_disposition: temporal_disposition_counts[
                temporal_disposition
            ]
            for temporal_disposition in sorted(temporal_disposition_counts)
        },
        "output_crop_fraction_counts": {
            fraction: output_crop_fraction_counts[fraction]
            for fraction in sorted(output_crop_fraction_counts, reverse=True)
        },
        "candidates": rows,
    }
    if require_normal_exposure:
        report.update(
            {
                "normal_exposure_passing_candidate_count": sum(
                    item.passes for item in normal_exposure.values()
                ),
                "normal_exposure_failing_candidate_count": sum(
                    not item.passes for item in normal_exposure.values()
                ),
            }
        )
    _safe_write(args.output, report)
    print(
        json.dumps(
            {
                "schema_version": report_schema,
                "quality_audit_complete": True,
                "prequality_candidate_count": len(candidates),
                "eligible_candidate_count": eligible_count,
                "excluded_candidate_count": len(candidates) - eligible_count,
                "private_evidence_candidate_count": private_count,
                "exclusion_reason_counts": report["exclusion_reason_counts"],
                "temporal_alignment_disposition_counts": report[
                    "temporal_alignment_disposition_counts"
                ],
                "output_crop_fraction_counts": report[
                    "output_crop_fraction_counts"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
