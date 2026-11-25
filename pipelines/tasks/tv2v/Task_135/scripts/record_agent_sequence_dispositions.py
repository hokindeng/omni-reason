#!/usr/bin/env python3
"""Record the Task 135 Owner-Agent build audit for machine-pass sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.quality import (  # noqa: E402
    NOT_EVALUATED_MACHINE_EXCLUDED,
    SEQUENCE_DISPOSITIONS_SCHEMA,
    sequence_key_for_candidate,
)
from src.pipeline.config import (  # noqa: E402
    REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS,
)

MACHINE_REPORT_SCHEMA = "task-135-machine-quality-upper-bound/2"
REVIEW_REPORT_SCHEMA = "task-135-private-sequence-review-views/1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record resolved media dispositions for sequences with at least one "
            "machine-pass candidate; mark all other sequences as not evaluated"
        )
    )
    parser.add_argument("--machine-report", required=True, type=Path)
    parser.add_argument("--sdsd-review-report", required=True, type=Path)
    parser.add_argument("--did-review-report", required=True, type=Path)
    parser.add_argument("--review-bundle-root", required=True, type=Path)
    parser.add_argument(
        "--privacy-exclude",
        action="append",
        default=[],
        metavar="SEQUENCE_KEY=RATIONALE",
    )
    parser.add_argument(
        "--privacy-accept-public-identifier",
        action="append",
        default=[],
        metavar="SEQUENCE_KEY=RATIONALE",
        help=(
            "Record an explicitly accepted visible public-scene identifier while "
            "keeping the sequence privacy disposition clear"
        ),
    )
    parser.add_argument(
        "--lens-confirmed",
        action="append",
        default=[],
        metavar="SEQUENCE_KEY=RATIONALE",
    )
    parser.add_argument(
        "--lens-indeterminate",
        action="append",
        default=[],
        metavar="SEQUENCE_KEY=RATIONALE",
    )
    parser.add_argument("--agent-media-review-complete", action="store_true")
    parser.add_argument("--public-review-media-authorized", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return payload


def _parse_key_reasons(values: list[str], label: str) -> dict[str, str]:
    output: dict[str, str] = {}
    for value in values:
        stable_key, separator, rationale = value.partition("=")
        if not separator or stable_key.count("/") != 3 or not rationale.strip():
            raise ValueError(f"{label} must use SEQUENCE_KEY=RATIONALE")
        if stable_key in output:
            raise ValueError(f"{label} repeats {stable_key}")
        output[stable_key] = rationale.strip()
    return output


def _load_machine_report(
    path: Path,
) -> tuple[dict[str, object], dict[str, list[dict[str, object]]]]:
    payload = _load(path)
    if payload.get("schema_version") != MACHINE_REPORT_SCHEMA:
        raise ValueError(f"{path.name}: unsupported machine report schema")
    rows = payload.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: machine report has no candidates")
    grouped: dict[str, list[dict[str, object]]] = {}
    candidate_keys: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: machine candidate must be an object")
        stable_key = row.get("stable_key")
        status = row.get("machine_status")
        reasons = row.get("machine_exclusion_reasons")
        temporal_disposition = row.get("temporal_alignment_disposition")
        output_crop_fraction = row.get("output_crop_fraction")
        if (
            not isinstance(stable_key, str)
            or status not in {"pass", "excluded"}
            or not isinstance(reasons, list)
            or (status == "pass" and reasons)
            or (status == "excluded" and not reasons)
            or temporal_disposition
            not in {
                "unique_zero_offset",
                "strict_spatial_equivalence",
                "indeterminate_unresolved",
                "nonzero_offset",
            }
            or output_crop_fraction
            not in REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS
        ):
            raise ValueError(f"{path.name}: invalid machine candidate")
        if stable_key in candidate_keys:
            raise ValueError(f"{path.name}: duplicate machine candidate")
        candidate_keys.add(stable_key)
        grouped.setdefault(sequence_key_for_candidate(stable_key), []).append(row)
    observed_pass = sum(
        row["machine_status"] == "pass" for rows in grouped.values() for row in rows
    )
    if payload.get("prequality_candidate_count") != len(candidate_keys):
        raise ValueError(f"{path.name}: pre-quality count does not reconcile")
    if payload.get("machine_pass_upper_bound") != observed_pass:
        raise ValueError(f"{path.name}: machine-pass count does not reconcile")
    temporal_counts = Counter(
        str(row["temporal_alignment_disposition"])
        for rows in grouped.values()
        for row in rows
    )
    if payload.get("temporal_alignment_disposition_counts") != {
        disposition: temporal_counts[disposition]
        for disposition in sorted(temporal_counts)
    }:
        raise ValueError(
            f"{path.name}: temporal disposition counts do not reconcile"
        )
    crop_counts = Counter(
        f"{float(row['output_crop_fraction']):.2f}"
        for rows in grouped.values()
        for row in rows
    )
    if payload.get("output_crop_fraction_counts") != {
        fraction: crop_counts[fraction]
        for fraction in sorted(crop_counts, reverse=True)
    }:
        raise ValueError(f"{path.name}: output crop counts do not reconcile")
    return payload, grouped


def _load_review_report(
    path: Path,
    dataset: str,
    expected_keys: set[str],
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    payload = _load(path)
    if (
        payload.get("schema_version") != REVIEW_REPORT_SCHEMA
        or payload.get("dataset") != dataset
    ):
        raise ValueError(f"{path.name}: unsupported or mismatched review report")
    rows = payload.get("sequences")
    if not isinstance(rows, list):
        raise ValueError(f"{path.name}: review report has no sequences")
    by_key: dict[str, dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("stable_key"), str):
            raise ValueError(f"{path.name}: invalid review row")
        stable_key = str(row["stable_key"])
        if stable_key in by_key:
            raise ValueError(f"{path.name}: duplicate review row")
        by_key[stable_key] = row
    if set(by_key) != expected_keys:
        raise ValueError(
            f"{path.name}: review coverage mismatch: "
            f"missing={len(expected_keys - set(by_key))}, "
            f"extra={len(set(by_key) - expected_keys)}"
        )
    return payload, by_key


def _verify_artifact(
    bundle_root: Path,
    dataset: str,
    row: dict[str, object],
    section_name: str,
) -> tuple[str, int, str]:
    section = row.get(section_name)
    if not isinstance(section, dict) or not isinstance(section.get("artifact"), dict):
        raise ValueError(f"{row.get('stable_key')}: missing {section_name} artifact")
    artifact = section["artifact"]
    assert isinstance(artifact, dict)
    relative_file = artifact.get("file")
    expected_bytes = artifact.get("bytes")
    expected_sha = artifact.get("sha256")
    if (
        not isinstance(relative_file, str)
        or isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or expected_bytes < 1
        or not isinstance(expected_sha, str)
        or len(expected_sha) != 64
    ):
        raise ValueError(f"{row.get('stable_key')}: invalid {section_name} identity")
    relative = Path(dataset.lower()) / relative_file
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{row.get('stable_key')}: unsafe review artifact path")
    path = bundle_root / relative
    if not path.is_file() or path.stat().st_size != expected_bytes:
        raise ValueError(f"{row.get('stable_key')}: review artifact size mismatch")
    observed_sha = _sha256(path)
    if observed_sha != expected_sha:
        raise ValueError(f"{row.get('stable_key')}: review artifact SHA-256 mismatch")
    return relative.as_posix(), expected_bytes, expected_sha


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    path.write_text(serialized, encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not args.agent_media_review_complete:
        raise ValueError("--agent-media-review-complete is required")
    if not args.public_review_media_authorized:
        raise ValueError("--public-review-media-authorized is required")
    if not args.review_bundle_root.is_dir():
        raise ValueError("review bundle root must be a directory")

    privacy_excluded = _parse_key_reasons(args.privacy_exclude, "--privacy-exclude")
    privacy_accepted = _parse_key_reasons(
        args.privacy_accept_public_identifier,
        "--privacy-accept-public-identifier",
    )
    lens_confirmed = _parse_key_reasons(args.lens_confirmed, "--lens-confirmed")
    lens_indeterminate = _parse_key_reasons(
        args.lens_indeterminate, "--lens-indeterminate"
    )
    if set(lens_confirmed) & set(lens_indeterminate):
        raise ValueError("a lens sequence cannot be both confirmed and indeterminate")
    if set(privacy_excluded) & set(privacy_accepted):
        raise ValueError("a privacy sequence cannot be both excluded and accepted")

    machine, machine_by_sequence = _load_machine_report(args.machine_report)
    all_keys = set(machine_by_sequence)
    machine_pass_keys = {
        stable_key
        for stable_key, rows in machine_by_sequence.items()
        if any(row["machine_status"] == "pass" for row in rows)
    }
    exception_keys = (
        set(privacy_excluded)
        | set(privacy_accepted)
        | set(lens_confirmed)
        | set(lens_indeterminate)
    )
    if not exception_keys <= machine_pass_keys:
        raise ValueError(
            "explicit media dispositions must refer only to machine-pass sequences: "
            f"{sorted(exception_keys - machine_pass_keys)}"
        )
    if any(
        not key.startswith("DID/")
        for key in set(lens_confirmed) | set(lens_indeterminate)
    ):
        raise ValueError("lens dispositions apply only to DID sequences")

    sdsd_keys = {key for key in all_keys if key.startswith("SDSD/")}
    did_keys = {key for key in all_keys if key.startswith("DID/")}
    sdsd_payload, sdsd_rows = _load_review_report(
        args.sdsd_review_report, "SDSD", sdsd_keys
    )
    did_payload, did_rows = _load_review_report(args.did_review_report, "DID", did_keys)
    review_rows = {**sdsd_rows, **did_rows}

    artifact_identities: list[tuple[str, int, str]] = []
    for stable_key in sorted(machine_pass_keys):
        dataset = stable_key.split("/", 1)[0]
        row = review_rows[stable_key]
        artifact_identities.append(
            _verify_artifact(
                args.review_bundle_root,
                dataset,
                row,
                "privacy_review",
            )
        )
        if dataset == "DID":
            artifact_identities.append(
                _verify_artifact(
                    args.review_bundle_root,
                    dataset,
                    row,
                    "lens_contamination_review",
                )
            )

    artifact_manifest = hashlib.sha256()
    for relative, size, digest in sorted(artifact_identities):
        artifact_manifest.update(f"{relative}\0{size}\0{digest}\n".encode())

    sequences: list[dict[str, object]] = []
    status_counts: Counter[tuple[str, str, str]] = Counter()
    for stable_key in sorted(all_keys):
        dataset = stable_key.split("/", 1)[0]
        if stable_key not in machine_pass_keys:
            privacy = NOT_EVALUATED_MACHINE_EXCLUDED
            lens = (
                NOT_EVALUATED_MACHINE_EXCLUDED if dataset == "DID" else "not_applicable"
            )
            rationale = (
                "Every candidate from this sequence already failed deterministic machine "
                "quality rules, so no media disposition was performed or used."
            )
        else:
            privacy = "exclude" if stable_key in privacy_excluded else "clear"
            if dataset == "SDSD":
                lens = "not_applicable"
            elif stable_key in lens_confirmed:
                lens = "confirmed"
            elif stable_key in lens_indeterminate:
                lens = "indeterminate"
            else:
                lens = "clear"
            findings = [
                privacy_excluded.get(stable_key),
                privacy_accepted.get(stable_key),
                lens_confirmed.get(stable_key),
                lens_indeterminate.get(stable_key),
            ]
            finding_text = " ".join(item for item in findings if item)
            if finding_text:
                rationale = (
                    "Owner Agent inspected the hash-bound sequence review media. "
                    + finding_text
                )
            elif dataset == "DID":
                rationale = (
                    "Owner Agent inspected the hash-bound privacy contact sheet and DID "
                    "temporal-median/fixed-coordinate-residual view; no disqualifying "
                    "sensitive content or fixed-coordinate lens defect was visible."
                )
            else:
                rationale = (
                    "Owner Agent inspected the hash-bound privacy contact sheet; no "
                    "disqualifying sensitive content was visible."
                )
        status_counts[(dataset, privacy, lens)] += 1
        sequences.append(
            {
                "stable_key": stable_key,
                "lens_contamination": lens,
                "privacy": privacy,
                "rationale": rationale,
            }
        )

    payload: dict[str, object] = {
        "schema_version": SEQUENCE_DISPOSITIONS_SCHEMA,
        "complete": True,
        "workflow_role": "owner-agent build quality audit; not a Gate B human checkpoint",
        "public_review_media_authorized": True,
        "implementation": {
            "file": f"scripts/{Path(__file__).name}",
            "sha256": _sha256(Path(__file__)),
        },
        "method": {
            "media_review_scope": (
                "Every sequence with at least one machine-pass candidate was visually "
                "inspected using its source-bound review artifacts."
            ),
            "machine_excluded_scope": (
                "Sequences whose every candidate already failed deterministic machine "
                "quality rules were not media-evaluated and cannot become eligible."
            ),
            "privacy_policy": (
                "Per Owner direction, visible vehicle license plates and public business "
                "contact information may be retained when explicitly accepted for the "
                "sequence; other unresolved sensitive content remains excluded. No "
                "private HTML or private-evidence retention is used."
            ),
            "lens_policy": (
                "DID views were checked for a stationary opaque, blurred, or stained "
                "region at fixed sensor coordinates."
            ),
        },
        "inputs": {
            "machine_report": {
                "file": args.machine_report.name,
                "sha256": _sha256(args.machine_report),
                "candidate_count": len(machine.get("candidates", [])),
            },
            "review_reports": [
                {
                    "dataset": dataset,
                    "file": path.name,
                    "sha256": _sha256(path),
                    "sequence_count": len(report.get("sequences", [])),
                }
                for dataset, path, report in (
                    ("SDSD", args.sdsd_review_report, sdsd_payload),
                    ("DID", args.did_review_report, did_payload),
                )
            ],
            "verified_review_artifacts": {
                "count": len(artifact_identities),
                "bytes": sum(item[1] for item in artifact_identities),
                "manifest_sha256": artifact_manifest.hexdigest(),
            },
        },
        "prequality_candidate_count": sum(
            len(rows) for rows in machine_by_sequence.values()
        ),
        "machine_pass_candidate_count": sum(
            row["machine_status"] == "pass"
            for rows in machine_by_sequence.values()
            for row in rows
        ),
        "candidate_source_sequence_count": len(all_keys),
        "media_reviewed_source_sequence_count": len(machine_pass_keys),
        "machine_excluded_source_sequence_count": len(all_keys - machine_pass_keys),
        "summaries": [
            {
                "dataset": dataset,
                "privacy": privacy,
                "lens_contamination": lens,
                "sequence_count": count,
            }
            for (dataset, privacy, lens), count in sorted(status_counts.items())
        ],
        "sequences": sequences,
    }
    _safe_write(args.output, payload)
    print(
        json.dumps(
            {
                "schema_version": SEQUENCE_DISPOSITIONS_SCHEMA,
                "prequality_candidate_count": payload["prequality_candidate_count"],
                "machine_pass_candidate_count": payload["machine_pass_candidate_count"],
                "media_reviewed_source_sequence_count": len(machine_pass_keys),
                "machine_excluded_source_sequence_count": len(
                    all_keys - machine_pass_keys
                ),
                "verified_review_artifact_count": len(artifact_identities),
                "privacy_excluded_sequences": sorted(privacy_excluded),
                "privacy_accepted_public_identifier_sequences": sorted(
                    privacy_accepted
                ),
                "lens_confirmed_sequences": sorted(lens_confirmed),
                "lens_indeterminate_sequences": sorted(lens_indeterminate),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
