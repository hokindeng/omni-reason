#!/usr/bin/env python3
"""Seal human privacy decisions against one verified Task305 review bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from scripts.build_tartanair_privacy_review import (
    json_bytes,
    require_external,
    sha256_bytes,
    validate_bundle_manifest,
    write_new_or_same,
)
from src.pipeline.population import validate_sealed_population
from src.pipeline.privacy_evidence import (
    PRIVACY_HUMAN_CANDIDATE_BINDING_KEYS,
    PRIVACY_HUMAN_DISPOSITION,
    PRIVACY_HUMAN_REVIEW_SCHEMA,
    privacy_human_review_set,
    privacy_human_review_set_sha256,
    validate_privacy_human_review,
)

DECISIONS_SCHEMA = "task305-tartanair-privacy-human-decisions/1"
DECISIONS_KEYS = [
    "schema_version",
    "task_id",
    "population_sha256",
    "review_bundle_manifest_sha256",
    "public_url",
    "reviewer",
    "reviewed_at_utc",
    "candidates",
    "status",
]
DECISION_KEYS = ["logical_id", "disposition", "notes"]


def read_json_object(path: Path, *, label: str) -> tuple[bytes, dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular JSON file")
    payload = path.read_bytes()
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{label} must contain a JSON object")
    return payload, value


def build_human_review(
    population: dict[str, Any],
    *,
    bundle_manifest_sha256: str,
    decisions: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(decisions, dict) or list(decisions) != DECISIONS_KEYS:
        raise ValueError("privacy decisions top-level schema drifted")
    bindings = privacy_human_review_set(population)
    rows = decisions.get("candidates")
    if (
        decisions.get("schema_version") != DECISIONS_SCHEMA
        or decisions.get("task_id") != "Task_305"
        or decisions.get("population_sha256") != population["population_sha256"]
        or decisions.get("review_bundle_manifest_sha256")
        != bundle_manifest_sha256
        or decisions.get("status") != "PASS"
        or not isinstance(rows, list)
        or len(rows) != len(bindings)
    ):
        raise ValueError("privacy decisions identity or coverage disagrees")
    reviewed_rows: list[dict[str, Any]] = []
    for decision, binding in zip(rows, bindings, strict=True):
        if not isinstance(decision, dict) or list(decision) != DECISION_KEYS:
            raise ValueError("privacy decision candidate schema drifted")
        if (
            decision["logical_id"] != binding["logical_id"]
            or decision["disposition"] != PRIVACY_HUMAN_DISPOSITION
            or not isinstance(decision["notes"], str)
            or not decision["notes"].strip()
        ):
            raise ValueError("privacy decision candidate is not explicitly cleared")
        reviewed_rows.append(
            {
                **{
                    key: binding[key]
                    for key in PRIVACY_HUMAN_CANDIDATE_BINDING_KEYS
                },
                "disposition": decision["disposition"],
                "notes": decision["notes"],
            }
        )
    review = {
        "schema_version": PRIVACY_HUMAN_REVIEW_SCHEMA,
        "task_id": "Task_305",
        "population_sha256": population["population_sha256"],
        "reviewed_candidate_count": len(reviewed_rows),
        "reviewed_candidate_frame_count": sum(
            len(
                set(row["face_candidate_frame_paths"])
                | set(row["plate_candidate_frame_paths"])
            )
            for row in bindings
        ),
        "review_set_sha256": privacy_human_review_set_sha256(population),
        "review_bundle": {
            "public_url": decisions["public_url"],
            "manifest_sha256": bundle_manifest_sha256,
        },
        "reviewer": decisions["reviewer"],
        "reviewed_at_utc": decisions["reviewed_at_utc"],
        "candidates": reviewed_rows,
        "status": "PASS",
    }
    validate_privacy_human_review(review, population=population)
    return review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-census", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    population_path = require_external(
        args.population_census, label="population_census"
    )
    bundle_root = require_external(args.bundle_root, label="bundle_root")
    decisions_path = require_external(args.decisions, label="decisions")
    output = require_external(args.output, label="output")
    if bundle_root == output or bundle_root in output.parents:
        raise ValueError("human review output must stay outside the public bundle")

    _, population_value = read_json_object(
        population_path,
        label="population_census",
    )
    population = validate_sealed_population(population_value)
    manifest_path = bundle_root / "manifest.json"
    manifest_payload, manifest = read_json_object(
        manifest_path,
        label="review bundle manifest",
    )
    validate_bundle_manifest(
        population,
        manifest,
        bundle_root=bundle_root,
    )
    manifest_sha256 = sha256_bytes(manifest_payload)
    _, decisions_value = read_json_object(
        decisions_path,
        label="privacy decisions",
    )
    review = build_human_review(
        population,
        bundle_manifest_sha256=manifest_sha256,
        decisions=decisions_value,
    )
    payload = json_bytes(review)
    disposition = write_new_or_same(output, payload)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_disposition": disposition,
                "output": str(output),
                "output_sha256": sha256_bytes(payload),
                "population_sha256": population["population_sha256"],
                "review_bundle_manifest_sha256": manifest_sha256,
                "reviewed_candidate_count": review[
                    "reviewed_candidate_count"
                ],
                "reviewed_candidate_frame_count": review[
                    "reviewed_candidate_frame_count"
                ],
                "external_service_mutations": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        KeyError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
