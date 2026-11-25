#!/usr/bin/env python3
"""Audit Task 239 samples against the exact frozen Raw manifest and selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import FULL_COMMIT
from core.sample import validate_sample
from src.pipeline.config import DATASET_NAME, TASK
from src.pipeline.pipeline import prompt_for_annotations, sample_id
from src.pipeline.render import present_roles, role_annotation_counts
from src.pipeline.source import load_manifest, validate_frozen_source_uri


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_sample(
    sample_dir: Path,
    record: dict[str, Any],
    expected_commit: str,
) -> dict[str, Any]:
    expected_id = sample_id(record["ordinal"])
    if sample_dir.name != expected_id:
        raise ValueError("sample directory does not match the manifest ordinal")
    validate_frozen_source_uri(record)
    metadata = validate_sample(sample_dir, expected_commit, expected_id)
    expected_prompt = prompt_for_annotations(record["annotations"]) + "\n"
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
        raise ValueError("Prompt bytes do not match the sample annotations")
    expected_source = {
        "dataset": DATASET_NAME,
        "split": "train",
        "sample_id": Path(record["file_name"]).stem,
        "uri": record["source_uri"],
    }
    if metadata["task"] != TASK or metadata["source"] != expected_source:
        raise ValueError("Metadata task/source does not match the frozen manifest")
    expected_optional = {
        "image_id": record["image_id"],
        "image_sha256": record["image_sha256"],
        "annotations_sha256": record["annotations_sha256"],
        "doc_category": record["doc_category"],
        "collection": record["collection"],
        "document_name": record["doc_name"],
        "page_number": record["page_no"],
        "annotation_count": len(record["annotations"]),
        "present_roles": present_roles(record["annotations"]),
        "role_annotation_counts": role_annotation_counts(record["annotations"]),
    }
    if metadata["optional"] != expected_optional:
        raise ValueError("Metadata optional facts do not match the frozen manifest")
    files = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(sample_dir.iterdir())
    }
    return {
        "sample_id": expected_id,
        "ordinal": record["ordinal"],
        "source_id": Path(record["file_name"]).stem,
        "doc_category": record["doc_category"],
        "annotation_count": len(record["annotations"]),
        "present_roles": metadata["optional"]["present_roles"],
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")
    if args.output.exists():
        parser.error("refusing to overwrite an existing audit report")

    records = load_manifest(args.manifest)
    by_ordinal = {record["ordinal"]: record for record in records}
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    ordinals = selection.get("ordinals")
    if (
        selection.get("schema_version") != "task239-validation-selection/1"
        or not isinstance(ordinals, list)
        or len(ordinals) != 8
        or len(ordinals) != len(set(ordinals))
        or selection.get("sample_count") != len(ordinals)
        or any(ordinal not in by_ordinal for ordinal in ordinals)
    ):
        raise ValueError("selection is not one valid eight-sample Task 239 packet")
    expected_names = [sample_id(ordinal) for ordinal in ordinals]
    actual_dirs = {
        path.name: path
        for path in args.sample_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    failures: list[dict[str, Any]] = []
    if set(actual_dirs) != set(expected_names):
        failures.append(
            {
                "error_type": "SelectionDirectoryMismatch",
                "missing": sorted(set(expected_names) - set(actual_dirs)),
                "unexpected": sorted(set(actual_dirs) - set(expected_names)),
            }
        )
    results: list[dict[str, Any]] = []
    for ordinal, name in zip(ordinals, expected_names):
        if name not in actual_dirs:
            continue
        try:
            results.append(
                audit_sample(
                    actual_dirs[name],
                    by_ordinal[ordinal],
                    args.expected_commit,
                )
            )
        except Exception as error:
            failures.append(
                {"sample_id": name, "error_type": type(error).__name__, "error": str(error)}
            )
    fingerprints = [item["sample_fingerprint"] for item in results]
    source_ids = [item["source_id"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        failures.append({"error_type": "DuplicateFingerprint"})
    if len(source_ids) != len(set(source_ids)):
        failures.append({"error_type": "DuplicateSource"})
    report = {
        "schema_version": "task239-sample-audit/1",
        "pipeline_commit": args.expected_commit,
        "manifest_sha256": sha256_file(args.manifest),
        "selection_sha256": sha256_file(args.selection),
        "sample_count": len(actual_dirs),
        "valid_count": len(results),
        "failure_count": len(failures),
        "unique_source_count": len(set(source_ids)),
        "unique_fingerprint_count": len(set(fingerprints)),
        "category_counts": dict(sorted(Counter(item["doc_category"] for item in results).items())),
        "results": results,
        "failures": failures,
        "status": "PASS" if len(results) == 8 and not failures else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
