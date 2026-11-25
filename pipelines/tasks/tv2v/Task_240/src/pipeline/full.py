"""Deterministic all-split census and global ordinal contract for Task 240 Full."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from .config import PUBLISHER_PLOT_COUNT, SUPPORTED_QIDS, TASK_ID, TASK_NAME
from .pipeline import validate_raw_manifest
from .source import (
    canonical_sha256,
    load_annotations,
    load_qas,
    resolve_trace,
    sha256_file,
)

FULL_SPLITS = ("train", "validation", "test")
FULL_CENSUS_SCHEMA = "task240-plotqa-full-census/1"


def _resolve_plot(
    annotation: dict[str, Any], qas: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    ordered = sorted(
        qas,
        key=lambda item: (
            SUPPORTED_QIDS.index(str(item.get("qid"))),
            int(item["question_id"]),
        ),
    )
    attempted_qids: list[str] = []
    for candidate in ordered:
        qid = str(candidate.get("qid"))
        if qid not in attempted_qids:
            attempted_qids.append(qid)
        try:
            trace = resolve_trace(annotation, candidate)
        except (TypeError, ValueError):
            continue
        return (
            {
                "image_index": int(annotation["image_index"]),
                "question_id": int(candidate["question_id"]),
                "qid": qid,
                "operation": trace.operation,
                "plot_type": str(annotation["type"]),
            },
            None,
        )
    reason = (
        "no_supported_quantitative_qa"
        if not ordered
        else "no_unambiguous_resolvable_trace"
    )
    return (
        None,
        {
            "image_index": int(annotation["image_index"]),
            "reason": reason,
            "attempted_qids": attempted_qids,
        },
    )


def census_split(
    *,
    split: str,
    raw_root: Path,
    raw_manifest_path: Path,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    if split not in FULL_SPLITS:
        raise ValueError(f"unsupported PlotQA split {split!r}")
    manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split") != split:
        raise ValueError(f"Raw manifest split mismatch for {split}")
    raw_identity = validate_raw_manifest(
        raw_root,
        raw_root / "annotations.json",
        raw_root / "qa_pairs_V2.json",
        raw_manifest_path,
        expected_split=split,
    )
    annotations, annotation_count = load_annotations(raw_root / "annotations.json")
    qas, qa_count, qa_plot_count = load_qas(raw_root / "qa_pairs_V2.json")
    eligible: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for position, image_index in enumerate(sorted(annotations), start=1):
        png_path = raw_root / "png" / f"{image_index}.png"
        if not png_path.is_file():
            raise ValueError(f"paired PlotQA PNG is missing: {png_path}")
        selected, excluded = _resolve_plot(
            annotations[image_index], qas.get(image_index, [])
        )
        if selected is not None:
            eligible.append(selected)
        else:
            assert excluded is not None
            exclusions.append(excluded)
        if progress is not None and (position % 1000 == 0 or position == annotation_count):
            progress(split, position, annotation_count)
    if len(eligible) + len(exclusions) != annotation_count:
        raise ValueError(f"incomplete census accounting for {split}")
    return {
        "split": split,
        "publisher_plot_count": annotation_count,
        "qa_count": qa_count,
        "qa_plot_count": qa_plot_count,
        "eligible_count": len(eligible),
        "excluded_count": len(exclusions),
        "eligible": eligible,
        "exclusions": exclusions,
        "raw_manifest_sha256": sha256_file(raw_manifest_path),
        "raw_identity": raw_identity,
    }


def build_full_census(
    split_reports: Mapping[str, Mapping[str, Any]],
    pipeline_commit: str,
    expected_publisher_count: int = PUBLISHER_PLOT_COUNT,
) -> dict[str, Any]:
    if tuple(split_reports) != FULL_SPLITS:
        raise ValueError(f"Full split order must be {FULL_SPLITS!r}")
    if len(pipeline_commit) != 40 or any(
        char not in "0123456789abcdef" for char in pipeline_commit
    ):
        raise ValueError("pipeline_commit must be a full lowercase SHA")
    cursor = 0
    splits: dict[str, Any] = {}
    for split in FULL_SPLITS:
        source = dict(split_reports[split])
        if source.get("split") != split:
            raise ValueError(f"census report split mismatch for {split}")
        eligible = []
        for local_ordinal, record in enumerate(source["eligible"]):
            row = dict(record)
            row["global_ordinal"] = cursor + local_ordinal
            eligible.append(row)
        source["eligible"] = eligible
        source["ordinal_start"] = cursor
        cursor += len(eligible)
        source["ordinal_stop_exclusive"] = cursor
        splits[split] = source
    document: dict[str, Any] = {
        "schema": FULL_CENSUS_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline_commit": pipeline_commit,
        "split_order": list(FULL_SPLITS),
        "publisher_plot_count": sum(
            int(splits[split]["publisher_plot_count"]) for split in FULL_SPLITS
        ),
        "eligible_count": cursor,
        "excluded_count": sum(
            int(splits[split]["excluded_count"]) for split in FULL_SPLITS
        ),
        "splits": splits,
    }
    document["identity"] = {"census_sha256": canonical_sha256(document)}
    validate_full_census(
        document,
        expected_commit=pipeline_commit,
        expected_publisher_count=expected_publisher_count,
    )
    return document


def validate_full_census(
    census: Mapping[str, Any],
    expected_commit: str | None = None,
    expected_publisher_count: int = PUBLISHER_PLOT_COUNT,
) -> None:
    if census.get("schema") != FULL_CENSUS_SCHEMA:
        raise ValueError("unsupported Task 240 Full census schema")
    if census.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("Full census task identity mismatch")
    if census.get("split_order") != list(FULL_SPLITS):
        raise ValueError("Full census split order mismatch")
    if expected_commit and census.get("pipeline_commit") != expected_commit:
        raise ValueError("Full census producing commit mismatch")
    unsigned = dict(census)
    identity = unsigned.pop("identity", None)
    if identity != {"census_sha256": canonical_sha256(unsigned)}:
        raise ValueError("Full census digest mismatch")
    cursor = 0
    publisher_total = excluded_total = 0
    sample_ids: set[str] = set()
    for split in FULL_SPLITS:
        report = census["splits"][split]
        if report["split"] != split or int(report["ordinal_start"]) != cursor:
            raise ValueError(f"Full census ordinal start mismatch for {split}")
        eligible = report["eligible"]
        exclusions = report["exclusions"]
        if len(eligible) != int(report["eligible_count"]):
            raise ValueError(f"Full census eligible count mismatch for {split}")
        if len(exclusions) != int(report["excluded_count"]):
            raise ValueError(f"Full census exclusion count mismatch for {split}")
        image_ids = [int(row["image_index"]) for row in eligible + exclusions]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError(f"Full census duplicate image index in {split}")
        if len(image_ids) != int(report["publisher_plot_count"]):
            raise ValueError(f"Full census publisher count mismatch for {split}")
        for local_ordinal, row in enumerate(eligible):
            expected_ordinal = cursor + local_ordinal
            if int(row["global_ordinal"]) != expected_ordinal:
                raise ValueError(f"Full census non-contiguous ordinal in {split}")
            sample_id = f"{TASK_ID}_{TASK_NAME}_{expected_ordinal:09d}"
            if sample_id in sample_ids:
                raise ValueError("Full census duplicate global Sample ID")
            sample_ids.add(sample_id)
        cursor += len(eligible)
        if int(report["ordinal_stop_exclusive"]) != cursor:
            raise ValueError(f"Full census ordinal stop mismatch for {split}")
        publisher_total += int(report["publisher_plot_count"])
        excluded_total += len(exclusions)
    if cursor != int(census["eligible_count"]):
        raise ValueError("Full census total eligible count mismatch")
    if publisher_total != int(census["publisher_plot_count"]):
        raise ValueError("Full census total publisher count mismatch")
    if publisher_total != expected_publisher_count:
        raise ValueError(
            "Full census does not match the publisher-declared plot universe: "
            f"expected={expected_publisher_count} observed={publisher_total}"
        )
    if excluded_total != int(census["excluded_count"]):
        raise ValueError("Full census total exclusion count mismatch")
    if cursor + excluded_total != publisher_total:
        raise ValueError("Full census does not account for every publisher plot")
