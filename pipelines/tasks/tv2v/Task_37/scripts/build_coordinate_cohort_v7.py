#!/usr/bin/env python3
"""Freeze the Task 37 v7 coordinate-safe 1,000-sample cohort."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import pipeline as task_pipeline  # noqa: E402
from src.pipeline.config import TARGET_SAMPLE_COUNT  # noqa: E402
from src.pipeline.continuity import (  # noqa: E402
    CONTINUITY_SCHEMA,
    FIXED_CROWN_RADIUS,
    FIXED_CROWN_SEARCH_RADIUS_X,
    FIXED_CROWN_SEARCH_RADIUS_Y,
    MIN_FIXED_CROWN_INPUT_GREEN_HITS,
    MIN_FIXED_CROWN_TARGET_GREEN_HITS,
    MIN_INPUT_GREEN_HITS,
    MIN_TARGET_GREEN_HITS,
    MIN_TARGET_GREEN_RETENTION,
    PROFILE_ANCHOR_METHOD,
    PROFILE_MATCH_RADIUS,
)


FIXED_PREFIXES = ("hoyer-", "aberystwyth-")
FIXED_REQUIRED = 489
NONFIXED_REQUIRED = TARGET_SAMPLE_COUNT - FIXED_REQUIRED


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact(path: Path, *, schema: str | None = None) -> dict[str, Any]:
    result = {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }
    if schema is not None:
        result["schema"] = schema
    return result


def _config_artifact(path: Path, *, schema: str) -> dict[str, Any]:
    return {
        "schema": schema,
        "path": f"config/{path.name}",
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _enrich_fixed(source: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(source)
    result.pop("candidate_id", None)
    result.pop("semantic_score", None)
    result["semantic_profile"] = "excess-green-growth-v2"
    result["raw_camera_region"] = result["input_frames"][0]["camera_region"]
    input_end = _parse_time(result["input_frames"][-1]["capture_timestamp"])
    target_start = _parse_time(result["target_frames"][0]["capture_timestamp"])
    target_end = _parse_time(result["target_frames"][-1]["capture_timestamp"])
    result["boundary_gap_seconds"] = (target_start - input_end).total_seconds()
    result["prediction_horizon_seconds"] = (target_end - input_end).total_seconds()
    result["prompt_days"] = round(result["prediction_horizon_seconds"] / 86400)
    return result


def _continuity_policy() -> dict[str, Any]:
    return {
        "schema": CONTINUITY_SCHEMA,
        "endpoint_pair": "final Input capture to final Target capture",
        "scope": "all 1,000 selected samples",
        "selection": (
            "fixed plant/pot identity evidence for tray sources, single-versioned-video "
            "observation continuity for Commons sources, and stable per-seed annotation "
            "identity within one fixed GermPred petri-dish sequence"
        ),
        "profile_match_radius": PROFILE_MATCH_RADIUS,
        "profile_anchor_method": PROFILE_ANCHOR_METHOD,
        "minimum_input_green_hits": MIN_INPUT_GREEN_HITS,
        "minimum_target_green_hits": MIN_TARGET_GREEN_HITS,
        "minimum_target_green_retention": MIN_TARGET_GREEN_RETENTION,
        "fixed_crown_search_radius_x": FIXED_CROWN_SEARCH_RADIUS_X,
        "fixed_crown_search_radius_y": FIXED_CROWN_SEARCH_RADIUS_Y,
        "fixed_crown_radius": FIXED_CROWN_RADIUS,
        "minimum_fixed_crown_input_green_hits": MIN_FIXED_CROWN_INPUT_GREEN_HITS,
        "minimum_fixed_crown_target_green_hits": MIN_FIXED_CROWN_TARGET_GREEN_HITS,
    }


def _verify_unique_frames(sources: list[dict[str, Any]]) -> dict[str, int]:
    members: set[tuple[str, str]] = set()
    relative_keys: set[tuple[str, str]] = set()
    byte_hashes: set[str] = set()
    decoded_hashes: set[str] = set()
    video_ordinals: set[tuple[str, int]] = set()
    for source in sources:
        release_id = source["release_id"]
        for frame in source["input_frames"] + source["target_frames"]:
            member = (release_id, frame["archive_member"])
            relative_key = (release_id, frame["relative_key"])
            byte_hash = frame["sha256"]
            decoded_hash = frame["quality"]["decoded_pixel_sha256"]
            if (
                member in members
                or relative_key in relative_keys
                or byte_hash in byte_hashes
                or decoded_hash in decoded_hashes
            ):
                raise ValueError("selected cohort reuses a Raw frame identity")
            members.add(member)
            relative_keys.add(relative_key)
            byte_hashes.add(byte_hash)
            decoded_hashes.add(decoded_hash)
            if frame.get("quality_method") == "pillow-box-gray-v1":
                ordinal = (release_id, int(frame["source_frame_index"]))
                if ordinal in video_ordinals:
                    raise ValueError("selected cohort reuses a source-video frame ordinal")
                video_ordinals.add(ordinal)
    return {
        "archive_member_count": len(members),
        "relative_key_count": len(relative_keys),
        "byte_sha256_count": len(byte_hashes),
        "decoded_pixel_sha256_count": len(decoded_hashes),
        "source_video_ordinal_count": len(video_ordinals),
    }


def _audit_map(preaudit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = preaudit.get("results")
    if not isinstance(rows, list) or preaudit.get("audited_count") != 1000:
        raise ValueError("coordinate pre-audit is incomplete")
    return {row["source_id"]: row for row in rows}


def _validate_final_audit(
    audit: dict[str, Any], sources: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if (
        audit.get("schema") != "task37-selected-pot-slot-continuity-audit/2"
        or audit.get("status") != "PASS"
        or audit.get("sample_count") != TARGET_SAMPLE_COUNT
        or audit.get("endpoint_count") != TARGET_SAMPLE_COUNT * 2
        or audit.get("pass_count") != TARGET_SAMPLE_COUNT
        or audit.get("worker_failure_count") != 0
    ):
        raise ValueError("selected continuity audit did not pass exactly 1,000 samples")
    samples = audit.get("samples")
    if not isinstance(samples, list) or len(samples) != TARGET_SAMPLE_COUNT:
        raise ValueError("selected continuity audit sample rows are incomplete")
    for source, sample in zip(sources, samples, strict=True):
        if (
            sample.get("index") != source["index"]
            or sample.get("source_id") != source["source_id"]
        ):
            raise ValueError("selected continuity audit identity drifted")
        for field in ("quality", "semantic_quality", "continuity_quality"):
            if not isinstance(sample.get(field), dict):
                raise ValueError(f"selected continuity audit lacks measured {field}")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-inventory", type=Path, required=True)
    parser.add_argument("--coordinate-preaudit", type=Path, required=True)
    parser.add_argument("--coordinate-summary", type=Path, required=True)
    parser.add_argument("--fixed-capacity", type=Path, required=True)
    parser.add_argument(
        "--generation-preaudit",
        type=Path,
        help="Optional exact generation-time audit whose failed fixed identities must be excluded.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--continuity-audit", type=Path)
    args = parser.parse_args()

    old = _load(args.old_inventory)
    preaudit = _load(args.coordinate_preaudit)
    summary = _load(args.coordinate_summary)
    capacity = _load(args.fixed_capacity)
    if (
        summary.get("status") != "FAIL"
        or summary.get("audit", {}).get("fail_count") != 155
        or summary.get("audit", {}).get("worker_failure_count") != 0
    ):
        raise ValueError("coordinate repair summary does not bind the 155 invalid pairs")
    if (
        capacity.get("status") != "PASS"
        or capacity.get("continuity_schema") != CONTINUITY_SCHEMA
        or capacity.get("matched_count") != len(capacity.get("selected_matching", []))
        or capacity.get("matched_count", 0) < FIXED_REQUIRED
    ):
        raise ValueError("coordinate-safe fixed capacity is insufficient")

    preaudit_by_id = _audit_map(preaudit)
    excluded_fixed_ids: set[str] = set()
    generation_preaudit: dict[str, Any] | None = None
    if args.generation_preaudit is not None:
        generation_preaudit = _load(args.generation_preaudit)
        if (
            generation_preaudit.get("schema")
            != "task37-selected-pot-slot-continuity-audit/2"
            or generation_preaudit.get("status") != "FAIL"
            or generation_preaudit.get("sample_count") != TARGET_SAMPLE_COUNT
            or generation_preaudit.get("fail_count", 0) < 1
            or generation_preaudit.get("worker_failure_count") != 0
        ):
            raise ValueError("generation-time pre-audit is not a complete failed cohort audit")
        rows = generation_preaudit.get("samples")
        if not isinstance(rows, list) or len(rows) != TARGET_SAMPLE_COUNT:
            raise ValueError("generation-time pre-audit rows are incomplete")
        for row in rows:
            if row.get("status") != "FAIL":
                continue
            release_id = row.get("release_id")
            source_id = row.get("source_id")
            if (
                not isinstance(release_id, str)
                or not release_id.startswith(FIXED_PREFIXES)
                or not isinstance(source_id, str)
            ):
                raise ValueError("generation-time failure is outside replaceable fixed sources")
            excluded_fixed_ids.add(source_id)
        if len(excluded_fixed_ids) != generation_preaudit["fail_count"]:
            raise ValueError("generation-time failed identity count drifted")
    nonfixed = []
    for source in old["sources"]:
        if source["release_id"].startswith(FIXED_PREFIXES):
            continue
        audit_row = preaudit_by_id.get(source["source_id"])
        if audit_row is None or audit_row.get("status") != "PASS":
            raise ValueError(f"retained non-fixed source failed v4 audit: {source['source_id']}")
        retained = deepcopy(source)
        retained["continuity_quality"] = deepcopy(audit_row["continuity_quality"])
        nonfixed.append(retained)
    if len(nonfixed) != NONFIXED_REQUIRED:
        raise ValueError(f"expected {NONFIXED_REQUIRED} retained non-fixed samples")

    fixed = [
        _enrich_fixed(source)
        for source in capacity["selected_matching"]
        if source["source_id"] not in excluded_fixed_ids
    ]
    fixed.sort(key=task_pipeline._source_sort_key)
    if len(fixed) < FIXED_REQUIRED:
        raise ValueError("generation-time exclusions leave insufficient fixed capacity")
    fixed = fixed[:FIXED_REQUIRED]
    sources = nonfixed + fixed
    sources.sort(key=task_pipeline._source_sort_key)
    for index, source in enumerate(sources):
        source["index"] = index
    if len(sources) != TARGET_SAMPLE_COUNT:
        raise ValueError("coordinate repair did not freeze exactly 1,000 samples")
    unique = _verify_unique_frames(sources)
    if not all(value == TARGET_SAMPLE_COUNT * 48 for key, value in unique.items() if key != "source_video_ordinal_count"):
        raise ValueError("coordinate repair selected identity counts differ from 48,000")

    continuity_audit: dict[str, Any] | None = None
    if args.continuity_audit is not None:
        continuity_audit = _load(args.continuity_audit)
        audited_samples = _validate_final_audit(continuity_audit, sources)
        for source, sample in zip(sources, audited_samples, strict=True):
            source["quality"] = deepcopy(sample["quality"])
            source["semantic_quality"] = deepcopy(sample["semantic_quality"])
            source["continuity_quality"] = deepcopy(sample["continuity_quality"])
            task_pipeline._validate_sample_quality(source["quality"])
            task_pipeline._validate_semantic_quality(
                source["semantic_quality"],
                profile=source["semantic_profile"],
                sample_quality=source["quality"],
                horti=source["release_id"].startswith("horti-"),
            )
            task_pipeline._validate_continuity_quality(source["continuity_quality"])

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    semantic_path = output_root / "semantic_growth_repair_audit.json"
    repair_path = output_root / "continuity_repair_audit.json"
    draft_path = output_root / "sources.draft.json"
    final_path = output_root / "sources.json"
    construction_counts = Counter(source["construction_method"] for source in sources)
    release_counts = Counter(source["release_id"] for source in sources)
    split_counts = Counter(source["split"] for source in sources)
    regime_counts = Counter(source["regime"]["type"] for source in sources)
    candidate_count = int(capacity["candidate_count"]) + NONFIXED_REQUIRED
    strict_pass_count = int(capacity["strict_candidate_count"]) + NONFIXED_REQUIRED
    semantic_audit = {
        "schema": "task37-semantic-growth-repair-candidate-audit/1",
        "status": "PASS",
        "candidate_count": candidate_count,
        "strict_pass_count": strict_pass_count,
        "selected_count": TARGET_SAMPLE_COUNT,
        "selected_fixed_count": FIXED_REQUIRED,
        "selected_nonfixed_count": NONFIXED_REQUIRED,
        "selected_horti_count": sum(source["release_id"].startswith("horti-") for source in sources),
        "selected_nonhorti_count": sum(not source["release_id"].startswith("horti-") for source in sources),
        "selected_raw_frame_count": TARGET_SAMPLE_COUNT * 48,
        "audited_selected_count": TARGET_SAMPLE_COUNT,
        "semantic_policy": deepcopy(old["semantic_policy"]),
        "pre_repair_semantic_audit": deepcopy(old["candidate_audit"]["pre_repair_semantic_audit"]),
        "input_artifacts": {
            "old_inventory": _artifact(args.old_inventory),
            "coordinate_pre_audit": _artifact(args.coordinate_preaudit, schema=preaudit["schema"]),
            "coordinate_summary": _artifact(args.coordinate_summary, schema=summary["schema"]),
            "fixed_capacity": _artifact(args.fixed_capacity, schema=capacity["schema"]),
            **(
                {
                    "generation_pre_audit": _artifact(
                        args.generation_preaudit,
                        schema=generation_preaudit["schema"],
                    )
                }
                if args.generation_preaudit is not None
                and generation_preaudit is not None
                else {}
            ),
        },
        "fixed_capacity": {
            "matched_count": capacity["matched_count"],
            "selected_count": FIXED_REQUIRED,
            "strict_candidate_count": capacity["strict_candidate_count"],
            "release_counts": capacity["release_counts"],
            "crop_policy": capacity["continuity_policy"],
        },
        "selected_construction_method_counts": dict(sorted(construction_counts.items())),
        "globally_unique_archive_member_count": unique["archive_member_count"],
        "globally_unique_relative_key_count": unique["relative_key_count"],
        "globally_unique_byte_sha256_count": unique["byte_sha256_count"],
        "globally_unique_decoded_pixel_sha256_count": unique["decoded_pixel_sha256_count"],
        "globally_unique_source_video_ordinal_count": unique["source_video_ordinal_count"],
        "selected_results": [
            {
                "index": source["index"],
                "source_id": source["source_id"],
                "release_id": source["release_id"],
                "crop_box": source["crop_box"],
                "prompt_days": source["prompt_days"],
                "quality": source["quality"],
                "semantic_quality": source["semantic_quality"],
                "continuity_quality": source["continuity_quality"],
                "all_48_frames_quality_status": "PASS",
                "status": "PASS",
            }
            for source in sources
        ],
    }
    _write(semantic_path, semantic_audit)

    repair_audit: dict[str, Any] = {
        "schema": "task37-semantic-continuity-repair-candidate-audit/3",
        "status": "PASS" if args.continuity_audit else "PENDING_SELECTED_AUDIT",
        "original_selected_count": TARGET_SAMPLE_COUNT,
        "original_continuity_fail_count": summary["audit"]["fail_count"],
        "selected_count": TARGET_SAMPLE_COUNT,
        "selected_fixed_count": FIXED_REQUIRED,
        "retained_nonfixed_count": NONFIXED_REQUIRED,
        "fixed_capacity_matched_count": capacity["matched_count"],
        "generation_metric_fail_count": len(excluded_fixed_ids),
        "continuity_schema": CONTINUITY_SCHEMA,
        "coordinate_reaudit": _artifact(args.coordinate_summary, schema=summary["schema"]),
        "fixed_capacity": _artifact(args.fixed_capacity, schema=capacity["schema"]),
        "original_continuity_audit": deepcopy(
            old["identity_repair_audit"]["original_continuity_audit"]
        ),
    }

    inventory = deepcopy(old)
    inventory["candidate_count"] = candidate_count
    inventory["continuity_policy"] = _continuity_policy()
    inventory["selection_policy"] = (
        "Freeze exactly 1,000 strict frame-disjoint real pairs: 489 coordinate-safe "
        "fixed-grid samples selected with rendered full-or-partial-cell continuity plus "
        "511 unchanged non-fixed v4 PASS samples; exclude every identity rejected by the "
        "exact generation-time endpoint audit before deterministic selection."
    )
    inventory["release_counts"] = dict(sorted(release_counts.items()))
    inventory["split_counts"] = dict(sorted(split_counts.items()))
    inventory["regime_type_counts"] = dict(sorted(regime_counts.items()))
    inventory["selected_raw_frame_count"] = TARGET_SAMPLE_COUNT * 48
    inventory["sources"] = sources
    inventory["candidate_audit"] = {
        **_config_artifact(
            semantic_path,
            schema="task37-semantic-growth-repair-candidate-audit/1",
        ),
        "candidate_count": candidate_count,
        "strict_pass_count": strict_pass_count,
        "selected_count": TARGET_SAMPLE_COUNT,
        "selected_nonhorti_count": semantic_audit["selected_nonhorti_count"],
        "selected_horti_count": semantic_audit["selected_horti_count"],
        "selected_raw_frame_count": TARGET_SAMPLE_COUNT * 48,
        "audited_selected_count": TARGET_SAMPLE_COUNT,
        "pre_repair_semantic_audit": deepcopy(
            semantic_audit["pre_repair_semantic_audit"]
        ),
    }

    if args.continuity_audit is None:
        _write(repair_path, repair_audit)
        inventory["identity_repair_audit"] = None
        inventory["continuity_audit"] = None
        _write(draft_path, inventory)
        print(
            json.dumps(
                {
                    "status": "DRAFT",
                    "sample_count": len(sources),
                    "fixed_count": len(fixed),
                    "nonfixed_count": len(nonfixed),
                    "output": str(draft_path),
                },
                sort_keys=True,
            )
        )
        return 0

    assert continuity_audit is not None
    continuity_record = _config_artifact(
        args.continuity_audit,
        schema="task37-selected-pot-slot-continuity-audit/2",
    )
    continuity_record.update(
        {
            "sample_count": TARGET_SAMPLE_COUNT,
            "endpoint_count": TARGET_SAMPLE_COUNT * 2,
            "pass_count": TARGET_SAMPLE_COUNT,
        }
    )
    repair_audit["selected_continuity_audit"] = continuity_record
    _write(repair_path, repair_audit)
    inventory["identity_repair_audit"] = {
        **_config_artifact(
            repair_path,
            schema="task37-semantic-continuity-repair-candidate-audit/3",
        ),
        "original_selected_count": TARGET_SAMPLE_COUNT,
        "selected_count": TARGET_SAMPLE_COUNT,
        "original_continuity_audit": deepcopy(
            repair_audit["original_continuity_audit"]
        ),
    }
    inventory["continuity_audit"] = continuity_record
    _write(final_path, inventory)
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": len(sources),
                "fixed_count": len(fixed),
                "nonfixed_count": len(nonfixed),
                "candidate_count": candidate_count,
                "strict_pass_count": strict_pass_count,
                "output": str(final_path),
                "sha256": _sha256(final_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
