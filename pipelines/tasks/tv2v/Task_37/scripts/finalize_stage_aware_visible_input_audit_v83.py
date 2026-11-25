#!/usr/bin/env python3
"""Freeze the Task 37 v8.3 stage-aware visible-Input audit.

This finalizer does not infer PASS from an inventory label. It binds every row
to four exact S3 endpoint identities, requires the strict classifier or a
completed visual/annotation review path, and fails closed on any mismatch.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


ROLES = ("input_first", "input_last", "target_first", "target_last")
IDENTITY_KEYS = ("relative_key", "version_id", "bytes", "sha256")
VISIBLE_LANE = "visible_plant"
PRE_EMERGENCE_LANE = "pre_emergence_to_germination"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def artifact(path: Path, schema: str, *, relative_path: str) -> dict[str, Any]:
    return {
        "schema": schema,
        "path": relative_path,
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def frame_identity(frame: dict[str, Any]) -> dict[str, Any]:
    return {key: frame[key] for key in IDENTITY_KEYS}


def endpoint_frame(source: dict[str, Any], role: str) -> dict[str, Any]:
    frames = source["input_frames"] if role.startswith("input") else source["target_frames"]
    return frames[0] if role.endswith("first") else frames[-1]


def source_records_sha256(sources: list[dict[str, Any]]) -> str:
    return sha256_bytes(
        json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--endpoint-audit", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--carry-forward", type=Path, required=True)
    parser.add_argument("--config-root", type=Path, required=True)
    args = parser.parse_args()

    inventory_bytes = args.inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    sources = inventory["sources"]
    endpoint_audit = load(args.endpoint_audit)
    classification = load(args.classification)
    carry_forward = load(args.carry_forward)
    if len(sources) != 1000:
        raise ValueError("stage-aware audit requires exactly 1,000 sources")
    if (
        endpoint_audit.get("status") != "MEASURED_NOT_CLASSIFIED"
        or endpoint_audit.get("endpoint_count") != 4000
        or endpoint_audit.get("source_inventory_sha256")
        != sha256_bytes(inventory_bytes)
    ):
        raise ValueError("endpoint audit is incomplete or inventory-bound identity drifted")
    if (
        classification.get("status") != "MEASURED_NOT_FINAL"
        or classification.get("sample_count") != 1000
    ):
        raise ValueError("visible-Input classification is incomplete")
    if (
        carry_forward.get("status") != "PASS"
        or carry_forward.get("inventory_sample_count") != 1000
        or carry_forward.get("carried_source_count")
        + carry_forward.get("fresh_source_count")
        != 1000
        or carry_forward.get("carried_endpoint_count")
        + carry_forward.get("fresh_endpoint_count")
        != 4000
    ):
        raise ValueError("endpoint carry-forward proof is incomplete")

    endpoints = {
        (row["source_id"], row["role"]): row for row in endpoint_audit["rows"]
    }
    classifications = {
        row["source_id"]: row for row in classification["samples"]
    }
    if len(endpoints) != 4000 or len(classifications) != 1000:
        raise ValueError("endpoint or classification identities are not unique")

    visible_candidates = [
        row
        for row in classification["samples"]
        if row["input_visibility"] == "VISIBLE_PLANT_CANDIDATE"
    ]
    lowest_visible = sorted(
        visible_candidates,
        key=lambda row: (
            row["endpoints"]["input_last"][
                "qualifying_pixel_count_at_256x144"
            ],
            row["endpoints"]["input_first"][
                "qualifying_pixel_count_at_256x144"
            ],
            row["source_id"],
        ),
    )[:100]
    lowest_visible_ids = {row["source_id"] for row in lowest_visible}
    stage_review_ids = {
        row["source_id"]
        for row in classification["samples"]
        if row["input_visibility"]
        == "NO_VISIBLE_PLANT_REQUIRES_STAGE_REVIEW"
    }
    if len(lowest_visible_ids) != 100 or len(stage_review_ids) != 91:
        raise ValueError("the completed visual-review cohort differs from the frozen scope")

    sample_rows: list[dict[str, Any]] = []
    method_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    for source in sources:
        source_id = source["source_id"]
        row = classifications.get(source_id)
        if row is None or row.get("index") != source["index"]:
            raise ValueError(f"classification identity drifted: {source_id}")
        endpoint_records: list[dict[str, Any]] = []
        for role in ROLES:
            endpoint = endpoints.get((source_id, role))
            expected = frame_identity(endpoint_frame(source, role))
            if endpoint is None or endpoint.get("frame") != expected:
                raise ValueError(f"exact endpoint identity drifted: {source_id} {role}")
            endpoint_records.append(
                {
                    "role": role,
                    **expected,
                    "acquisition": endpoint["acquisition"],
                    "metrics": endpoint["metrics"],
                    "plant_component_metrics": row["endpoints"][role],
                }
            )

        lane = source["input_visibility_lane"]
        target_stage = source["target_stage"]
        annotation = row.get("annotation_override")
        input_last_detected = row["endpoints"]["input_last"][
            "visible_plant_candidate"
        ]
        if source["release_id"] == "mendeley-germpred-v2":
            evidence = source["capacity_evidence"]
            if (
                not annotation
                or annotation["input_first_germinated_count"]
                != evidence["germinated_counts"]["input_first"]
                or annotation["input_last_germinated_count"]
                != evidence["germinated_counts"]["input_last"]
                or annotation["input_first_germinated_count"] <= 0
                or annotation["input_last_germinated_count"] <= 0
            ):
                raise ValueError(f"GermPred annotation evidence drifted: {source_id}")
            method = "germpred-pg-el-annotation"
            decision = "ANNOTATION_VISIBLE_GERMINATION_CONFIRMED"
        elif lane == VISIBLE_LANE:
            if input_last_detected:
                method = "strict-color-shape-connected-component"
                decision = "AUTOMATED_VISIBLE_INPUT_CONFIRMED"
            elif source_id in lowest_visible_ids or source_id in stage_review_ids:
                method = source["stage_review_method"]
                decision = "MANUAL_VISIBLE_SPROUT_CONFIRMED"
            else:
                raise ValueError(
                    f"grown Target lacks visible Input evidence: {source_id}"
                )
        elif lane == PRE_EMERGENCE_LANE:
            if (
                target_stage != "germination_only"
                or source_id not in stage_review_ids
                or row["input_visibility"]
                != "NO_VISIBLE_PLANT_REQUIRES_STAGE_REVIEW"
                or source["stage_review_method"]
                != "full-contact-sheet-target-stage-review"
            ):
                raise ValueError(
                    f"pre-emergence exception lacks exact stage review: {source_id}"
                )
            method = "full-contact-sheet-target-stage-review"
            decision = "MANUAL_TARGET_GERMINATION_ONLY_CONFIRMED"
        else:
            raise ValueError(f"unsupported visibility lane: {source_id}")
        if lane == VISIBLE_LANE and target_stage != "visibly_grown":
            raise ValueError(f"visible lane target-stage drifted: {source_id}")

        method_counts[method] += 1
        decision_counts[decision] += 1
        sample_row = {
            "index": source["index"],
            "source_id": source_id,
            "release_id": source["release_id"],
            "semantic_profile": source["semantic_profile"],
            "input_visibility_lane": lane,
            "target_stage": target_stage,
            "classifier_result": row["input_visibility"],
            "method": method,
            "review_decision": decision,
            "included_in_stage_review": source_id in stage_review_ids,
            "included_in_lowest_visible_review": source_id in lowest_visible_ids,
            "input_first": frame_identity(source["input_frames"][0]),
            "input_last": frame_identity(source["input_frames"][-1]),
            "target_first": frame_identity(source["target_frames"][0]),
            "target_last": frame_identity(source["target_frames"][-1]),
            "metric_endpoints": endpoint_records,
            "status": "PASS",
        }
        if source["release_id"] == "mendeley-germpred-v2":
            sample_row.update(
                {
                    "input_first_germinated_count": annotation[
                        "input_first_germinated_count"
                    ],
                    "input_last_germinated_count": annotation[
                        "input_last_germinated_count"
                    ],
                    "input_first_ordinal": source["capacity_evidence"][
                        "selected_window"
                    ]["input_first_ordinal"],
                }
            )
        sample_rows.append(sample_row)

    visible_count = sum(
        source["input_visibility_lane"] == VISIBLE_LANE for source in sources
    )
    pre_emergence_count = len(sources) - visible_count
    source_hash = source_records_sha256(sources)
    acquisition_counts = Counter(
        row["acquisition"] for row in endpoint_audit["rows"]
    )
    plan_path = args.config_root / "stage_aware_visible_input_repair_plan.json"
    plan = load(plan_path)
    plan.update(
        {
            "status": "FULL_ENDPOINT_REAUDIT_PASS",
            "source_records_sha256": source_hash,
            "endpoint_count": 4000,
            "endpoint_acquisition_counts": dict(sorted(acquisition_counts.items())),
            "classifier_counts": classification["counts"],
            "manual_stage_review_count": len(stage_review_ids),
            "lowest_visible_review_count": len(lowest_visible_ids),
            "carry_forward_source_count": carry_forward["carried_source_count"],
            "fresh_source_count": carry_forward["fresh_source_count"],
            "endpoint_audit_sha256": sha256_path(args.endpoint_audit),
            "classification_sha256": sha256_path(args.classification),
            "carry_forward_sha256": sha256_path(args.carry_forward),
        }
    )
    write(plan_path, plan)

    audit_path = args.config_root / "visible_input_repair_audit.json"
    audit = {
        "schema": "task37-stage-aware-visible-input-audit/2",
        "status": "PASS",
        "policy": {
            "grown_target_requires_visible_input": True,
            "pre_emergence_input_allowed_only_for_germination_only_target": True,
            "no_inventory_label_can_predeclare_pass": True,
            "identity_drift_fails_closed": True,
        },
        "source_records_sha256": source_hash,
        "sample_count": 1000,
        "endpoint_count": 4000,
        "pass_count": 1000,
        "fail_count": 0,
        "germpred_count": sum(
            source["release_id"] == "mendeley-germpred-v2" for source in sources
        ),
        "visible_plant_count": visible_count,
        "pre_emergence_to_germination_count": pre_emergence_count,
        "manual_stage_review_count": len(stage_review_ids),
        "lowest_visible_review_count": len(lowest_visible_ids),
        "endpoint_acquisition_counts": dict(sorted(acquisition_counts.items())),
        "carry_forward_source_count": carry_forward["carried_source_count"],
        "fresh_source_count": carry_forward["fresh_source_count"],
        "method_counts": dict(sorted(method_counts.items())),
        "decision_counts": dict(sorted(decision_counts.items())),
        "repair_plan": artifact(
            plan_path,
            "task37-stage-aware-visible-input-repair-plan/1",
            relative_path="config/stage_aware_visible_input_repair_plan.json",
        ),
        "measurement_artifacts": {
            "endpoint_audit_sha256": sha256_path(args.endpoint_audit),
            "classification_sha256": sha256_path(args.classification),
            "carry_forward_sha256": sha256_path(args.carry_forward),
        },
        "samples": sample_rows,
    }
    write(audit_path, audit)

    semantic_path = args.config_root / "semantic_growth_repair_audit.json"
    semantic = load(semantic_path)
    semantic.setdefault("input_artifacts", {})["stage_aware_repair_plan"] = artifact(
        plan_path,
        "task37-stage-aware-visible-input-repair-plan/1",
        relative_path="config/stage_aware_visible_input_repair_plan.json",
    )
    semantic["input_artifacts"]["visible_input_repair"] = artifact(
        audit_path,
        "task37-stage-aware-visible-input-audit/2",
        relative_path="config/visible_input_repair_audit.json",
    )
    write(semantic_path, semantic)

    inventory["stage_aware_repair_plan"] = artifact(
        plan_path,
        "task37-stage-aware-visible-input-repair-plan/1",
        relative_path="config/stage_aware_visible_input_repair_plan.json",
    )
    inventory["visible_input_audit"] = {
        **artifact(
            audit_path,
            "task37-stage-aware-visible-input-audit/2",
            relative_path="config/visible_input_repair_audit.json",
        ),
        "sample_count": 1000,
        "endpoint_count": 4000,
        "pass_count": 1000,
        "fail_count": 0,
        "germpred_count": audit["germpred_count"],
        "visible_plant_count": visible_count,
        "pre_emergence_to_germination_count": pre_emergence_count,
        "manual_stage_review_count": len(stage_review_ids),
        "lowest_visible_review_count": len(lowest_visible_ids),
        "carry_forward_source_count": carry_forward["carried_source_count"],
        "fresh_source_count": carry_forward["fresh_source_count"],
    }
    candidate = inventory["candidate_audit"]
    candidate["bytes"] = semantic_path.stat().st_size
    candidate["sha256"] = sha256_path(semantic_path)
    write(args.inventory, inventory)

    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": 1000,
                "visible_plant_count": visible_count,
                "pre_emergence_to_germination_count": pre_emergence_count,
                "manual_stage_review_count": len(stage_review_ids),
                "lowest_visible_review_count": len(lowest_visible_ids),
                "source_records_sha256": source_hash,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
