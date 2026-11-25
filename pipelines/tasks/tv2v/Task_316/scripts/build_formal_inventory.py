#!/usr/bin/env python3
"""Build the sealed, deterministic Task 316 Full candidate inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stream_extract_selected import validate_plan  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_POLICY,
    ALIGNMENT_THRESHOLDS_FROZEN,
    MINIMUM_TRIANGLE_AREA_M2,
    RIGID_OBJECT_ALLOWLIST,
    RIGID_OBJECT_POLICY_FROZEN,
    WINDOW_POLICY,
    WINDOW_POLICY_FROZEN,
    rigid_object_identity_allowed,
)
from src.pipeline.inventory import (  # noqa: E402
    INVENTORY_SCHEMA,
    canonical_digest,
    contiguous_windows,
    formal_sample_id,
    mano_record_passes,
    validate_candidate_identity_order,
    visual_record_passes,
    visual_side_passes,
)
from src.pipeline.object_mesh import load_geometry_only_obj  # noqa: E402


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse JSON: {path}") from exc


def verify_signed_report(path: Path):
    report = load_json(path)
    digest = report.get("report_digest")
    unsigned = {key: value for key, value in report.items() if key != "report_digest"}
    if digest != canonical_digest(unsigned):
        raise ValueError(f"report digest mismatch: {path}")
    return report


def unique_by(records, key, *, label):
    result = {}
    for record in records:
        identity = record.get(key)
        if not isinstance(identity, str) or not identity or identity in result:
            raise ValueError(f"{label} has a missing or duplicate {key}")
        result[identity] = record
    return result


def object_pose_bounds(path: Path) -> tuple[int, int]:
    raw = load_json(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"object pose must be a non-empty object: {path}")
    try:
        frames = sorted(int(key) for key in raw if isinstance(key, str) and key.isdigit())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"object pose has invalid frame keys: {path}") from exc
    if len(frames) != len(raw) or len(set(frames)) != len(frames):
        raise ValueError(f"object pose has invalid or duplicate frame keys: {path}")
    return frames[0], frames[-1]


def validate_contact_mesh(path: Path, expected_sha256: str):
    mesh = load_geometry_only_obj(path, expected_sha256=expected_sha256)
    triangles = mesh.vertices[mesh.faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        ),
        axis=1,
    )
    if np.any(areas < MINIMUM_TRIANGLE_AREA_M2):
        raise ValueError(
            f"mesh contains triangles below {MINIMUM_TRIANGLE_AREA_M2} m^2"
        )


def selected_hand_files(unit, hand_root: Path) -> dict[str, str]:
    session = unit["session"]
    sequence_key = f"{int(unit['sequence']):03d}"
    relative = {
        "calibration": f"{session}/optim_params.txt",
        "parameters": f"{session}/params/{sequence_key}.json",
        "chosen_left": (
            f"{session}/keypoints_3d/{sequence_key}/chosen_frames_left.json"
        ),
        "chosen_right": (
            f"{session}/keypoints_3d/{sequence_key}/chosen_frames_right.json"
        ),
        "dense_left": f"{session}/keypoints_3d/{sequence_key}/left.jsonl",
        "dense_right": f"{session}/keypoints_3d/{sequence_key}/right.jsonl",
    }
    result = {}
    for label, member in relative.items():
        path = hand_root / member
        if not path.is_file():
            raise ValueError(f"missing materialized hand member: {member}")
        result[label] = {"member": member, "sha256": file_sha256(path)}
    return result


def run(args):
    if (
        not WINDOW_POLICY_FROZEN
        or not ALIGNMENT_THRESHOLDS_FROZEN
        or not RIGID_OBJECT_POLICY_FROZEN
    ):
        raise ValueError(
            "formal inventory requires frozen window/alignment/object-rigidity policy"
        )
    plan = load_json(args.materialization_plan)
    validate_plan(plan)
    object_plan = load_json(args.object_materialization_plan)
    if (
        object_plan.get("full_materialization_plan_digest") != plan["plan_digest"]
        or object_plan.get("source_unit_count") != len(plan["source_units"])
    ):
        raise ValueError("object and Full materialization plans disagree")
    visual = verify_signed_report(args.visual_audit)
    mano = verify_signed_report(args.mano_audit)
    for report, label in ((visual, "visual"), (mano, "MANO")):
        if (
            report.get("plan_digest") != plan["plan_digest"]
            or report.get("source_unit_count") != len(plan["source_units"])
        ):
            raise ValueError(f"{label} audit does not exactly bind the Full plan")
    visual_by_unit = unique_by(visual["records"], "unit_id", label="visual audit")
    mano_by_unit = unique_by(mano["records"], "unit_id", label="MANO audit")
    bindings_by_unit = {}
    for binding in object_plan.get("bindings", []):
        bindings_by_unit.setdefault(binding.get("unit_id"), []).append(binding)
    expected_ids = [unit["unit_id"] for unit in plan["source_units"]]
    if (
        set(visual_by_unit) != set(expected_ids)
        or set(mano_by_unit) != set(expected_ids)
        or set(bindings_by_unit) != set(expected_ids)
    ):
        raise ValueError("plan/audit/object unit coverage differs")

    mesh_hashes = {}
    mesh_errors = {}
    pose_hashes = {}
    hand_identities = {}
    candidates = []
    excluded_units = []
    excluded_bindings = []
    eligible_units = set()
    for unit in plan["source_units"]:
        unit_id = unit["unit_id"]
        visual_record = visual_by_unit[unit_id]
        mano_record = mano_by_unit[unit_id]
        unit_reasons = []
        if not mano_record_passes(mano_record):
            unit_reasons.append("mano_bilateral_threshold_failed")
        if not visual_record_passes(visual_record):
            unit_reasons.append("independent_visual_positive_evidence_failed")
        if unit_reasons:
            excluded_units.append({"unit_id": unit_id, "reasons": unit_reasons})
            continue

        session = unit["session"]
        sequence = int(unit["sequence"])
        sequence_key = f"{sequence:03d}"
        keypoint_root = args.hand_root / session / "keypoints_3d" / sequence_key
        chosen = {}
        for side in ("left", "right"):
            raw = load_json(keypoint_root / f"chosen_frames_{side}.json")
            if not isinstance(raw, list):
                raise ValueError(f"chosen frames are not a list: {unit_id}/{side}")
            chosen[side] = raw
        frame_union = sorted(set(chosen["left"]) | set(chosen["right"]))
        if unit_id not in hand_identities:
            hand_identities[unit_id] = selected_hand_files(unit, args.hand_root)
        unit_has_candidate = False
        unit_has_rigid_binding = False
        for binding in sorted(
            bindings_by_unit[unit_id],
            key=lambda value: (
                value["object"],
                value["object_pose_archive_key"],
                value["object_pose_member"],
                value["mesh_archive_member"],
            ),
        ):
            if not rigid_object_identity_allowed(binding["object"]):
                excluded_bindings.append(
                    {
                        "unit_id": unit_id,
                        "object": binding["object"],
                        "object_pose_member": binding["object_pose_member"],
                        "reason": "object_outside_frozen_rigid_allowlist",
                    }
                )
                continue
            unit_has_rigid_binding = True
            pose_path = (
                args.object_root
                / binding["object_pose_archive_key"]
                / binding["object_pose_member"]
            )
            mesh_path = args.object_root / "mesh_archive" / binding["mesh_archive_member"]
            pose_key = f"{binding['object_pose_archive_key']}/{binding['object_pose_member']}"
            mesh_key = binding["mesh_archive_member"]
            if pose_key not in pose_hashes:
                pose_hashes[pose_key] = file_sha256(pose_path)
            if mesh_key not in mesh_hashes:
                mesh_hashes[mesh_key] = file_sha256(mesh_path)
                try:
                    validate_contact_mesh(mesh_path, mesh_hashes[mesh_key])
                except ValueError as exc:
                    mesh_errors[mesh_key] = str(exc)
            if mesh_key in mesh_errors:
                excluded_bindings.append(
                    {
                        "unit_id": unit_id,
                        "object": binding["object"],
                        "object_pose_member": binding["object_pose_member"],
                        "reason": "invalid_contact_mesh_geometry",
                    }
                )
                continue
            tracked_first, tracked_last = object_pose_bounds(pose_path)
            windows = contiguous_windows(
                frame_union,
                tracked_first=tracked_first,
                tracked_last=tracked_last,
                rgb_frame_count=int(visual_record["media"]["decoded_frame_count"]),
            )
            if not windows:
                excluded_bindings.append(
                    {
                        "unit_id": unit_id,
                        "object": binding["object"],
                        "object_pose_member": binding["object_pose_member"],
                        "reason": "no_frozen_contiguous_window",
                    }
                )
                continue
            unit_has_candidate = True
            selected = unit["selected_rgb"]
            visual_summary = {
                side: visual_record["visual_alignment"][side]
                for side in ("left", "right")
            }
            visual_pass_sides = [
                side
                for side in ("left", "right")
                if visual_side_passes(visual_summary[side])
            ]
            for frame_start, frame_stop in windows:
                frame_range = range(frame_start, frame_stop)
                candidates.append(
                    {
                        "source_id": (
                            f"{unit_id}/{binding['object']}/{selected['camera']}/"
                            f"{frame_start}:{frame_stop}"
                        ),
                        "participant": session.split("-", 1)[0],
                        "session": session,
                        "sequence": sequence,
                        "object": binding["object"],
                        "object_rigidity": {
                            "classification": "rigid",
                            "basis": "frozen-exact-official-identity-allowlist",
                        },
                        "camera": selected["camera"],
                        "frame_start": frame_start,
                        "frame_stop": frame_stop,
                        "frame_count": frame_stop - frame_start,
                        "hand_presence_frame_count": {
                            side: sum(frame in set(chosen[side]) for frame in frame_range)
                            for side in ("left", "right")
                        },
                        "rgb": {
                            "archive_index": int(selected["archive_index"]),
                            "member": selected["member"],
                            "sha256": visual_record["selected_rgb_sha256"],
                            "sidecar_archive_index": int(selected["sidecar_archive_index"]),
                            "sidecar_member": selected["sidecar_member"],
                            "sidecar_sha256": visual_record["selected_sidecar_sha256"],
                            "source_frame_count": int(
                                visual_record["media"]["decoded_frame_count"]
                            ),
                            "width": int(visual_record["media"]["width"]),
                            "height": int(visual_record["media"]["height"]),
                            "fps": float(visual_record["media"]["fps"]),
                        },
                        "hand": hand_identities[unit_id],
                        "object_pose": {
                            "archive_key": binding["object_pose_archive_key"],
                            "member": binding["object_pose_member"],
                            "sha256": pose_hashes[pose_key],
                            "tracked_first": tracked_first,
                            "tracked_last": tracked_last,
                        },
                        "object_mesh": {
                            "member": binding["mesh_archive_member"],
                            "sha256": mesh_hashes[mesh_key],
                        },
                        "quality": {
                            "visual_pass_sides": visual_pass_sides,
                            "visual": visual_summary,
                            "mano_mm": {
                                side: mano_record[side] for side in ("left", "right")
                            },
                        },
                    }
                )
        if unit_has_candidate:
            eligible_units.add(unit_id)
        else:
            excluded_units.append(
                {
                    "unit_id": unit_id,
                    "reasons": [
                        (
                            "no_frozen_contiguous_window"
                            if unit_has_rigid_binding
                            else "no_frozen_rigid_object_binding"
                        )
                    ],
                }
            )

    candidates.sort(
        key=lambda item: (
            item["participant"],
            item["session"],
            item["sequence"],
            item["object"],
            item["camera"],
            item["frame_start"],
            item["frame_stop"],
        )
    )
    for candidate_ordinal, candidate in enumerate(candidates):
        candidate["candidate_ordinal"] = candidate_ordinal
        candidate["sample_id"] = formal_sample_id(candidate_ordinal)
    validate_candidate_identity_order(candidates)
    report = {
        "schema": INVENTORY_SCHEMA,
        "inputs": {
            "full_plan_digest": plan["plan_digest"],
            "object_plan_digest": object_plan["plan_digest"],
            "visual_audit_report_digest": visual["report_digest"],
            "mano_audit_report_digest": mano["report_digest"],
        },
        "policy": {
            "window": {
                "length": WINDOW_POLICY.length,
                "stride": WINDOW_POLICY.stride,
                "minimum_tail": WINDOW_POLICY.minimum_tail,
            },
            "alignment": {
                "mano_median_error_max_mm": (
                    ALIGNMENT_POLICY.mano_median_error_max_mm
                ),
                "mano_p95_error_max_mm": ALIGNMENT_POLICY.mano_p95_error_max_mm,
                "visual_minimum_matched_frames": (
                    ALIGNMENT_POLICY.visual_minimum_matched_frames
                ),
                "visual_median_error_max_px": (
                    ALIGNMENT_POLICY.visual_median_error_max_px
                ),
                "visual_p95_error_max_px": ALIGNMENT_POLICY.visual_p95_error_max_px,
                "visual_required_sides": "at-least-one-positive-side",
            },
            "object_rigidity": {
                "mode": "exact-official-identity-allowlist",
                "allowlist": sorted(RIGID_OBJECT_ALLOWLIST),
                "allowlist_digest": canonical_digest(sorted(RIGID_OBJECT_ALLOWLIST)),
                "excluded_binding_reason": (
                    "object_outside_frozen_rigid_allowlist"
                ),
            },
        },
        "source_unit_count": len(plan["source_units"]),
        "eligible_source_unit_count": len(eligible_units),
        "eligible_object_identity_count": len(
            {candidate["object"] for candidate in candidates}
        ),
        "candidate_count": len(candidates),
        "excluded_source_unit_count": len(excluded_units),
        "excluded_binding_count": len(excluded_bindings),
        "excluded_source_units": excluded_units,
        "excluded_bindings": excluded_bindings,
        "candidates": candidates,
    }
    report["inventory_digest"] = canonical_digest(report)
    output = args.output.resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite formal inventory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(
        json.dumps(
            {
                "schema": report["schema"],
                "source_unit_count": report["source_unit_count"],
                "eligible_source_unit_count": report["eligible_source_unit_count"],
                "eligible_object_identity_count": report[
                    "eligible_object_identity_count"
                ],
                "candidate_count": report["candidate_count"],
                "excluded_source_unit_count": report["excluded_source_unit_count"],
                "excluded_binding_count": report["excluded_binding_count"],
                "inventory_digest": report["inventory_digest"],
                "output": str(output),
            }
        )
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-plan", type=Path, required=True)
    parser.add_argument("--object-materialization-plan", type=Path, required=True)
    parser.add_argument("--visual-audit", type=Path, required=True)
    parser.add_argument("--mano-audit", type=Path, required=True)
    parser.add_argument("--hand-root", type=Path, required=True)
    parser.add_argument("--object-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
