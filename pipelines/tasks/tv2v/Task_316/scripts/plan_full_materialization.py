#!/usr/bin/env python3
"""Build a deterministic, fail-closed extraction plan from the full census."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


SCHEMA = "task316-gigahands-full-materialization-plan/2"
RGB_SCHEMA = "task316-gigahands-rgb-aggregate-census/1"
HAND_CENSUS_SCHEMA = "task316-gigahands-generic-archive-census/1"
ARCHIVE_COUNT = 10
RGB_AUGMENTED_FIELDS = {
    "mapped_rgb_member_without_sidecar_count",
    "mapped_rgb_members_without_sidecar",
    "rgb_member_count",
    "rgb_members",
    "rgb_structurally_intersecting",
}
STRUCTURAL_BASE_FIELDS = {
    "common_bimanual_frame_count",
    "common_first_frame",
    "common_hand_object_frame_count",
    "common_last_frame",
    "exclusion_reasons",
    "hand_left_frame_count",
    "hand_right_frame_count",
    "logical_rgb_mapping_only",
    "member",
    "mesh_path",
    "metadata_match_mode",
    "object",
    "pose_finite",
    "pose_first_frame",
    "pose_frame_count",
    "pose_gap_count",
    "pose_last_frame",
    "rgb_camera_count",
    "rgb_camera_names",
    "rotation_lengths",
    "scene",
    "sequence",
    "session",
    "structurally_intersecting",
}
STRUCTURAL_RESOLVED_MESH_FIELDS = {
    "declared_mesh_path",
    "mesh_resolution_mode",
    "metadata_csv",
    "metadata_object_dir",
}
STRUCTURAL_KEY_SETS = {
    frozenset(STRUCTURAL_BASE_FIELDS),
    frozenset(STRUCTURAL_BASE_FIELDS | STRUCTURAL_RESOLVED_MESH_FIELDS),
}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def safe_member(name):
    if not isinstance(name, str) or not name:
        raise ValueError("archive member must be a non-empty string")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError(f"unsafe or non-canonical archive member: {name!r}")
    return path


def validate_input_ledgers(rgb_records, rgb_summary, structural_records):
    if not isinstance(rgb_records, list) or not isinstance(structural_records, list):
        raise ValueError("record ledgers must be JSON arrays")
    if rgb_summary.get("schema") != RGB_SCHEMA:
        raise ValueError("RGB aggregate schema mismatch")
    if rgb_summary.get("archive_count") != ARCHIVE_COUNT:
        raise ValueError("RGB archive count mismatch")
    if rgb_summary.get("object_track_units_total") != len(rgb_records):
        raise ValueError("RGB record count does not match its summary")
    if rgb_summary.get("records_digest") != digest(rgb_records):
        raise ValueError("RGB record digest does not match its summary")
    if len(rgb_records) != len(structural_records):
        raise ValueError("RGB and structural ledger lengths differ")

    archives = rgb_summary.get("archives")
    if not isinstance(archives, list) or len(archives) != ARCHIVE_COUNT:
        raise ValueError("RGB archive identity list is incomplete")
    archive_indexes = [archive.get("archive_index") for archive in archives]
    if archive_indexes != list(range(ARCHIVE_COUNT)):
        raise ValueError("RGB archive identities are not in exact index order")

    structural_by_member = {}
    for record in structural_records:
        if not isinstance(record, dict):
            raise ValueError("structural records must be objects")
        member = record.get("member")
        safe_member(member)
        if member in structural_by_member:
            raise ValueError(f"duplicate structural member: {member}")
        keys = set(record)
        if frozenset(keys) not in STRUCTURAL_KEY_SETS:
            raise ValueError(f"structural record keys mismatch for {member}")
        structural_by_member[member] = record

    seen_rgb = set()
    for record in rgb_records:
        if not isinstance(record, dict):
            raise ValueError("RGB records must be objects")
        member = record.get("member")
        safe_member(member)
        if member in seen_rgb:
            raise ValueError(f"duplicate RGB member: {member}")
        seen_rgb.add(member)
        structural = structural_by_member.get(member)
        if structural is None:
            raise ValueError(f"RGB member missing from structural ledger: {member}")
        if set(record) != set(structural) | RGB_AUGMENTED_FIELDS:
            raise ValueError(f"RGB augmented keys mismatch for {member}")
        for key, value in structural.items():
            if key == "exclusion_reasons":
                if not set(value).issubset(record[key]):
                    raise ValueError(f"RGB exclusions dropped structural reasons for {member}")
            elif record[key] != value:
                raise ValueError(f"RGB record changed structural field {key!r} for {member}")

        rgb_members = record["rgb_members"]
        if not isinstance(rgb_members, list):
            raise ValueError(f"rgb_members is not an array for {member}")
        if record["rgb_member_count"] != len(rgb_members):
            raise ValueError(f"rgb_member_count mismatch for {member}")
        for candidate in rgb_members:
            validate_rgb_candidate(candidate, record["session"])

    if seen_rgb != set(structural_by_member):
        raise ValueError("structural ledger contains members absent from RGB ledger")


def validate_rgb_candidate(candidate, session):
    required = {
        "archive_index",
        "camera",
        "member",
        "mtime",
        "sidecar_archive_index",
        "sidecar_member",
        "sidecar_mtime",
        "sidecar_size",
        "size",
    }
    if not isinstance(candidate, dict) or set(candidate) != required:
        raise ValueError("RGB candidate fields mismatch")
    member = safe_member(candidate["member"])
    sidecar = safe_member(candidate["sidecar_member"])
    if member.suffix.lower() != ".mp4" or sidecar.suffix.lower() != ".txt":
        raise ValueError("RGB candidate must pair MP4 and TXT members")
    if member.with_suffix(".txt") != sidecar:
        raise ValueError("RGB video and sidecar stems differ")
    if not member.parts or member.parts[0] != session:
        raise ValueError("RGB candidate session path mismatch")
    if len(member.parts) < 3 or member.parts[1] != candidate["camera"]:
        raise ValueError("RGB candidate camera path mismatch")
    if not member.stem.startswith(candidate["camera"] + "_"):
        raise ValueError("RGB candidate filename/camera mismatch")
    archive_index = candidate["archive_index"]
    if archive_index not in range(ARCHIVE_COUNT):
        raise ValueError("RGB candidate archive index is invalid")
    if candidate["sidecar_archive_index"] != archive_index:
        raise ValueError("RGB video and sidecar are assigned to different archives")
    for key in ("size", "sidecar_size", "mtime", "sidecar_mtime"):
        if not isinstance(candidate[key], int) or candidate[key] < 0:
            raise ValueError(f"RGB candidate {key} is invalid")


def hand_members_for(session, sequence):
    sequence_key = f"{sequence:03d}"
    return [
        f"{session}/keypoints_3d/{sequence_key}/chosen_frames_left.json",
        f"{session}/keypoints_3d/{sequence_key}/chosen_frames_right.json",
        f"{session}/keypoints_3d/{sequence_key}/left.jsonl",
        f"{session}/keypoints_3d/{sequence_key}/right.jsonl",
        f"{session}/params/{sequence_key}.json",
        f"{session}/optim_params.txt",
    ]


def load_hand_census(members_path, summary_path):
    summary = load_json(summary_path)
    if summary.get("schema") != HAND_CENSUS_SCHEMA:
        raise ValueError("hand archive census schema mismatch")
    if summary.get("label") != "hand_poses":
        raise ValueError("hand archive census label mismatch")
    if summary.get("expected_bytes") != summary.get("observed_bytes"):
        raise ValueError("hand archive census byte identity mismatch")
    if summary.get("expected_sha256") != summary.get("observed_sha256"):
        raise ValueError("hand archive census SHA-256 identity mismatch")
    if summary.get("duplicate_file_count") != 0:
        raise ValueError("hand archive census contains duplicate file members")
    files = set()
    member_count = 0
    file_count = 0
    payload_bytes = 0
    type_counts = Counter()
    with members_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["name", "size", "type", "mtime"]:
            raise ValueError("hand archive census member columns mismatch")
        for row in reader:
            name = row["name"]
            safe_member(name)
            size = int(row["size"])
            int(row["mtime"])
            if size < 0 or row["type"] not in {"file", "dir", "other"}:
                raise ValueError("invalid hand archive census member row")
            member_count += 1
            payload_bytes += size
            type_counts[row["type"]] += 1
            if row["type"] == "file":
                if name in files:
                    raise ValueError(f"duplicate hand archive file member: {name}")
                files.add(name)
                file_count += 1
    if (
        member_count != summary.get("member_count")
        or file_count != summary.get("file_count")
        or payload_bytes != summary.get("member_payload_bytes")
        or dict(sorted(type_counts.items())) != summary.get("type_counts")
    ):
        raise ValueError("hand archive census totals mismatch")
    return files, {
        "hand_census_members": {
            "path": str(members_path),
            "sha256": file_sha256(members_path),
        },
        "hand_census_summary": {
            "path": str(summary_path),
            "sha256": file_sha256(summary_path),
            "archive_sha256": summary["observed_sha256"],
            "archive_bytes": summary["observed_bytes"],
        },
    }


def build_plan(
    rgb_records,
    rgb_summary,
    structural_records,
    hand_archive_files,
    input_receipts,
):
    validate_input_ledgers(rgb_records, rgb_summary, structural_records)
    grouped = defaultdict(list)
    for record in rgb_records:
        if record["rgb_structurally_intersecting"]:
            if record["exclusion_reasons"]:
                raise ValueError("eligible RGB record has exclusion reasons")
            if not record["structurally_intersecting"] or not record["rgb_members"]:
                raise ValueError("eligible RGB record lacks structural/RGB evidence")
            grouped[(record["session"], int(record["sequence"]))].append(record)

    archive_members = {index: set() for index in range(ARCHIVE_COUNT)}
    archive_payload_bytes = {index: 0 for index in range(ARCHIVE_COUNT)}
    hand_members = set()
    source_units = []
    excluded_source_units = []
    selected_rgb_owners = {}
    for session, sequence in sorted(grouped):
        records = sorted(grouped[(session, sequence)], key=lambda item: item["member"])
        candidates = records[0]["rgb_members"]
        if any(record["rgb_members"] != candidates for record in records[1:]):
            raise ValueError(f"RGB candidates differ inside source unit {session}/{sequence:03d}")
        unit_hand_members = hand_members_for(session, sequence)
        missing_hand_members = sorted(set(unit_hand_members) - set(hand_archive_files))
        if missing_hand_members:
            excluded_source_units.append(
                {
                    "unit_id": f"{session}/{sequence:03d}",
                    "session": session,
                    "sequence": sequence,
                    "reason": "missing-released-hand-archive-member",
                    "missing_members": missing_hand_members,
                    "object_track_members": [record["member"] for record in records],
                }
            )
            continue
        selected = dict(candidates[0])
        previous_owner = selected_rgb_owners.setdefault(
            selected["member"], (session, sequence)
        )
        if previous_owner != (session, sequence):
            raise ValueError("one selected RGB member maps to multiple source units")
        archive_index = selected["archive_index"]
        for name, size_key in (
            (selected["member"], "size"),
            (selected["sidecar_member"], "sidecar_size"),
        ):
            if name in archive_members[archive_index]:
                raise ValueError(f"duplicate planned RGB archive member: {name}")
            archive_members[archive_index].add(name)
            archive_payload_bytes[archive_index] += selected[size_key]
        for name in unit_hand_members:
            safe_member(name)
            hand_members.add(name)
        source_units.append(
            {
                "session": session,
                "sequence": sequence,
                "unit_id": f"{session}/{sequence:03d}",
                "selection_policy": (
                    "first-rgb-member-in-official-camera-column-order-with-sidecar"
                ),
                "reprojection_2d_evidence_status": (
                    "not-in-upstream-full-release-requires-independent-visual-gate"
                ),
                "candidate_camera_count": len(candidates),
                "selected_rgb": selected,
                "hand_members": unit_hand_members,
                "object_tracks": [
                    {
                        "member": record["member"],
                        "scene": record["scene"],
                        "object": record["object"],
                        "mesh_path": record["mesh_path"],
                    }
                    for record in records
                ],
            }
        )

    expected_units = rgb_summary.get(
        "unique_session_sequence_units_rgb_structurally_intersecting"
    )
    if expected_units != len(source_units) + len(excluded_source_units):
        raise ValueError("planned plus hand-excluded source units do not match RGB summary")

    member_lists = {
        f"rgb_archive_{index}.members.txt": sorted(archive_members[index])
        for index in range(ARCHIVE_COUNT)
    }
    member_lists["hand_poses.members.txt"] = sorted(hand_members)
    plan = {
        "schema": SCHEMA,
        "selection_policy": "first-rgb-member-in-official-camera-column-order-with-sidecar",
        "hand_release_policy": (
            "full-hand-release-has-no-keypoints-2d; independent-visual-gate-required"
        ),
        "input_receipts": input_receipts,
        "rgb_records_digest": rgb_summary["records_digest"],
        "rgb_archive_identity_digest": rgb_summary["archive_identity_digest"],
        "object_track_units_total": len(rgb_records),
        "rgb_structurally_eligible_object_track_units": sum(
            len(records) for records in grouped.values()
        ),
        "eligible_object_track_units": sum(
            len(unit["object_tracks"]) for unit in source_units
        ),
        "source_unit_count": len(source_units),
        "hand_archive_excluded_source_unit_count": len(excluded_source_units),
        "selected_rgb_video_count": len(source_units),
        "selected_rgb_sidecar_count": len(source_units),
        "selected_rgb_payload_bytes": sum(archive_payload_bytes.values()),
        "archive_payload_bytes": {
            str(index): archive_payload_bytes[index] for index in range(ARCHIVE_COUNT)
        },
        "member_list_receipts": {
            name: {"count": len(members), "digest": digest(members)}
            for name, members in sorted(member_lists.items())
        },
        "source_units": source_units,
        "excluded_source_units": excluded_source_units,
    }
    plan["plan_digest"] = digest(plan)
    return plan, member_lists


def write_plan(output_dir, plan, member_lists):
    output_dir = output_dir.resolve()
    staging = output_dir.with_name(f".{output_dir.name}.partial")
    if output_dir.exists() or staging.exists():
        raise FileExistsError(f"refusing to overwrite plan output: {output_dir}")
    staging.mkdir(parents=False)
    for name, members in member_lists.items():
        (staging / name).write_text("".join(f"{member}\n" for member in members))
    (staging / "materialization_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(staging, output_dir)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-records", type=Path, required=True)
    parser.add_argument("--rgb-summary", type=Path, required=True)
    parser.add_argument("--structural-records", type=Path, required=True)
    parser.add_argument("--hand-census-members", type=Path, required=True)
    parser.add_argument("--hand-census-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    inputs = {
        "rgb_records": {
            "path": str(args.rgb_records),
            "sha256": file_sha256(args.rgb_records),
        },
        "rgb_summary": {
            "path": str(args.rgb_summary),
            "sha256": file_sha256(args.rgb_summary),
        },
        "structural_records": {
            "path": str(args.structural_records),
            "sha256": file_sha256(args.structural_records),
        },
    }
    hand_archive_files, hand_receipts = load_hand_census(
        args.hand_census_members, args.hand_census_summary
    )
    inputs.update(hand_receipts)
    plan, member_lists = build_plan(
        load_json(args.rgb_records),
        load_json(args.rgb_summary),
        load_json(args.structural_records),
        hand_archive_files,
        inputs,
    )
    write_plan(args.output_dir, plan, member_lists)
    print(json.dumps({key: value for key, value in plan.items() if key != "source_units"}))


if __name__ == "__main__":
    main()
