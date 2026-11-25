#!/usr/bin/env python3
"""Reconcile the ten streamed RGB tar censuses with the official mapping and structural ledger."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


ARCHIVE_COUNT = 10
ARCHIVE_SCHEMA = "task316-gigahands-rgb-archive-census/1"
AGGREGATE_SCHEMA = "task316-gigahands-rgb-aggregate-census/1"
OFFICIAL_CAMERA_COUNT = 51


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-dir", type=Path, required=True)
    parser.add_argument("--mapping-csv", type=Path, required=True)
    parser.add_argument("--structural-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_members(census_dir):
    members = {}
    summaries = []
    duplicate_members = []
    for index in range(ARCHIVE_COUNT):
        summary_path = census_dir / f"multiview_rgb_vids{index}.summary.json"
        members_path = census_dir / f"multiview_rgb_vids{index}.members.tsv"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("schema") != ARCHIVE_SCHEMA:
            raise ValueError(f"archive schema mismatch in {summary_path}")
        if summary["archive_index"] != index:
            raise ValueError(f"archive index mismatch in {summary_path}")
        if summary["expected_bytes"] != summary["observed_bytes"]:
            raise ValueError(f"archive byte-count mismatch in {summary_path}")
        summaries.append(summary)
        row_count = 0
        payload_bytes = 0
        type_counts = Counter()
        with members_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required_fields = {"archive_index", "name", "size", "type", "mtime"}
            if set(reader.fieldnames or ()) != required_fields:
                raise ValueError(f"member columns mismatch in {members_path}")
            for row in reader:
                if int(row["archive_index"]) != index:
                    raise ValueError(f"member archive index mismatch in {members_path}")
                size = int(row["size"])
                int(row["mtime"])
                if size < 0:
                    raise ValueError(f"negative member size in {members_path}")
                member_type = row["type"]
                if member_type not in {"file", "dir", "other"}:
                    raise ValueError(f"invalid member type in {members_path}")
                row_count += 1
                payload_bytes += size
                type_counts[member_type] += 1
                if member_type != "file":
                    continue
                name = row["name"]
                if not name:
                    raise ValueError(f"empty file member name in {members_path}")
                identity = {
                    "archive_index": index,
                    "size": size,
                    "mtime": int(row["mtime"]),
                }
                if name in members:
                    duplicate_members.append(
                        {"name": name, "first": members[name], "second": identity}
                    )
                else:
                    members[name] = identity
        if row_count != summary["member_count"]:
            raise ValueError(f"member-count mismatch in {members_path}")
        if payload_bytes != summary["member_payload_bytes"]:
            raise ValueError(f"member-payload byte mismatch in {members_path}")
        if dict(sorted(type_counts.items())) != summary["type_counts"]:
            raise ValueError(f"member-type count mismatch in {members_path}")
    return members, summaries, duplicate_members


def load_mapping(path):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or reader.fieldnames[:2] != ["scene", "sequence"]:
            raise ValueError("mapping must begin with scene,sequence")
        camera_order = reader.fieldnames[2:]
        if (
            len(camera_order) != OFFICIAL_CAMERA_COUNT
            or len(set(camera_order)) != len(camera_order)
        ):
            raise ValueError(f"mapping must contain {OFFICIAL_CAMERA_COUNT} unique camera columns")
        for row in reader:
            key = (row["scene"].strip(), int(row["sequence"]))
            if key in rows:
                raise ValueError(f"duplicate mapping key {key}")
            cameras = {
                camera: row[camera].strip()
                for camera in camera_order
                if row[camera].strip()
            }
            if any(not relative.lower().endswith(".mp4") for relative in cameras.values()):
                raise ValueError(f"non-MP4 mapping value for {key}")
            rows[key] = cameras
    return camera_order, rows


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    members, summaries, duplicate_members = load_members(args.census_dir)
    camera_order, mapping_rows = load_mapping(args.mapping_csv)
    actual_mp4 = {name for name in members if name.lower().endswith(".mp4")}
    actual_txt = {name for name in members if name.lower().endswith(".txt")}
    expected_references = [
        f"{scene}/{relative}"
        for (scene, _), cameras in mapping_rows.items()
        for relative in cameras.values()
    ]
    expected_mp4 = set(expected_references)
    expected_reference_counts = Counter(expected_references)
    duplicate_mapping_references = sorted(
        name for name, count in expected_reference_counts.items() if count > 1
    )
    missing_expected_mp4 = sorted(expected_mp4 - actual_mp4)
    unexpected_mp4 = sorted(actual_mp4 - expected_mp4)
    expected_sidecars = {name[:-4] + ".txt" for name in expected_mp4}
    missing_sidecars = sorted(
        name for name in actual_mp4 if name.removesuffix(".mp4") + ".txt" not in actual_txt
    )
    missing_expected_sidecars = sorted(expected_sidecars - actual_txt)
    missing_unexpected_sidecars = sorted(
        name for name in unexpected_mp4 if name[:-4] + ".txt" not in actual_txt
    )

    structural_records = json.loads(args.structural_records.read_text(encoding="utf-8"))
    augmented_records = []
    reason_counts = Counter()
    for original in structural_records:
        record = dict(original)
        reasons = set(record["exclusion_reasons"])
        key = (record["session"], int(record["sequence"]))
        cameras = mapping_rows.get(key)
        available = []
        mapped_without_sidecar = []
        if cameras is None:
            reasons.add("missing_rgb_mapping_row")
        else:
            for camera in camera_order:
                relative = cameras.get(camera)
                if not relative:
                    continue
                member_name = f"{record['session']}/{relative}"
                identity = members.get(member_name)
                if identity is not None:
                    sidecar_name = member_name[:-4] + ".txt"
                    sidecar_identity = members.get(sidecar_name)
                    if sidecar_identity is None:
                        mapped_without_sidecar.append(
                            {"camera": camera, "member": member_name, **identity}
                        )
                    else:
                        available.append(
                            {
                                "camera": camera,
                                "member": member_name,
                                **identity,
                                "sidecar_member": sidecar_name,
                                "sidecar_archive_index": sidecar_identity["archive_index"],
                                "sidecar_size": sidecar_identity["size"],
                                "sidecar_mtime": sidecar_identity["mtime"],
                            }
                        )
            if not available:
                reasons.add("no_mapped_rgb_member_with_sidecar_in_release")
        record["rgb_members"] = available
        record["rgb_member_count"] = len(available)
        record["mapped_rgb_members_without_sidecar"] = mapped_without_sidecar
        record["mapped_rgb_member_without_sidecar_count"] = len(mapped_without_sidecar)
        record["exclusion_reasons"] = sorted(reasons)
        record["rgb_structurally_intersecting"] = not reasons
        reason_counts.update(reasons)
        augmented_records.append(record)

    eligible = [r for r in augmented_records if r["rgb_structurally_intersecting"]]
    summary = {
        "schema": AGGREGATE_SCHEMA,
        "archives": summaries,
        "archive_count": len(summaries),
        "archive_total_bytes": sum(item["observed_bytes"] for item in summaries),
        "archive_identity_digest": digest(
            [
                {
                    "archive_index": item["archive_index"],
                    "url": item["url"],
                    "observed_bytes": item["observed_bytes"],
                    "sha256": item["sha256"],
                }
                for item in summaries
            ]
        ),
        "file_member_count": len(members),
        "duplicate_file_member_count": len(duplicate_members),
        "duplicate_file_members": duplicate_members[:100],
        "actual_mp4_count": len(actual_mp4),
        "actual_txt_count": len(actual_txt),
        "official_mapping_row_count": len(mapping_rows),
        "official_mapping_camera_count": len(camera_order),
        "official_mapping_mp4_count": len(expected_mp4),
        "duplicate_mapping_reference_count": len(duplicate_mapping_references),
        "duplicate_mapping_reference_excess_count": sum(
            count - 1 for count in expected_reference_counts.values() if count > 1
        ),
        "duplicate_mapping_references": duplicate_mapping_references[:1000],
        "missing_expected_mp4_count": len(missing_expected_mp4),
        "missing_expected_mp4": missing_expected_mp4[:1000],
        "unexpected_mp4_count": len(unexpected_mp4),
        "unexpected_mp4": unexpected_mp4[:1000],
        "missing_sidecar_count": len(missing_sidecars),
        "missing_sidecars": missing_sidecars[:1000],
        "missing_expected_sidecar_count": len(missing_expected_sidecars),
        "missing_expected_sidecars": missing_expected_sidecars[:1000],
        "missing_unexpected_sidecar_count": len(missing_unexpected_sidecars),
        "missing_unexpected_sidecars": missing_unexpected_sidecars[:1000],
        "object_track_units_total": len(augmented_records),
        "object_track_units_rgb_structurally_intersecting": len(eligible),
        "unique_session_sequence_units_rgb_structurally_intersecting": len(
            {(r["session"], r["sequence"]) for r in eligible}
        ),
        "exclusion_reason_counts_multi_label": dict(sorted(reason_counts.items())),
        "rgb_member_count_distribution": dict(
            sorted(Counter(str(r["rgb_member_count"]) for r in eligible).items())
        ),
        "mapped_rgb_member_without_sidecar_count": sum(
            r["mapped_rgb_member_without_sidecar_count"] for r in augmented_records
        ),
        "records_digest": digest(augmented_records),
    }
    summary_path = args.output_dir / "rgb_census_summary.json"
    records_path = args.output_dir / "rgb_census_records.json"
    partial_summary = args.output_dir / ".rgb_census_summary.json.partial"
    partial_records = args.output_dir / ".rgb_census_records.json.partial"
    for path in (summary_path, records_path, partial_summary, partial_records):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite aggregate census output: {path}")
    partial_summary.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    partial_records.write_text(
        json.dumps(augmented_records, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(partial_records, records_path)
    os.replace(partial_summary, summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
