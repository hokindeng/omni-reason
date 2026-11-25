#!/usr/bin/env python3
"""Bind every planned Task 316 object pose and mesh to an exact official ZIP member."""

import argparse
import hashlib
import json
import os
import stat
import sys
import zipfile
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.stream_extract_selected import digest, safe_member, validate_plan  # noqa: E402


SCHEMA = "task316-gigahands-object-materialization-plan/1"
ARCHIVE_SPECS = (
    {
        "key": "pose_archive_0",
        "filename": "pose_jsons_round1_001.zip",
        "url": "https://g-dc7fc0.56197.5898.data.globus.org/pose_jsons_round1_001.zip",
        "bytes": 12_721_508,
        "sha256": "4f58e8004415497313e97bdd22f827a46d276d94e87e917de38ffdb3b3b9c3d6",
    },
    {
        "key": "pose_archive_1",
        "filename": "pose_jsons_round1_002.zip",
        "url": "https://g-dc7fc0.56197.5898.data.globus.org/pose_jsons_round1_002.zip",
        "bytes": 8_218_649,
        "sha256": "9b70e1e2fe4248e0c8587ced11fdd1590c5838ab6a2a434b87fb95397f0b5034",
    },
    {
        "key": "pose_archive_2",
        "filename": "pose_jsons_round1_003.zip",
        "url": "https://g-dc7fc0.56197.5898.data.globus.org/pose_jsons_round1_003.zip",
        "bytes": 7_813_882,
        "sha256": "dd2a4bd16ecedc35800c7d82867af35bbfbdf46bfccb6aef495932b591741260",
    },
    {
        "key": "pose_archive_3",
        "filename": "pose_jsons_round1_004.zip",
        "url": "https://g-dc7fc0.56197.5898.data.globus.org/pose_jsons_round1_004.zip",
        "bytes": 1_742_810,
        "sha256": "981f702743a88f039e2daad98ef02fe721fdd0b248af89efb38a2e202809b424",
    },
    {
        "key": "mesh_archive",
        "filename": "scans_publish.zip",
        "url": "https://g-ad09a0.56197.5898.data.globus.org/scans_publish.zip",
        "bytes": 1_733_935_023,
        "sha256": "abfc10fcc6688291c75c3f3f6b2ee6e9d8809ed1665b33c9d806e351ab0db4e3",
    },
)


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def zip_file_records(path, spec):
    path = Path(path).resolve()
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValueError(f"cannot stat object archive: {path}") from exc
    if size != spec["bytes"] or file_sha256(path) != spec["sha256"]:
        raise ValueError(f"object archive identity mismatch: {spec['key']}")
    records = {}
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                name = info.filename
                safe_member(name.rstrip("/"))
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(f"object archive contains symlink: {name}")
                if info.is_dir():
                    continue
                if name in records:
                    raise ValueError(f"duplicate object archive member: {name}")
                records[name] = {
                    "name": name,
                    "size": info.file_size,
                    "compressed_size": info.compress_size,
                    "crc32": f"{info.CRC:08x}",
                }
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"cannot read object archive: {path}") from exc
    return path, records


def build_plan(full_plan, archive_inputs, specs=ARCHIVE_SPECS):
    validate_plan(full_plan)
    expected_keys = {spec["key"] for spec in specs}
    if set(archive_inputs) != expected_keys:
        raise ValueError("object archive input keys mismatch")
    scanned = {}
    for spec in specs:
        path, records = zip_file_records(archive_inputs[spec["key"]], spec)
        scanned[spec["key"]] = {"spec": spec, "path": path, "records": records}

    pose_owner = {}
    for key in sorted(item for item in expected_keys if item.startswith("pose_archive_")):
        for name in scanned[key]["records"]:
            if name.endswith("/pose/optimized_pose.json"):
                if name in pose_owner:
                    raise ValueError(f"object pose member occurs in multiple archives: {name}")
                pose_owner[name] = key

    bindings = []
    selected = {key: set() for key in expected_keys}
    for unit in full_plan["source_units"]:
        for track in unit["object_tracks"]:
            pose_member = track["member"]
            safe_member(pose_member)
            pose_key = pose_owner.get(pose_member)
            if pose_key is None:
                raise ValueError(f"planned object pose is absent from official archives: {pose_member}")
            mesh_path = track["mesh_path"]
            safe_member(mesh_path)
            mesh_member = f"publish/{mesh_path}"
            if mesh_member not in scanned["mesh_archive"]["records"]:
                raise ValueError(f"planned object mesh is absent from official archive: {mesh_path}")
            selected[pose_key].add(pose_member)
            selected["mesh_archive"].add(mesh_member)
            bindings.append(
                {
                    "unit_id": unit["unit_id"],
                    "object": track["object"],
                    "object_pose_member": pose_member,
                    "object_pose_archive_key": pose_key,
                    "mesh_path": mesh_path,
                    "mesh_archive_member": mesh_member,
                }
            )

    archives = []
    member_lists = {}
    for spec in specs:
        key = spec["key"]
        names = sorted(selected[key])
        records = [scanned[key]["records"][name] for name in names]
        list_name = f"{key}.members.txt"
        member_lists[list_name] = names
        archives.append(
            {
                **spec,
                "path": str(scanned[key]["path"]),
                "zip_file_count": len(scanned[key]["records"]),
                "selected_member_count": len(names),
                "selected_payload_bytes": sum(record["size"] for record in records),
                "selected_member_records_digest": digest(records),
                "member_list": list_name,
                "member_list_digest": digest(names),
            }
        )
    plan = {
        "schema": SCHEMA,
        "full_materialization_plan_digest": full_plan["plan_digest"],
        "source_unit_count": len(full_plan["source_units"]),
        "object_track_binding_count": len(bindings),
        "unique_object_pose_member_count": len(
            {binding["object_pose_member"] for binding in bindings}
        ),
        "unique_mesh_member_count": len(
            {binding["mesh_archive_member"] for binding in bindings}
        ),
        "archives": archives,
        "bindings_digest": digest(bindings),
        "bindings": bindings,
    }
    plan["plan_digest"] = digest(plan)
    return plan, member_lists


def run(args):
    full_plan = json.loads(args.full_materialization_plan.read_text(encoding="utf-8"))
    archive_inputs = {
        f"pose_archive_{index}": path for index, path in enumerate(args.pose_archives)
    }
    archive_inputs["mesh_archive"] = args.mesh_archive
    plan, member_lists = build_plan(full_plan, archive_inputs)
    output = args.output.resolve()
    if output.exists() or output.with_name(f".{output.name}.partial").exists():
        raise FileExistsError(f"refusing to overwrite object materialization plan: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    for name, members in member_lists.items():
        path = output.parent / name
        if path.exists():
            raise FileExistsError(f"refusing to overwrite object member list: {path}")
        path.write_text("".join(f"{member}\n" for member in members), encoding="utf-8")
    partial = output.with_name(f".{output.name}.partial")
    partial.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, output)
    print(json.dumps({key: value for key, value in plan.items() if key != "bindings"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-materialization-plan", type=Path, required=True)
    parser.add_argument("--pose-archives", type=Path, nargs=4, required=True)
    parser.add_argument("--mesh-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
