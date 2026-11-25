"""Read-only PandaHandover admission audit. Never deserialize pickle or extract paths.

Run against all four retained publisher ZIPs on approved compute. A successful
inventory does not establish media decode quality or authorize training/Full.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ARCHIVES = {
    "PandaHandover_Real_Train.zip": (2686043604, "357216b610b5220ecfac31112d5a4dfd", 5879),
    "PandaHandover_Real_Val.zip": (296205835, "c3af4d02e686084c28d6dd7bc12cb059", 654),
    "PandaHandover_Real_Test.zip": (305276662, "c388f42933948c56e4fae5b339865edd", 665),
    "PandaHandover_Sim.zip": (6330064563, "8784675e7879b7db9501faf83ef963ff", 31195),
}
ROLES = {"rgb", "depth", "giver_joint_trajectories", "giver_cartesian_trajectories",
         "receiver_joint_trajectories", "receiver_cartesian_trajectories"}
NAME = re.compile(r"panda_pyrep_(rgb|depth|giver_joint_trajectories|giver_cartesian_trajectories|receiver_joint_trajectories|receiver_cartesian_trajectories)_(\d+)\.(avi|pkl)$")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest_stream(stream, deadline):
    sha, md5, total = hashlib.sha256(), hashlib.md5(), 0
    while True:
        if time.time() >= deadline:
            raise TimeoutError("fixed admission deadline reached")
        block = stream.read(1024 * 1024)
        if not block:
            return sha.hexdigest(), md5.hexdigest(), total
        sha.update(block)
        md5.update(block)
        total += len(block)


def safe_member(info, root):
    path = PurePosixPath(info.filename)
    if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
        raise ValueError("unsafe ZIP path")
    if not path.parts or path.parts[0] != root:
        raise ValueError("unexpected archive root")
    if info.flag_bits & 1 or ((info.external_attr >> 16) & 0o170000) == 0o120000:
        raise ValueError("encrypted or symlink ZIP member")
    if info.file_size > 100_000_000 or info.compress_type not in (0, 8):
        raise ValueError("unsupported member size or compression")
    if info.is_dir():
        if len(path.parts) != 1:
            raise ValueError("unexpected nested ZIP directory")
        return None
    match = NAME.fullmatch(path.name)
    if len(path.parts) != 2 or not match:
        raise ValueError("unrecognized publisher member")
    role, motion_id, suffix = match.groups()
    if suffix != ("avi" if role in {"rgb", "depth"} else "pkl"):
        raise ValueError("member role/extension mismatch")
    return role, motion_id


def inspect_archive(path, deadline, *, verify_publisher=True):
    expected_bytes, expected_md5, expected_pairs = ARCHIVES[path.name]
    if verify_publisher and path.stat().st_size != expected_bytes:
        raise ValueError(f"publisher size mismatch: {path.name}")
    with path.open("rb") as stream:
        archive_sha, archive_md5, archive_bytes = digest_stream(stream, deadline)
    if verify_publisher and archive_md5 != expected_md5:
        raise ValueError(f"publisher MD5 mismatch: {path.name}")
    rows = defaultdict(dict)
    seen_names = set()
    expanded_bytes = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.filename in seen_names:
                raise ValueError("duplicate ZIP member name")
            seen_names.add(info.filename)
            identity = safe_member(info, path.stem)
            if identity is None:
                continue
            role, motion_id = identity
            if role in rows[motion_id]:
                raise ValueError("duplicate role for motion ID")
            expanded_bytes += info.file_size
            if expanded_bytes > 40_000_000_000:
                raise ValueError("archive expanded-byte cap exceeded")
            # ZipExtFile verifies CRC; pickle bytes are hashed, never imported.
            with archive.open(info, "r") as stream:
                sha, _, size = digest_stream(stream, deadline)
            if size != info.file_size:
                raise ValueError("ZIP member decoded size mismatch")
            rows[motion_id][role] = {"member": info.filename, "bytes": size,
                                     "sha256": sha, "crc32": f"{info.CRC:08x}"}
    if verify_publisher and len(rows) != expected_pairs:
        raise ValueError("publisher pair count mismatch")
    items = []
    for motion_id in sorted(rows, key=int):
        if set(rows[motion_id]) != ROLES:
            raise ValueError(f"incomplete six-file motion sample {path.name}:{motion_id}")
        split = "sim-unassigned" if path.stem.endswith("Sim") else path.stem.rsplit("_", 1)[-1].lower()
        items.append({"archive": path.name, "motion_id": motion_id, "original_split": split,
                      "domain": "sim" if split == "sim-unassigned" else "real",
                      "members": rows[motion_id]})
    return {"archive": path.name, "bytes": archive_bytes, "sha256": archive_sha,
            "publisher_md5": archive_md5, "expanded_bytes": expanded_bytes,
            "pairs": len(items)}, items


def group_splits(items):
    """Join numeric motion ID and exact giver trajectory payloads across domains.

    Official Real val/test dominate. Hash 5% of remaining Sim-only connected
    trajectory groups into holdout. Identical RGB/depth payload pairs also join
    groups. This intentionally does not claim unseen scene-template separation.
    """
    parent = list(range(len(items)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(items):
        m = row["members"]
        keys = [("motion_id", row["motion_id"]),
                ("giver_joint", m["giver_joint_trajectories"]["sha256"]),
                ("giver_cartesian", m["giver_cartesian_trajectories"]["sha256"]),
                ("media_pair", m["rgb"]["sha256"], m["depth"]["sha256"])]
        for key in keys:
            if key in seen:
                a, b = find(i), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)
    for indices in groups.values():
        group_ids = sorted({items[i]["motion_id"] for i in indices}, key=int)
        group_sha = hashlib.sha256(canonical(group_ids)).hexdigest()
        splits = {items[i]["original_split"] for i in indices}
        if "test" in splits:
            disposition = "held-out-real-test-family"
        elif "val" in splits:
            disposition = "held-out-real-val-family"
        elif "train" not in splits and int(group_sha[:16], 16) % 20 == 0:
            disposition = "held-out-sim-trajectory-family"
        else:
            disposition = "train-candidate"
        for i in indices:
            items[i]["trajectory_group_sha256"] = group_sha
            items[i]["disposition"] = disposition
    pair_seen = {}
    # Global fixed ordering picks one exact media pair; held-out status survives.
    for row in items:
        key = (row["members"]["rgb"]["sha256"], row["members"]["depth"]["sha256"])
        if key in pair_seen:
            row["duplicate_of"] = pair_seen[key]
            if row["disposition"] == "train-candidate":
                row["disposition"] = "excluded-exact-media-pair-duplicate"
        else:
            pair_seen[key] = f"{row['archive']}:{row['motion_id']}"
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("inventory output is create-only")
    archive_records, items = [], []
    for name in sorted(ARCHIVES):
        record, rows = inspect_archive(args.archive_dir / name, args.deadline_epoch)
        archive_records.append(record)
        items.extend(rows)
    group_splits(items)
    result = {"schema": "panda-source-admission-inventory/1", "record_id": "6337847",
              "archives": archive_records, "items": items,
              "counts": dict(Counter(f"{r['domain']}:{r['disposition']}" for r in items)),
              "media_decode_audit": "pending", "canonical_registry_fingerprint_audit": "pending",
              "scene_template_separation": "not claimed; trajectory-family grouping only"}
    result["inventory_sha256"] = hashlib.sha256(canonical(result)).hexdigest()
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"inventory_sha256": result["inventory_sha256"], "counts": result["counts"]}))


if __name__ == "__main__":
    main()
