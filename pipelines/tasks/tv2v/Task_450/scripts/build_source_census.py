#!/usr/bin/env python3
"""Build the deterministic Objaverse 1.0 CC-BY census lock."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, OrderedDict
from pathlib import Path

REVISION = "21e4e142159e2153706c23a3a02e55cec5591cea"
EXPECTED_TOTAL = 798_759
EXPECTED_CC_BY = 704_846


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite census: {output}")
    object_paths_path = source_root / "object-paths.json.gz"
    metadata_root = source_root / "metadata"
    shard_paths = sorted(metadata_root.glob("*.json.gz"))
    if len(shard_paths) != 160:
        raise ValueError("expected exactly 160 metadata shards")

    with gzip.open(object_paths_path, "rt", encoding="utf-8") as handle:
        object_paths = json.load(handle)
    if len(object_paths) != EXPECTED_TOTAL:
        raise ValueError("object-path count differs from Objaverse 1.0 contract")

    license_counts: Counter[str] = Counter()
    cc_by_uids: list[str] = []
    metadata_records = []
    for path in shard_paths:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            annotations = json.load(handle)
        for key, annotation in annotations.items():
            uid = annotation.get("uid", key)
            if uid != key:
                raise ValueError(f"annotation UID/key mismatch in {path.name}")
            license_name = str(annotation.get("license"))
            license_counts[license_name] += 1
            if license_name == "by":
                if not annotation.get("isDownloadable"):
                    raise ValueError(f"CC-BY object is not downloadable: {uid}")
                if uid not in object_paths:
                    raise ValueError(f"CC-BY object has no object path: {uid}")
                cc_by_uids.append(uid)
        metadata_records.append(
            OrderedDict(
                [
                    ("path", f"metadata/{path.name}"),
                    ("bytes", path.stat().st_size),
                    ("sha256", sha256_file(path)),
                ]
            )
        )

    if sum(license_counts.values()) != EXPECTED_TOTAL:
        raise ValueError("annotation census differs from Objaverse 1.0 contract")
    if len(cc_by_uids) != EXPECTED_CC_BY or len(set(cc_by_uids)) != EXPECTED_CC_BY:
        raise ValueError("CC-BY census count or uniqueness differs from contract")
    cc_by_uids.sort()
    uid_digest = hashlib.sha256()
    uid_path_digest = hashlib.sha256()
    for uid in cc_by_uids:
        uid_digest.update(f"{uid}\n".encode())
        uid_path_digest.update(f"{uid}\t{object_paths[uid]}\n".encode())

    object_paths_record = OrderedDict(
        [
            ("path", "object-paths.json.gz"),
            ("bytes", object_paths_path.stat().st_size),
            ("sha256", sha256_file(object_paths_path)),
        ]
    )
    bundle_digest = hashlib.sha256()
    for record in metadata_records:
        bundle_digest.update(
            f"{record['path']}\t{record['bytes']}\t{record['sha256']}\n".encode()
        )
    bundle_digest.update(
        f"{object_paths_record['path']}\t{object_paths_record['bytes']}\t"
        f"{object_paths_record['sha256']}\n".encode()
    )

    report = OrderedDict(
        [
            ("schema", "task450-objaverse-cc-by-census/2"),
            ("repository", "allenai/objaverse"),
            ("dataset_revision", REVISION),
            ("license_field", "license"),
            ("license_value", "by"),
            ("ordering", "uid-utf8-lexicographic"),
            ("annotation_count", EXPECTED_TOTAL),
            ("record_count", EXPECTED_CC_BY),
            ("license_counts", OrderedDict(sorted(license_counts.items()))),
            ("uid_list_sha256_lf", uid_digest.hexdigest()),
            ("uid_path_inventory_sha256_tsv_lf", uid_path_digest.hexdigest()),
            ("first_uid", cc_by_uids[0]),
            ("last_uid", cc_by_uids[-1]),
            ("object_paths", object_paths_record),
            ("metadata_shards", metadata_records),
            ("index_bundle_sha256", bundle_digest.hexdigest()),
            (
                "raw_prefix",
                (
                    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                    "Task_450_objaverse_upper_hemisphere_to_full_sphere_orbit_"
                    "completion_data-generator/assets-v2/"
                ),
            ),
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
