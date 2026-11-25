#!/usr/bin/env python3
"""Import a same-source ReCo family index after exhaustive identity checks."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

import boto3
from botocore.config import Config


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET,
    EXPECTED_RAW_BYTES,
    EXPECTED_RAW_OBJECTS,
    FAMILY_BY_NAME,
    RAW_PREFIX,
    REGION,
    SOURCE_REVISION,
)
from src.pipeline.inventory import canonical_digest  # noqa: E402
from src.pipeline.pair_policy import valid_pair  # noqa: E402
from src.pipeline.prompt_policy import normalize_prompt  # noqa: E402


CLIENT_CONFIG = Config(
    connect_timeout=30,
    read_timeout=120,
    max_pool_connections=128,
    retries={"max_attempts": 10, "mode": "standard"},
)


def _input_bytes(value: str) -> bytes:
    return sys.stdin.buffer.read() if value == "-" else Path(value).read_bytes()


def _digest_indices(indices: list[int]) -> str:
    return hashlib.sha256(
        ",".join(str(index) for index in indices).encode("ascii")
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=tuple(FAMILY_BY_NAME))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not 1 <= args.workers <= 128:
        parser.error("--workers must be between 1 and 128")
    family = FAMILY_BY_NAME[args.family]
    expected_schema = f"task{151 + tuple(FAMILY_BY_NAME).index(args.family)}-reco-source-inventory/1"

    source = json.loads(gzip.decompress(_input_bytes(args.input)))
    unsigned = dict(source)
    observed_digest = unsigned.pop("inventory_digest", None)
    if observed_digest != canonical_digest(unsigned):
        raise ValueError("import inventory digest differs")
    if (
        source.get("schema_version") != expected_schema
        or source.get("dataset") != "HiDream-ai/ReCo-Data"
        or source.get("source_revision") != SOURCE_REVISION
        or source.get("bucket") != BUCKET
        or source.get("raw_prefix") != RAW_PREFIX
    ):
        raise ValueError("import inventory source identity differs")

    session = boto3.Session(profile_name=args.profile, region_name=REGION)
    client = session.client("s3", config=CLIENT_CONFIG)
    raw_objects = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=RAW_PREFIX):
        raw_objects.extend(page.get("Contents", []))
    if (
        len(raw_objects) != EXPECTED_RAW_OBJECTS
        or sum(int(item["Size"]) for item in raw_objects) != EXPECTED_RAW_BYTES
    ):
        raise ValueError("complete ReCo Raw identity differs")

    archives = source.get("archives")
    if not isinstance(archives, list) or len(archives) != (
        family.source_archives + family.target_archives
    ):
        raise ValueError("import archive count differs")
    expected_keys: set[str] = set()
    for item in archives:
        if not isinstance(item, list) or len(item) != 4:
            raise ValueError("invalid import archive row")
        key, version_id, etag, size = item
        if (
            not isinstance(key, str)
            or not isinstance(version_id, str)
            or not isinstance(etag, str)
            or not isinstance(size, int)
            or size <= 0
            or (
                not key.startswith(family.source_archive_prefix)
                and not key.startswith(family.target_archive_prefix)
            )
            or not key.endswith(".tar")
            or key in expected_keys
        ):
            raise ValueError(f"invalid import archive identity: {item!r}")
        expected_keys.add(key)

    def verify_head(item: list[object]) -> None:
        key, version_id, etag, size = item
        head = client.head_object(Bucket=BUCKET, Key=key, VersionId=version_id)
        if (
            head.get("VersionId") != version_id
            or str(head.get("ETag", "")).strip('"') != etag
            or int(head["ContentLength"]) != size
        ):
            raise ValueError(f"current S3 archive identity differs: {key}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(verify_head, archives))

    by_role: dict[str, dict[str, list[list[object]]]] = {
        "source": defaultdict(list),
        "target": defaultdict(list),
    }
    for role, rows in (
        ("source", source.get("source_members")),
        ("target", source.get("target_members")),
    ):
        if not isinstance(rows, list):
            raise ValueError(f"import {role} member rows are absent")
        prefix = (
            family.source_archive_prefix
            if role == "source"
            else family.target_archive_prefix
        )
        for row in rows:
            if not isinstance(row, list) or len(row) != 5:
                raise ValueError(f"invalid import {role} member row")
            name, archive_index, offset_data, size, duplicate_sha256 = row
            if not isinstance(archive_index, int) or not 0 <= archive_index < len(archives):
                raise ValueError("invalid import archive index")
            archive = archives[archive_index]
            if (
                not isinstance(name, str)
                or PurePosixPath(name).name != name
                or not name.lower().endswith(".mp4")
                or not str(archive[0]).startswith(prefix)
                or not isinstance(offset_data, int)
                or offset_data < 512
                or not isinstance(size, int)
                or size <= 0
                or offset_data + size > int(archive[3])
                or (
                    duplicate_sha256 is not None
                    and (
                        not isinstance(duplicate_sha256, str)
                        or len(duplicate_sha256) != 64
                    )
                )
            ):
                raise ValueError(f"invalid import {role} member identity")
            by_role[role][name].append(row)

    config = source.get("config")
    if not isinstance(config, dict) or config.get("key") != family.config_key:
        raise ValueError("import config identity differs")
    response = client.get_object(
        Bucket=BUCKET, Key=family.config_key, VersionId=config.get("version_id")
    )
    body = response["Body"]
    try:
        config_bytes = body.read()
    finally:
        body.close()
    rows = json.loads(config_bytes)
    if (
        len(rows) != family.config_rows
        or len(config_bytes) != config.get("size")
        or hashlib.sha256(config_bytes).hexdigest() != config.get("sha256")
    ):
        raise ValueError("import config payload identity differs")

    eligible = 0
    pairs: set[bytes] = set()
    source_groups: set[bytes] = set()
    exclusions: list[int] = []
    for index, row in enumerate(rows):
        source_path = row["src_video"]
        target_path = row["tar_video"]
        if not valid_pair(family.name, source_path, target_path):
            raise ValueError(f"invalid pair mapping at config row {index}")
        if normalize_prompt(row["instruction_final_refine"]) is None:
            exclusions.append(index)
            continue
        if PurePosixPath(source_path).name not in by_role["source"]:
            raise ValueError(f"missing source at config row {index}")
        if PurePosixPath(target_path).name not in by_role["target"]:
            raise ValueError(f"missing target at config row {index}")
        eligible += 1
        pairs.add(hashlib.sha256(f"{source_path}\0{target_path}".encode()).digest())
        source_groups.add(
            hashlib.sha256(PurePosixPath(source_path).stem.encode()).digest()
        )
    if (
        eligible != family.eligible_samples
        or len(pairs) != family.eligible_unique_pairs
        or len(source_groups) != family.eligible_source_groups
        or len(exclusions) != family.excluded_rows
        or _digest_indices(exclusions) != family.excluded_indices_sha256
    ):
        raise ValueError("import frozen family census differs")

    payload = {
        "schema_version": "task349-reco-family-inventory/1",
        "dataset": "HiDream-ai/ReCo-Data",
        "source_revision": SOURCE_REVISION,
        "bucket": BUCKET,
        "raw_prefix": RAW_PREFIX,
        "family": family.name,
        "config": config,
        "archives": archives,
        "source_members": source["source_members"],
        "target_members": source["target_members"],
        "summary": {
            "raw_object_count": EXPECTED_RAW_OBJECTS,
            "raw_bytes": EXPECTED_RAW_BYTES,
            "source_archive_count": family.source_archives,
            "target_archive_count": family.target_archives,
            "source_member_locations": len(source["source_members"]),
            "target_member_locations": len(source["target_members"]),
            "unique_source_members": len(by_role["source"]),
            "unique_target_members": len(by_role["target"]),
            "eligible_samples": eligible,
            "eligible_unique_pairs": len(pairs),
            "eligible_source_groups": len(source_groups),
            "excluded_rows": len(exclusions),
            "excluded_indices_sha256": _digest_indices(exclusions),
        },
    }
    payload["inventory_digest"] = canonical_digest(payload)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    compressed = gzip.compress(encoded, compresslevel=9, mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(compressed)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "compressed_bytes": len(compressed),
                "inventory_digest": payload["inventory_digest"],
                **payload["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
