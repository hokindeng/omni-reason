#!/usr/bin/env python3
"""Freeze the complete public DROID Raw success candidate inventory.

The inventory is deliberately built from object generations, not from a live
directory name alone.  A candidate is an episode root containing exactly one
metadata JSON and one ``trajectory.h5``.  The metadata-selected exterior-2 MP4
is resolved later, but every non-stereo MP4 identity under the root is frozen
here so that resolution cannot drift between preflight and generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


BUCKET = "gresearch"
RAW_PREFIX = "robotics/droid_raw/1.0.1"
LABS = (
    "AUTOLab", "CLVR", "GuptaLab", "ILIAD", "IPRL", "IRIS", "PennPAL",
    "RAD", "RAIL", "REAL", "RPL", "TRI", "WEIRD",
)
EXPECTED_PAIRED = 59_431
EXPECTED_SHA256 = "d6db6d09410b0c1f30b9e08dd1e27b446a7dad2126cabced783b143a4b265f0e"
SCHEMA = "rv2v-task341-droid-raw-success-candidates/1"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def object_identity(item: dict[str, Any]) -> dict[str, Any]:
    required = ("name", "generation", "size", "md5Hash", "crc32c")
    if any(not item.get(key) for key in required):
        raise ValueError(f"GCS object is missing immutable identity fields: {item.get('name')}")
    return {
        "name": item["name"],
        "generation": str(item["generation"]),
        "bytes": int(item["size"]),
        "md5_base64": item["md5Hash"],
        "crc32c_base64": item["crc32c"],
    }


def list_objects(prefix: str) -> Iterator[dict[str, Any]]:
    token: str | None = None
    while True:
        query = {
            "prefix": prefix,
            "maxResults": "1000",
            "fields": "items(name,generation,size,md5Hash,crc32c),nextPageToken",
        }
        if token:
            query["pageToken"] = token
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?"
            + urllib.parse.urlencode(query)
        )
        with urllib.request.urlopen(url, timeout=120) as response:
            page = json.load(response)
        yield from page.get("items", [])
        token = page.get("nextPageToken")
        if not token:
            return


def episode_root(name: str) -> str | None:
    markers = ("/metadata_", "/trajectory.h5", "/recordings/MP4/")
    for marker in markers:
        if marker in name:
            return name.split(marker, 1)[0]
    return None


def write_create_only(path: Path, lines: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    digest = hashlib.sha256()
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            encoded = (line + "\n").encode("utf-8")
            handle.write(line + "\n")
            digest.update(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    if path.exists():
        temporary.unlink()
        raise FileExistsError(path)
    os.rename(temporary, path)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-paired", type=int, default=EXPECTED_PAIRED)
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("candidate output and summary are create-only")
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"metadata": [], "trajectory_h5": [], "plain_mp4": []}
    )
    scanned = 0
    for lab in LABS:
        prefix = f"{RAW_PREFIX}/{lab}/success/"
        for item in list_objects(prefix):
            scanned += 1
            name = item["name"]
            root = episode_root(name)
            if root is None:
                continue
            identity = object_identity(item)
            leaf = name.rsplit("/", 1)[-1]
            if "/metadata_" in name and leaf.endswith(".json"):
                grouped[root]["metadata"].append(identity)
            elif leaf == "trajectory.h5":
                grouped[root]["trajectory_h5"].append(identity)
            elif "/recordings/MP4/" in name and leaf.endswith(".mp4") and not leaf.endswith("-stereo.mp4"):
                grouped[root]["plain_mp4"].append(identity)

    candidates = []
    excluded = Counter()
    per_lab = Counter()
    for root in sorted(grouped):
        roles = grouped[root]
        if not roles["metadata"]:
            excluded["metadata_missing"] += 1
            continue
        if not roles["trajectory_h5"]:
            excluded["trajectory_h5_missing"] += 1
            continue
        lab = root[len(RAW_PREFIX) + 1 :].split("/", 1)[0]
        per_lab[lab] += 1
        candidates.append({
            "candidate_index": len(candidates),
            "episode_root": root,
            "lab": lab,
            "metadata_candidates": sorted(roles["metadata"], key=lambda value: value["name"]),
            "trajectory_h5_candidates": sorted(
                roles["trajectory_h5"], key=lambda value: value["name"]
            ),
            "plain_mp4_candidates": sorted(roles["plain_mp4"], key=lambda value: value["name"]),
        })
    if len(candidates) != args.expected_paired:
        raise ValueError(
            f"paired candidate census drift: expected {args.expected_paired}, observed {len(candidates)}"
        )
    header = {
        "schema_version": SCHEMA,
        "bucket": BUCKET,
        "raw_prefix": RAW_PREFIX,
        "ordering": "episode_root_lexicographic",
        "candidate_count": len(candidates),
        "scanned_object_count": scanned,
    }
    lines = [canonical_json(header), *(canonical_json(value) for value in candidates)]
    inventory_sha256 = write_create_only(args.output, lines)
    if inventory_sha256 != args.expected_sha256:
        raise ValueError(
            f"candidate inventory identity drift: expected {args.expected_sha256}, "
            f"observed {inventory_sha256}"
        )
    summary = {
        **header,
        "inventory_file": args.output.name,
        "inventory_bytes": args.output.stat().st_size,
        "inventory_sha256": inventory_sha256,
        "per_lab": dict(sorted(per_lab.items())),
        "excluded_episode_roots": dict(sorted(excluded.items())),
        "status": "PASS",
    }
    write_create_only(args.summary, [json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)])
    print(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
