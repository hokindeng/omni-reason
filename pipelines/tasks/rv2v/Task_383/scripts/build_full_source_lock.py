#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.full_design import FULL_SOURCE_LOCK_SCHEMA, canonical_json_sha256  # noqa: E402


GCS_API = "https://storage.googleapis.com/storage/v1/b/gresearch/o"
GCS_PREFIX = "robotics/droid/1.0.0/"
HF_COMMIT = "bcb840c3b496533e0adf548a54b51f2f00057837"
HF_FILES = {
    "droid_language_annotations.json": "7e99afa1b23f4773dea6a065e020cb02f2bdb60a2183c5cbead6071007a1c473",
    "episode_id_to_path.json": "0e88ee7da94a40602cde4aacf22f2b48068f4f582c8ab38cf1888e06162a8085",
}


def read_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def sha256_url(url: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(url, timeout=120) as response:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def gcs_objects() -> list[dict[str, Any]]:
    objects = []
    token = None
    while True:
        query = {
            "prefix": GCS_PREFIX,
            "maxResults": "1000",
            "fields": "items(name,size,generation,md5Hash,crc32c),nextPageToken",
        }
        if token:
            query["pageToken"] = token
        page = read_json(GCS_API + "?" + urllib.parse.urlencode(query))
        objects.extend(page.get("items", []))
        token = page.get("nextPageToken")
        if not token:
            break
    records = []
    for item in objects:
        relative = item["name"][len(GCS_PREFIX) :]
        records.append(
            {
                "path": relative,
                "bytes": int(item["size"]),
                "generation": item["generation"],
                "md5_hex": base64.b64decode(item["md5Hash"]).hex(),
                "crc32c_base64": item["crc32c"],
            }
        )
    records.sort(key=lambda item: item["path"])
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    objects = gcs_objects()
    shards = [item for item in objects if item["path"].startswith("r2d2_faceblur-train.tfrecord-")]
    support = [item for item in objects if item not in shards]
    if len(shards) != 2048 or {item["path"] for item in support} != {"CC-BY-4.0", "dataset_info.json", "features.json"}:
        raise ValueError("unexpected DROID 1.0.0 object inventory")
    external = []
    for name, expected in sorted(HF_FILES.items()):
        url = f"https://huggingface.co/KarlP/droid/resolve/{HF_COMMIT}/{name}"
        observed, size = sha256_url(url)
        if observed != expected:
            raise ValueError(f"official annotation digest drift: {name}")
        external.append({"path": name, "url": url, "bytes": size, "sha256": observed})
    value = {
        "schema_version": FULL_SOURCE_LOCK_SCHEMA,
        "dataset": "DROID r2d2_faceblur/1.0.0 Full RLDS",
        "gcs_root": "gs://gresearch/robotics/droid/1.0.0/",
        "gcs_api_root": "https://storage.googleapis.com/gresearch/robotics/droid/1.0.0/",
        "gcs_object_count": len(objects),
        "gcs_shard_count": len(shards),
        "gcs_total_bytes": sum(item["bytes"] for item in objects),
        "gcs_objects": objects,
        "official_annotation_repository": {
            "repository": "KarlP/droid",
            "commit": HF_COMMIT,
            "files": external,
        },
        "source_lock_digest": "",
    }
    unsigned = dict(value)
    unsigned.pop("source_lock_digest")
    value["source_lock_digest"] = canonical_json_sha256(unsigned)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value[key] for key in ("gcs_object_count", "gcs_shard_count", "gcs_total_bytes", "source_lock_digest")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
