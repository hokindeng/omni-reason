#!/usr/bin/env python3
"""Audit official ZIP indexes for every proposed Task_327 target frame."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.catalog import build_candidates, validate_official_catalog  # noqa: E402
from src.pipeline.config import OFFICIAL_SCENE_BASE_URL  # noqa: E402
from src.pipeline.sources import HTTPRangeReader, member_names  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.scene_limit is not None and args.scene_limit <= 0:
        parser.error("--scene-limit must be positive")

    candidates, catalog_stats = build_candidates(args.split_csv)
    validate_official_catalog(catalog_stats)
    required: dict[str, set[str]] = defaultdict(set)
    for candidate in candidates:
        for frame in candidate.frames:
            required[candidate.scene].add(
                member_names(candidate.scene, candidate.camera, frame)[
                    "diffuse_reflectance"
                ]
            )

    records: list[dict] = []
    archives: list[dict] = []
    completed: set[str] = set()
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("catalog_sha256") != _sha256(args.split_csv):
            raise ValueError("resume manifest uses a different catalog")
        records = previous.get("records", [])
        archives = previous.get("archives", [])
        completed = {item["scene"] for item in archives}

    scenes = [scene for scene in sorted(required) if scene not in completed]
    if args.scene_limit is not None:
        scenes = scenes[: args.scene_limit]
    session = requests.Session()
    session.headers["User-Agent"] = "tv2v-task327-source-audit/0.2.0"
    try:
        for scene in scenes:
            url = f"{OFFICIAL_SCENE_BASE_URL}/{scene}.zip"
            reader = HTTPRangeReader(session, url)
            try:
                with zipfile.ZipFile(reader) as archive:
                    infos = {item.filename: item for item in archive.infolist()}
                    missing = sorted(required[scene] - infos.keys())
                    if missing:
                        raise FileNotFoundError(
                            f"{scene}.zip misses {len(missing)} required target members; "
                            f"first={missing[0]}"
                        )
                    for member in sorted(required[scene]):
                        info = infos[member]
                        records.append(
                            {
                                "scene": scene,
                                "member": member,
                                "uncompressed_bytes": info.file_size,
                                "compressed_bytes": info.compress_size,
                                "crc32": f"{info.CRC:08x}",
                            }
                        )
                archives.append(
                    {
                        "scene": scene,
                        "url": url,
                        "content_length": reader.length,
                        "etag": reader.etag,
                        "last_modified": reader.last_modified,
                    }
                )
            finally:
                reader.close()
            payload = {
                "schema": "task327-source-index-audit/1.0",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "catalog_sha256": _sha256(args.split_csv),
                "catalog_stats": catalog_stats,
                "scope": "all frames retained by the frozen Task_327 window policy",
                "complete": len(archives) == len(required),
                "required_scenes": len(required),
                "audited_scenes": len(archives),
                "target_members": len(records),
                "target_uncompressed_bytes": sum(
                    item["uncompressed_bytes"] for item in records
                ),
                "target_compressed_bytes": sum(
                    item["compressed_bytes"] for item in records
                ),
                "archives": archives,
                "records": records,
            }
            _write_json(args.output, payload)
            print(
                f"audited {scene}: {len(archives)}/{len(required)} scenes, "
                f"{len(records)} target members",
                flush=True,
            )
    finally:
        session.close()


if __name__ == "__main__":
    main()
