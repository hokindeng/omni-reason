from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request

from .config import DATASET, REVISION

HASH = re.compile(r"^[0-9a-f]{64}$")


def canonical_url(scene: str, filename: str) -> str:
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{scene}/{filename}?download=true"


def load_manifest(path: Path, scope: str) -> dict:
    data = json.loads(path.read_text())
    if data.get("schema") != "task742-source-manifest/1" or data.get("dataset") != DATASET or data.get("revision") != REVISION:
        raise ValueError("source manifest identity mismatch")
    if data.get("scope") != scope:
        raise ValueError("manifest scope mismatch")
    rows = data.get("sources", [])
    if scope == "validation" and len(rows) != 8:
        raise ValueError("formal Gate B validation requires exactly eight sources")
    if scope == "full" and len(rows) < 1000:
        raise ValueError("full manifest is incomplete")
    if rows != sorted(rows, key=lambda row: row["ordinal"]):
        raise ValueError("source manifest is not in canonical ordinal order")
    if len({row["scene"] for row in rows}) != len(rows) or len({row["ordinal"] for row in rows}) != len(rows):
        raise ValueError("duplicate scene or ordinal")
    for row in rows:
        if not isinstance(row["ordinal"], int) or row["ordinal"] < 0 or not row["scene"].endswith("/" + row["scene_id"]):
            raise ValueError("invalid stable source identity")
        for role, filename in (("rgb", "cam_00_rgb.mp4"), ("depth", "cam_00_depth.mkv")):
            item = row[role]
            if item["url"] != canonical_url(row["scene"], filename) or not HASH.fullmatch(item["sha256"]):
                raise ValueError("source URL/hash is not revision-bound")
            if not isinstance(item["bytes"], int) or item["bytes"] <= 0:
                raise ValueError("invalid source size")
    return data


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(item: dict, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / item["sha256"]
    if destination.exists():
        if destination.stat().st_size != item["bytes"] or _digest(destination) != item["sha256"]:
            raise ValueError("retained cache differs from manifest")
        return destination
    with urllib.request.urlopen(item["url"], timeout=120) as response, tempfile.NamedTemporaryFile(dir=cache, prefix=".download-", delete=False) as tmp:
        temporary = Path(tmp.name)
        size, h = 0, hashlib.sha256()
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > item["bytes"]:
                raise ValueError("source exceeded manifest size")
            h.update(block)
            tmp.write(block)
        tmp.flush(); os.fsync(tmp.fileno())
    if size != item["bytes"] or h.hexdigest() != item["sha256"]:
        raise ValueError("downloaded source size/hash mismatch")
    try:
        os.link(temporary, destination)
    except FileExistsError:
        if destination.stat().st_size != item["bytes"] or _digest(destination) != item["sha256"]:
            raise ValueError("concurrent cache collision")
    temporary.unlink(missing_ok=True)
    return destination
