#!/usr/bin/env python3
"""Download a bounded manifest from two pinned anonymous Hugging Face revisions."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request

TASK_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(TASK_ROOT))
from src.config import (
    ASSET_REPOSITORY,
    ASSET_REVISION,
    RENDER_REPOSITORY,
    RENDER_REVISION,
    UNIML_REPOSITORY,
    UNIML_REVISION,
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    if path.exists() and path.stat().st_size:
        return {"url": url, "bytes": path.stat().st_size, "sha256": digest(path), "status": "verified-existing"}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "task497-gateb/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as target:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            target.write(block)
        target.flush()
        os.fsync(target.fileno())
        headers = dict(response.headers.items())
    if partial.stat().st_size == 0:
        raise ValueError(f"Empty download: {url}")
    os.replace(partial, path)
    return {"url": url, "bytes": path.stat().st_size, "sha256": digest(path), "status": "downloaded", "headers": headers}


def url(repo, revision, relative):
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(relative, safe='/')}"


def stage(record, root):
    destination = root / record["clip"]
    entries = [("skeleton.mp4", url(UNIML_REPOSITORY, UNIML_REVISION, record["uniml_video_path"]))]
    if record.get("requires_extended_material_render"):
        entries.append((
            "source.glb",
            url(ASSET_REPOSITORY, ASSET_REVISION, f"glb/{record['asset_id']}.glb"),
        ))
    for view in ("v000", "v001", "v002", "v003"):
        for suffix in ("mp4", "json"):
            relative = f"{record['render_prefix']}/{view}.{suffix}"
            entries.append((f"{view}.{suffix}", url(RENDER_REPOSITORY, RENDER_REVISION, relative)))
    result = {"clip": record["clip"], "files": {}}
    for name, remote in entries:
        result["files"][name] = download(remote, destination / name)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    unique_records = {}
    for item in records:
        prior = unique_records.setdefault(item["clip"], dict(item))
        if (
            prior["uniml_video_path"] != item["uniml_video_path"]
            or prior["render_prefix"] != item["render_prefix"]
        ):
            raise ValueError(f"Conflicting source identity for clip: {item['clip']}")
        prior["requires_extended_material_render"] = (
            prior.get("requires_extended_material_render", False)
            or item.get("requires_extended_material_render", False)
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(lambda item: stage(item, args.output), unique_records.values()))
    inventory = {
        "schema": "task497-local-source-inventory/1",
        "source_revisions": {
            "uniml3d": UNIML_REVISION,
            "publisher_renders": RENDER_REVISION,
            "objaverse_assets": ASSET_REVISION,
        },
        "clips": sorted(results, key=lambda item: item["clip"]),
    }
    args.inventory.parent.mkdir(parents=True, exist_ok=True)
    args.inventory.write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"clips": len(results), "objects": sum(len(item["files"]) for item in results), "inventory": str(args.inventory)}))


if __name__ == "__main__":
    main()
