#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.config import UPSTREAM_REPOSITORY, UPSTREAM_REVISION


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finish_cached(row: dict, cached: Path, destination: Path) -> str:
    if cached.stat().st_size != row["size"] or sha256_file(cached) != row["sha256"]:
        raise ValueError(f"cached object failed size/SHA verification: {row['filename']}")
    partial = destination.with_suffix(destination.suffix + ".part")
    if partial.exists():
        partial.unlink()
    try:
        os.link(cached, partial)
    except OSError:
        shutil.copyfile(cached, partial)
    os.replace(partial, destination)
    return "written"


def fetch(row: dict, output_dir: Path, transport: str) -> str:
    destination = output_dir / row["filename"]
    if destination.exists():
        if destination.stat().st_size != row["size"] or sha256_file(destination) != row["sha256"]:
            raise ValueError(f"existing destination is not the pinned object: {destination}")
        return "skipped"
    if transport in {"auto", "hf-xet"}:
        try:
            from huggingface_hub import hf_hub_download

            cached = Path(
                hf_hub_download(
                    repo_id=UPSTREAM_REPOSITORY,
                    filename=row["path"],
                    repo_type="dataset",
                    revision=UPSTREAM_REVISION,
                )
            )
            return _finish_cached(row, cached, destination)
        except ImportError:
            if transport == "hf-xet":
                raise
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > row["size"]:
        raise ValueError(f"partial file exceeds expected size: {partial}")
    url = (
        f"https://huggingface.co/datasets/{UPSTREAM_REPOSITORY}/resolve/"
        f"{UPSTREAM_REVISION}/{quote(row['path'], safe='/')}"
    )
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            raise RuntimeError("upstream did not honor the resume Range request")
        with partial.open("ab" if offset else "wb") as handle:
            for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                if block:
                    handle.write(block)
    if partial.stat().st_size != row["size"] or sha256_file(partial) != row["sha256"]:
        raise ValueError(f"downloaded object failed size/SHA verification: {row['filename']}")
    os.replace(partial, destination)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--transport", choices=("auto", "hf-xet", "http"), default="auto"
    )
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(
        (ROOT / "verification" / "upstream_archives.json").read_text(encoding="utf-8")
    )
    if args.plan:
        print(json.dumps({"objects": manifest["objects"], "total_bytes": sum(row["size"] for row in manifest["objects"])}, indent=2))
        return
    if args.num_workers < 1 or args.num_workers > 8:
        parser.error("--num-workers must be between 1 and 8")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {"written": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        statuses = executor.map(
            lambda row: fetch(row, args.output_dir, args.transport), manifest["objects"]
        )
        for status in statuses:
            results[status] += 1
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
