#!/usr/bin/env python3
"""Freeze the public metadata for Task 248's exact official TAO frame archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    TAO_HF_ARCHIVES,
    TAO_HF_REPOSITORY,
    TAO_HF_REVISION,
)
from src.pipeline.source import canonical_bytes  # noqa: E402


def read_json(url: str) -> Any:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "tv2v-reasoning-task248-manifest/1"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different manifest: {path}")
        return
    path.write_bytes(payload)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives-root",
        type=Path,
        required=True,
        help="hf download root containing frames/train/*.zip and frames/val/*.zip",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archives_root = args.archives_root.resolve()
    if not archives_root.is_dir():
        parser.error("--archives-root must be an existing directory")

    encoded_repository = urllib.parse.quote(TAO_HF_REPOSITORY, safe="/")
    encoded_revision = urllib.parse.quote(TAO_HF_REVISION, safe="")
    observed: dict[str, dict[str, Any]] = {}
    for split in ("train", "val"):
        url = (
            f"https://huggingface.co/api/datasets/{encoded_repository}/tree/"
            f"{encoded_revision}/frames/{split}?recursive=true&expand=true"
        )
        payload = read_json(url)
        if not isinstance(payload, list):
            raise ValueError(f"Unexpected Hugging Face tree response for {split}")
        for item in payload:
            if not isinstance(item, dict) or item.get("type") != "file":
                continue
            path = item.get("path")
            size = item.get("size")
            if not isinstance(path, str) or not isinstance(size, int):
                raise ValueError(f"Malformed Hugging Face archive record: {path!r}")
            if path in observed:
                raise ValueError(f"Duplicate Hugging Face archive record: {path}")
            observed[path] = {
                "path": path,
                "size_bytes": size,
                "archive_sha256": "",
            }
    observed_sizes = {path: item["size_bytes"] for path, item in observed.items()}
    if observed_sizes != TAO_HF_ARCHIVES:
        raise ValueError(
            "Official TAO frame archive set/size is not the frozen revision"
        )
    for path in sorted(observed):
        archive = archives_root / path
        expected = observed[path]
        if not archive.is_file() or archive.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"Downloaded archive size mismatch: {path}")
        expected["archive_sha256"] = sha256_file(archive)

    manifest: dict[str, Any] = {
        "schema_version": "task-248-upstream-archive-manifest/1",
        "repository": TAO_HF_REPOSITORY,
        "repository_type": "dataset",
        "revision": TAO_HF_REVISION,
        "gated_access": True,
        "local_archive_verification": "official-hf-download+size+sha256-frozen",
        "files": [observed[path] for path in sorted(observed)],
        "file_count": len(observed),
        "total_bytes": sum(item["size_bytes"] for item in observed.values()),
    }
    manifest["manifest_digest_sha256"] = hashlib.sha256(
        canonical_bytes(manifest)
    ).hexdigest()
    output = args.output.resolve()
    write_same_or_fail(
        output,
        json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
