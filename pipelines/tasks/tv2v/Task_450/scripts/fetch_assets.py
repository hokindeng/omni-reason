#!/usr/bin/env python3
"""Fetch selected immutable Objaverse GLBs and verify frozen byte identities."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src import config
from src.assets import asset_record, load_population, resolve_asset


def parse_indices(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError(
            "candidate indices must be non-empty and unique"
        )
    return result


def _download(
    url: str,
    destination: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    last_mismatch = ""
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "tv2v-task450-fetch/2"},
            )
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                destination.open("xb") as output,
            ):
                digest = hashlib.sha256()
                observed_bytes = 0
                while block := response.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    observed_bytes += len(block)
            observed_sha256 = digest.hexdigest()
            if (
                observed_bytes == expected_bytes
                and observed_sha256 == expected_sha256
            ):
                return
            last_mismatch = (
                f"expected {expected_bytes} bytes/{expected_sha256}, observed "
                f"{observed_bytes} bytes/{observed_sha256}"
            )
            destination.unlink(missing_ok=True)
        except (TimeoutError, urllib.error.URLError):
            destination.unlink(missing_ok=True)
            if attempt == 4:
                raise
        if attempt < 4:
            time.sleep(5 * (attempt + 1))
    raise ValueError(f"downloaded asset identity mismatch: {last_mismatch}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--asset-inventory", required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--candidate-indices", required=True, type=parse_indices)
    args = parser.parse_args()

    population = load_population(
        str(Path(args.source_root).resolve()),
        str(Path(args.asset_inventory).resolve()),
    )
    asset_root = Path(args.asset_root)
    asset_root.mkdir(parents=True, exist_ok=True)
    for candidate_index in args.candidate_indices:
        record = asset_record(population, candidate_index)
        destination = asset_root / Path(record.object_path)
        if destination.exists():
            resolve_asset(asset_root, record)
            print(f"RESUMED {candidate_index} {record.uid}", flush=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded_path = urllib.parse.quote(record.object_path, safe="/")
        url = (
            "https://huggingface.co/datasets/allenai/objaverse/resolve/"
            f"{config.DATASET_REVISION}/{encoded_path}"
        )
        temporary_root = Path(tempfile.mkdtemp(prefix=".t450-fetch-", dir=asset_root))
        temporary = temporary_root / "asset.glb"
        try:
            if record.bytes is None or record.sha256 is None:
                raise ValueError(f"asset inventory has no byte identity: {record.uid}")
            _download(
                url,
                temporary,
                expected_bytes=record.bytes,
                expected_sha256=record.sha256,
            )
            resolved_root = temporary_root / Path(record.object_path).parent
            resolved_root.mkdir(parents=True, exist_ok=True)
            resolved = resolved_root / f"{record.uid}.glb"
            temporary.replace(resolved)
            resolve_asset(temporary_root, record)
            try:
                os.link(resolved, destination)
            except FileExistsError:
                resolve_asset(asset_root, record)
            print(f"FETCHED {candidate_index} {record.uid}", flush=True)
        finally:
            for path in sorted(
                temporary_root.rglob("*"),
                key=lambda item: len(item.parts),
                reverse=True,
            ):
                if path.is_file():
                    path.unlink()
                elif path.is_dir():
                    path.rmdir()
            temporary_root.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
