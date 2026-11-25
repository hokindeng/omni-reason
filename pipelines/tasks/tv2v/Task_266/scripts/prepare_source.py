#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

import boto3
from remotezip import RemoteZip


def source_url(value: str) -> str:
    if not value.startswith("s3://"):
        return value
    parsed = urlparse(value)
    return boto3.client("s3").generate_presigned_url(
        "get_object",
        Params={"Bucket": parsed.netloc, "Key": parsed.path.lstrip("/")},
        ExpiresIn=3600,
    )


@contextmanager
def open_archive(value: str):
    if not value.startswith("s3://"):
        with RemoteZip(value) as archive:
            yield archive
        return
    parsed = urlparse(value)
    with tempfile.TemporaryDirectory(prefix="task266-source-") as directory:
        local = Path(directory) / Path(parsed.path).name
        boto3.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(local))
        with zipfile.ZipFile(local) as archive:
            yield archive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inventory-json", type=Path, required=True)
    parser.add_argument("--ordinals", help="comma-separated sparse candidate ordinals; omit for all")
    args = parser.parse_args()

    requested = None
    if args.ordinals:
        requested = [int(value) for value in args.ordinals.split(",")]
        if len(requested) != len(set(requested)) or any(value < 0 for value in requested):
            parser.error("--ordinals must contain unique non-negative integers")

    with open_archive(args.archive) as archive:
        infos = sorted(
            (
                item
                for item in archive.infolist()
                if not item.is_dir() and item.filename.lower().endswith(".mp4")
            ),
            key=lambda item: item.filename.encode("utf-8"),
        )
        if requested is not None and any(value >= len(infos) for value in requested):
            parser.error("--ordinals contains a value outside the archive inventory")
        records = [
            {"bytes": item.file_size, "crc32": item.CRC, "member": item.filename}
            for item in infos
        ]
        args.inventory_json.parent.mkdir(parents=True, exist_ok=True)
        args.inventory_json.write_text(json.dumps(records, sort_keys=True, separators=(",", ":")))
        selected = range(len(infos)) if requested is None else requested
        for ordinal in selected:
            item = infos[ordinal]
            destination = args.output_dir / item.filename
            if destination.exists():
                if destination.stat().st_size != item.file_size:
                    raise ValueError(f"existing source size mismatch: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, destination.open("xb") as target:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    target.write(block)
            if destination.stat().st_size != item.file_size:
                raise ValueError(f"extracted source size mismatch: {destination}")
            print(f"{ordinal}\t{item.filename}\t{item.file_size}")
    print(json.dumps({"candidate_count": len(infos), "extracted_count": len(infos) if requested is None else len(requested)}))


if __name__ == "__main__":
    main()
