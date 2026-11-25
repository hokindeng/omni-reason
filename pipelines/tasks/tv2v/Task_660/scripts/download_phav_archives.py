#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SOURCE = {
    "rgb": {
        "infohash": "7a8b49530d40331d4fbdf0511844d52996683196",
        "item": "academictorrents_7a8b49530d40331d4fbdf0511844d52996683196",
        "prefix": "img",
    },
    "semantic": {
        "infohash": "67c77d6a9363e640c8a0ce7f7d2a028f50a9cd55",
        "item": "academictorrents_67c77d6a9363e640c8a0ce7f7d2a028f50a9cd55",
        "prefix": "classgt",
    },
    "instance": {
        "infohash": "109e763bb419a96165494bf50b60a39df38f4720",
        "item": "academictorrents_109e763bb419a96165494bf50b60a39df38f4720",
        "prefix": "instancegt",
    },
    "flow": {
        "infohash": "52719e28efd10da65fa9ed1539792988e0f5bcf3",
        "item": "academictorrents_52719e28efd10da65fa9ed1539792988e0f5bcf3",
        "prefix": "flow",
    },
}


@dataclass(frozen=True)
class Archive:
    modality: str
    group_id: str
    filename: str
    item: str
    expected_bytes: int
    expected_sha1: str
    expected_md5: str


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Acquire aligned PHAV archives from Internet Archive's immutable "
            "Academic Torrents mirrors"
        )
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--group-id",
        action="append",
        help="PHAV archive group ID; repeat for multiple aligned groups",
    )
    selection.add_argument(
        "--group-file",
        type=Path,
        help="JSON document containing the explicit group_ids array",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--modality",
        action="append",
        choices=tuple(SOURCE),
        help="Acquire only this modality; repeat as needed (default: all)",
    )
    parser.add_argument("--workers", type=positive_int, default=6)
    parser.add_argument("--timeout-seconds", type=positive_int, default=3600)
    parser.add_argument("--curl", default="curl")
    return parser.parse_args()


def normalized_group_ids(values: list[str]) -> tuple[str, ...]:
    if any(not re.fullmatch(r"[0-9]+", value) for value in values):
        raise ValueError("group IDs must contain ASCII digits only")
    normalized = tuple(sorted(set(values), key=lambda value: (int(value), value)))
    if len(normalized) != len(values):
        raise ValueError("group IDs must be unique")
    return normalized


def selected_group_ids(args: argparse.Namespace) -> tuple[str, ...]:
    if args.group_file is None:
        return normalized_group_ids(args.group_id)
    document = json.loads(args.group_file.read_text(encoding="utf-8"))
    values = document.get("group_ids") if isinstance(document, dict) else None
    if not isinstance(values, list) or not values or not all(
        isinstance(value, str) for value in values
    ):
        raise ValueError("group file must contain a non-empty group_ids string array")
    return normalized_group_ids(values)


def fetch_metadata(item: str) -> dict[str, Any]:
    url = f"https://archive.org/metadata/{item}"
    request = urllib.request.Request(url, headers={"User-Agent": "Task660/0.2"})
    with urllib.request.urlopen(request, timeout=60) as response:
        value = json.load(response)
    if value.get("is_dark") is True:
        raise ValueError(f"Internet Archive item is unavailable: {item}")
    if value.get("metadata", {}).get("identifier") != item:
        raise ValueError(f"Internet Archive identifier mismatch: {item}")
    return value


def build_archives(
    group_ids: tuple[str, ...], modalities: tuple[str, ...]
) -> tuple[list[Archive], dict[str, Any]]:
    archives: list[Archive] = []
    source_documents: dict[str, Any] = {}
    for modality in modalities:
        source = SOURCE[modality]
        metadata = fetch_metadata(source["item"])
        by_name = {file["name"]: file for file in metadata.get("files", [])}
        source_documents[modality] = {
            "academic_torrents_infohash": source["infohash"],
            "internet_archive_item": source["item"],
            "metadata_url": f"https://archive.org/metadata/{source['item']}",
        }
        for group_id in group_ids:
            filename = f"{source['prefix']}_{group_id}.tar.bz2"
            entry = by_name.get(filename)
            if entry is None:
                raise ValueError(f"Missing {modality} archive: {filename}")
            expected = {key: entry.get(key) for key in ("size", "sha1", "md5")}
            if not (
                isinstance(expected["size"], str)
                and expected["size"].isdigit()
                and isinstance(expected["sha1"], str)
                and re.fullmatch(r"[0-9a-f]{40}", expected["sha1"])
                and isinstance(expected["md5"], str)
                and re.fullmatch(r"[0-9a-f]{32}", expected["md5"])
            ):
                raise ValueError(f"Incomplete mirror integrity metadata: {filename}")
            archives.append(
                Archive(
                    modality=modality,
                    group_id=group_id,
                    filename=filename,
                    item=source["item"],
                    expected_bytes=int(expected["size"]),
                    expected_sha1=expected["sha1"],
                    expected_md5=expected["md5"],
                )
            )
    return archives, source_documents


def file_hashes(path: Path) -> dict[str, str]:
    digests = {
        "md5": hashlib.md5(usedforsecurity=False),
        "sha1": hashlib.sha1(usedforsecurity=False),
        "sha256": hashlib.sha256(),
    }
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            for digest in digests.values():
                digest.update(chunk)
    return {name: digest.hexdigest() for name, digest in digests.items()}


def validate_archive(path: Path, archive: Archive) -> dict[str, str]:
    if path.stat().st_size != archive.expected_bytes:
        raise ValueError(
            f"Size mismatch for {path}: {path.stat().st_size} != {archive.expected_bytes}"
        )
    hashes = file_hashes(path)
    if hashes["sha1"] != archive.expected_sha1:
        raise ValueError(f"SHA-1 mismatch for {path}")
    if hashes["md5"] != archive.expected_md5:
        raise ValueError(f"MD5 mismatch for {path}")
    return hashes


def acquire_archive(
    archive: Archive,
    output_root: Path,
    curl: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    directory = output_root / archive.modality
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / archive.filename
    status = "resumed"
    if not destination.exists():
        partial = destination.with_name(f".{destination.name}.part")
        url = (
            f"https://archive.org/download/{archive.item}/"
            f"{urllib.parse.quote(archive.filename)}"
        )
        subprocess.run(
            [
                curl,
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "8",
                "--retry-all-errors",
                "--continue-at",
                "-",
                "--connect-timeout",
                "30",
                "--max-time",
                str(timeout_seconds),
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
        hashes = validate_archive(partial, archive)
        partial.replace(destination)
        status = "downloaded"
    else:
        hashes = validate_archive(destination, archive)
    return {
        "modality": archive.modality,
        "group_id": archive.group_id,
        "filename": archive.filename,
        "relative_path": destination.relative_to(output_root).as_posix(),
        "source_url": (
            f"https://archive.org/download/{archive.item}/"
            f"{urllib.parse.quote(archive.filename)}"
        ),
        "bytes": archive.expected_bytes,
        "md5": hashes["md5"],
        "sha1": hashes["sha1"],
        "sha256": hashes["sha256"],
        "status": status,
    }


def write_manifest(path: Path, document: dict[str, Any]) -> None:
    payload = json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite different manifest: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    group_ids = selected_group_ids(args)
    modalities = tuple(args.modality or SOURCE)
    if len(modalities) != len(set(modalities)):
        raise ValueError("modalities must be unique")
    output_root = args.output_root.resolve()
    archives, source_documents = build_archives(group_ids, modalities)
    curl_version = subprocess.run(
        [args.curl, "--version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()[0]
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                acquire_archive,
                archive,
                output_root,
                args.curl,
                args.timeout_seconds,
            ): archive
            for archive in archives
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    document = {
        "schema": "task660-phav-selective-acquisition/2",
        "transport": "https",
        "client": curl_version,
        "groups": list(group_ids),
        "modalities": list(modalities),
        "sources": source_documents,
        "archives": sorted(
            (
                {key: value for key, value in result.items() if key != "status"}
                for result in results
            ),
            key=lambda value: (int(value["group_id"]), value["modality"]),
        ),
    }
    write_manifest(args.manifest.resolve(), document)
    print(
        json.dumps(
            {
                "status": "PASS",
                "manifest": str(args.manifest.resolve()),
                "groups": list(group_ids),
                "modalities": list(modalities),
                "archive_count": len(results),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
