#!/usr/bin/env python3
"""Resume and verify official Task 37 source archives without overwriting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


CATALOG_SCHEMA = "task37-source-catalog/1"


def _verify(path: Path, release: dict) -> None:
    if path.stat().st_size != release["archive_bytes"]:
        raise ValueError(f"archive byte size mismatch: {path}")
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    if md5.hexdigest() != release["archive_md5"]:
        raise ValueError(f"archive MD5 mismatch: {path}")
    expected_sha256 = release.get("archive_sha256")
    if expected_sha256 is not None and sha256.hexdigest() != expected_sha256:
        raise ValueError(f"archive SHA-256 mismatch: {path}")


def _destination(raw_root: Path, release: dict) -> Path:
    base = release.get("raw_subprefix") or f"sources/{release['release_id']}"
    return raw_root / str(base).rstrip("/") / "upstream" / release["archive_filename"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--through-priority", type=int)
    parser.add_argument("--only-release")
    args = parser.parse_args()
    if args.through_priority is not None and args.only_release is not None:
        parser.error("--through-priority and --only-release are mutually exclusive")

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    if catalog.get("schema_version") != CATALOG_SCHEMA:
        raise ValueError("unexpected Task 37 source catalog schema")
    releases = catalog.get("releases")
    if not isinstance(releases, list) or not releases:
        raise ValueError("source catalog releases are missing")

    completed = []
    for release in releases:
        if release["kind"] == "retained_horti" and args.only_release is None:
            continue
        if args.only_release is not None and release["release_id"] != args.only_release:
            continue
        if args.through_priority is not None and release["source_priority"] > args.through_priority:
            break
        destination = _destination(args.raw_root, release)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            _verify(destination, release)
            completed.append(release["release_id"])
            continue
        partial = destination.with_name(destination.name + ".partial")
        if partial.exists() and partial.stat().st_size == release["archive_bytes"]:
            _verify(partial, release)
            partial.rename(destination)
            completed.append(release["release_id"])
            continue
        download_url = release.get("download_url")
        if not isinstance(download_url, str) or not download_url:
            raise FileNotFoundError(
                f"shared archive is not present and has no independent download URL: {destination}"
            )
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "8",
                "--retry-delay",
                "5",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                download_url,
            ],
            check=True,
        )
        _verify(partial, release)
        partial.rename(destination)
        completed.append(release["release_id"])

    if args.only_release is not None and completed != [args.only_release]:
        raise ValueError(f"unknown or non-downloadable release: {args.only_release}")

    print(
        json.dumps(
            {
                "schema": "task37-source-download/1",
                "status": "PASS",
                "verified_releases": completed,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
