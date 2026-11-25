#!/usr/bin/env python3
"""Build the exact-version Task 538 Raw manifest from staged bytes and S3.

The command is intentionally read-only with respect to S3.  It hashes every
archive named by the complete source census locally, then uses ``aws s3api
head-object`` to bind the matching object to its current VersionId and byte
count.  The output is create-or-identical so a changed manifest cannot be
silently replaced.

Run this on the approved compute boundary after the complete Raw tree has been
staged.  The caller must provide the immutable Raw ingest revision recorded by
the ingest process; this tool does not invent one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402


SCHEMA = "task538-full-raw-manifest/1"


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_source_census(path: Path) -> dict[str, Any]:
    census = read_json(path)
    if census.get("schema") != "task538-gate-a-source-census/2":
        raise ValueError("source census schema mismatch")
    if census.get("complete_archive_population") is not True:
        raise ValueError("source census is not complete")
    observed = census.get("census_digest")
    expected = canonical_sha256({key: value for key, value in census.items() if key != "census_digest"})
    if observed != expected:
        raise ValueError("source census digest mismatch")
    archives = census.get("source_archives")
    if not isinstance(archives, list) or not archives:
        raise ValueError("source census has no source archives")
    paths = [item.get("path") for item in archives]
    if any(not isinstance(path, str) or not path or PurePosixPath(path).is_absolute() for path in paths):
        raise ValueError("source census contains an invalid archive path")
    if len(set(paths)) != len(paths):
        raise ValueError("source census contains duplicate archive paths")
    return census


def parse_s3_prefix(value: str) -> tuple[str, str]:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("--s3-prefix must be an s3://bucket/prefix URI")
    prefix = parsed.path.lstrip("/").rstrip("/")
    if not prefix:
        raise ValueError("--s3-prefix must include a non-empty prefix")
    return parsed.netloc, prefix


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def head_object(
    *, bucket: str, key: str, profile: str | None, region: str | None
) -> dict[str, Any]:
    command = ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key, "--output", "json"]
    if profile:
        command.extend(["--profile", profile])
    if region:
        command.extend(["--region", region])
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown aws error"
        raise RuntimeError(f"head-object failed for s3://{bucket}/{key}: {detail}")
    value = json.loads(result.stdout)
    version_id = value.get("VersionId")
    if not version_id or version_id == "null":
        raise ValueError(f"S3 object has no concrete VersionId: s3://{bucket}/{key}")
    return value


def inspect_archive(
    item: dict[str, Any], *, raw_root: Path, bucket: str, prefix: str,
    profile: str | None, region: str | None,
) -> dict[str, Any]:
    relative = PurePosixPath(str(item["path"]))
    local_path = raw_root.joinpath(*relative.parts)
    if not local_path.is_file():
        raise FileNotFoundError(f"missing staged Raw archive: {local_path}")
    size = local_path.stat().st_size
    expected_size = int(item["bytes"])
    if size != expected_size:
        raise ValueError(f"local byte count drift for {relative}: {size} != {expected_size}")
    digest = file_sha256(local_path)
    if digest != item["sha256"]:
        raise ValueError(f"local SHA-256 drift for {relative}: {digest} != {item['sha256']}")

    key = f"{prefix}/{relative.as_posix()}"
    remote = head_object(bucket=bucket, key=key, profile=profile, region=region)
    remote_size = int(remote.get("ContentLength", -1))
    if remote_size != size:
        raise ValueError(f"S3 byte count drift for {relative}: {remote_size} != {size}")
    return {
        "path": relative.as_posix(),
        "uri": f"s3://{bucket}/{key}",
        "version_id": str(remote["VersionId"]),
        "bytes": size,
        "sha256": digest,
    }


def build_manifest(
    *, census: dict[str, Any], archives: list[dict[str, Any]],
    s3_prefix: str, raw_ingest_revision: str,
) -> dict[str, Any]:
    expected = {item["path"]: item for item in census["source_archives"]}
    observed = {item["path"]: item for item in archives}
    if set(observed) != set(expected):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        raise ValueError(f"archive population mismatch; missing={len(missing)} extra={len(extra)}")
    ordered = [observed[path] for path in sorted(observed)]
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name, "modality": DEFAULT_CONFIG.modality},
        "upstream": {
            "dataset": DEFAULT_CONFIG.source_dataset,
            "revision": DEFAULT_CONFIG.upstream_revision,
            "raw_ingest_revision": raw_ingest_revision,
            "source_census_digest": census["census_digest"],
        },
        "s3_prefix": s3_prefix.rstrip("/"),
        "archives": ordered,
        "summary": {
            "archive_count": len(ordered),
            "total_bytes": sum(item["bytes"] for item in ordered),
        },
        "manifest_digest": "",
    }
    manifest["manifest_digest"] = canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_digest"}
    )
    return manifest


def write_create_or_identical(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite changed manifest: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-census", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--raw-ingest-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--profile")
    parser.add_argument("--region")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError("--workers must be between 1 and 32")
    if not args.raw_ingest_revision.strip():
        raise ValueError("--raw-ingest-revision must be non-empty")
    census = load_source_census(args.source_census)
    bucket, prefix = parse_s3_prefix(args.s3_prefix)
    items = list(census["source_archives"])
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                inspect_archive, item, raw_root=args.raw_root, bucket=bucket,
                prefix=prefix, profile=args.profile, region=args.region,
            ): item["path"]
            for item in items
        }
        failures = []
        for future in as_completed(futures):
            path = futures[future]
            try:
                results[path] = future.result()
            except Exception as exc:  # noqa: BLE001 - aggregate all failed archives
                failures.append(f"{path}: {exc}")
            if len(results) % 25 == 0:
                print(json.dumps({"status": "PROGRESS", "verified_archives": len(results), "total_archives": len(items)}), flush=True)
    if failures:
        raise RuntimeError("Raw manifest verification failed:\n" + "\n".join(sorted(failures)))
    manifest = build_manifest(
        census=census, archives=list(results.values()),
        s3_prefix=f"s3://{bucket}/{prefix}",
        raw_ingest_revision=args.raw_ingest_revision.strip(),
    )
    write_create_or_identical(args.output, manifest)
    print(json.dumps({"status": "PASS", "archive_count": len(manifest["archives"]), "total_bytes": manifest["summary"]["total_bytes"], "source_census_digest": census["census_digest"], "manifest_digest": manifest["manifest_digest"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
