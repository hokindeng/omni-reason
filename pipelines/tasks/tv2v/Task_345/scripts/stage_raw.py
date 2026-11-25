#!/usr/bin/env python3
"""Stage exact-VersionId Task 345 Raw objects on an EC2 worker."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import ANNOTATION_OBJECTS, VIDEO_PARTS  # noqa: E402

BUCKET = "__OMNI_TV2V_BUCKET__"


def write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise FileExistsError(f"refusing to overwrite different staged file: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary path already exists: {temporary}")
    temporary.write_bytes(payload)
    os.rename(temporary, path)


class ConcatenatedS3Parts(io.RawIOBase):
    """Expose version-pinned S3 split objects as one verified byte stream."""

    def __init__(self, client: Any):
        self.client = client
        self.index = -1
        self.body = None
        self.digest = None
        self.count = 0
        self.results: list[dict[str, Any]] = []
        self._advance()

    def readable(self) -> bool:
        return True

    def _finish(self) -> None:
        if self.index < 0 or self.body is None:
            return
        item = VIDEO_PARTS[self.index]
        observed = self.digest.hexdigest()
        if self.count != item.size_bytes or observed != item.sha256:
            raise ValueError(f"video part failed size/hash verification: {item.relative_name}")
        self.body.close()
        self.results.append({
            "key": item.key, "version_id": item.version_id,
            "size_bytes": self.count, "sha256": observed,
        })
        self.body = None

    def _advance(self) -> bool:
        self._finish()
        self.index += 1
        if self.index >= len(VIDEO_PARTS):
            return False
        item = VIDEO_PARTS[self.index]
        response = self.client.get_object(
            Bucket=BUCKET, Key=item.key, VersionId=item.version_id,
        )
        if int(response["ContentLength"]) != item.size_bytes:
            raise ValueError(f"video part length changed: {item.relative_name}")
        self.body = response["Body"]
        self.digest = hashlib.sha256()
        self.count = 0
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        target = memoryview(buffer).cast("B")
        written = 0
        while written < len(target):
            if self.body is None:
                break
            chunk = self.body.read(len(target) - written)
            if not chunk:
                if not self._advance():
                    break
                continue
            target[written:written + len(chunk)] = chunk
            self.digest.update(chunk)
            self.count += len(chunk)
            written += len(chunk)
        return written

    def close(self) -> None:
        if self.body is not None:
            self.body.close()
            self.body = None
        super().close()


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 2:
        raise ValueError(f"unsafe tar member: {name!r}")
    if path.parts[0] != "Activity_Videos" or path.suffix.lower() not in {".mp4", ".mkv", ".webm"}:
        raise ValueError(f"unexpected tar file member: {name!r}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--aws-profile")
    args = parser.parse_args()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
    client = session.client("s3", region_name="us-east-2")
    annotations: dict[str, Any] = {}
    annotation_receipts = []
    for item in ANNOTATION_OBJECTS:
        response = client.get_object(Bucket=BUCKET, Key=item.key, VersionId=item.version_id)
        payload = response["Body"].read()
        digest = hashlib.sha256(payload).hexdigest()
        if len(payload) != item.size_bytes or digest != item.sha256:
            raise ValueError(f"annotation failed frozen size/hash: {item.relative_name}")
        write_new(output / "annotations" / item.relative_name, payload)
        annotations[Path(item.relative_name).stem] = json.loads(payload)
        annotation_receipts.append({"key": item.key, "version_id": item.version_id,
                                    "size_bytes": len(payload), "sha256": digest})
    wanted = set().union(*(set(value) for value in annotations.values()))
    extracted: list[dict[str, Any]] = []
    stream = ConcatenatedS3Parts(client)
    buffered = io.BufferedReader(stream, 8 * 1024 * 1024)
    try:
        with tarfile.open(fileobj=buffered, mode="r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                member_path = safe_member(member.name)
                if member_path.stem not in wanted:
                    continue
                destination = output.joinpath(*member_path.parts)
                if destination.exists():
                    raise FileExistsError(f"refusing to overwrite staged source: {destination}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"tar member is unreadable: {member.name}")
                digest = hashlib.sha256()
                count = 0
                with temporary.open("xb") as handle:
                    while chunk := source.read(4 * 1024 * 1024):
                        handle.write(chunk)
                        digest.update(chunk)
                        count += len(chunk)
                if count != member.size:
                    raise ValueError(f"short extracted tar member: {member.name}")
                os.rename(temporary, destination)
                extracted.append({"relative_path": member_path.as_posix(),
                                  "size_bytes": count, "sha256": digest.hexdigest()})
        while buffered.read(8 * 1024 * 1024):
            pass
    finally:
        buffered.close()
    found = {PurePosixPath(item["relative_path"]).stem for item in extracted}
    if found != wanted or len(extracted) != len(wanted):
        raise ValueError(f"staged source coverage differs: found={len(found)} wanted={len(wanted)}")
    receipt = {
        "schema_version": "task345-raw-staging/1", "bucket": BUCKET,
        "annotations": annotation_receipts, "video_parts": stream.results,
        "annotated_video_count": len(wanted), "extracted_video_count": len(extracted),
        "extracted_bytes": sum(item["size_bytes"] for item in extracted),
        "extracted_files": extracted, "valid": True,
    }
    write_new(args.receipt.resolve(),
              (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({key: value for key, value in receipt.items() if key != "extracted_files"},
                     ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
