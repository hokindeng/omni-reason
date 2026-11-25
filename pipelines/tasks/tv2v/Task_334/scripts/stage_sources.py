#!/usr/bin/env python3
"""Version-pinned streaming extraction from the canonical Task_334 Raw archive."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.candidates import selected_candidates  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CAMERAS,
    DATASET_DIRECTORY,
    EXPECTED_CANDIDATES,
    GATE_B_SCREENING_SCENES,
    RAW_LFS_OBJECTS,
    RAW_LFS_TOTAL_BYTES,
    RAW_S3_URI,
    SOURCE_REVISION,
)

BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = RAW_S3_URI.removeprefix(f"s3://{BUCKET}/").rstrip("/")


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if (
        not result
        or len(set(result)) != len(result)
        or any(item < 0 or item >= EXPECTED_CANDIDATES for item in result)
    ):
        raise argparse.ArgumentTypeError(
            "indices are empty, duplicated, or out of range"
        )
    return result


class ConcatenatedS3Objects(io.RawIOBase):
    def __init__(self, s3: object, objects: tuple[dict[str, object], ...]):
        self._s3 = s3
        self._objects = iter(objects)
        self._body: BinaryIO | None = None
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def _open_next(self) -> bool:
        if self._body is not None:
            self._body.close()
        try:
            item = next(self._objects)
        except StopIteration:
            self._body = None
            return False
        response = self._s3.get_object(
            Bucket=BUCKET,
            Key=f"{PREFIX}/{item['key']}",
            VersionId=str(item["version_id"]),
        )
        if int(response["ContentLength"]) != int(item["bytes"]):
            raise ValueError(f"Raw object size drift: {item['key']}")
        self._body = response["Body"]
        return True

    def readinto(self, buffer: bytearray) -> int:
        view = memoryview(buffer)
        written = 0
        while written < len(view):
            if self._body is None and not self._open_next():
                break
            assert self._body is not None
            chunk = self._body.read(len(view) - written)
            if not chunk:
                self._body.close()
                self._body = None
                continue
            view[written : written + len(chunk)] = chunk
            written += len(chunk)
            self.bytes_read += len(chunk)
        return written

    def close(self) -> None:
        if self._body is not None:
            self._body.close()
        super().close()


def load_inventory(s3: object) -> tuple[dict[str, object], ...]:
    response = s3.get_object(Bucket=BUCKET, Key=f"{PREFIX}/inventory.json")
    inventory = json.loads(response["Body"].read())
    if (
        inventory.get("task_id") != "Task_334"
        or inventory.get("revision") != SOURCE_REVISION
        or inventory.get("lfs_object_count") != len(RAW_LFS_OBJECTS)
        or inventory.get("lfs_total_bytes") != RAW_LFS_TOTAL_BYTES
    ):
        raise ValueError("Raw inventory identity does not match Task_334")
    by_name = {item["key"]: item for item in inventory["objects"]}
    if set(by_name) != set(RAW_LFS_OBJECTS):
        raise ValueError("Raw inventory does not contain the exact 16 LFS objects")
    return tuple(by_name[name] for name in RAW_LFS_OBJECTS)


def wanted_members(indices: tuple[int, ...]) -> set[str]:
    wanted: set[str] = set()
    for candidate in selected_candidates(num_samples=None, candidate_indices=indices):
        base = f"{DATASET_DIRECTORY}/{candidate.scene_relative_path}"
        wanted.add(f"{base}/cameras/camera_extrinsics.json")
        wanted.update(f"{base}/videos/{camera}.mp4" for camera in CAMERAS)
    return wanted


def gate_b_screening_members() -> set[str]:
    wanted: set[str] = set()
    for configuration, strata in GATE_B_SCREENING_SCENES.items():
        for scene_number in (*strata["early_three_shot"], *strata["late_two_shot"]):
            base = f"{DATASET_DIRECTORY}/train/{configuration}/scene{scene_number}"
            wanted.add(f"{base}/cameras/camera_extrinsics.json")
            wanted.update(f"{base}/videos/{camera}.mp4" for camera in CAMERAS)
    return wanted


def safe_destination(output_root: Path, member_name: str) -> Path:
    relative = PurePosixPath(member_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe archive member: {member_name}")
    if not relative.parts or relative.parts[0] != DATASET_DIRECTORY:
        raise ValueError(f"unexpected archive root: {member_name}")
    destination = output_root.joinpath(*relative.parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def stage(
    *,
    output_root: Path,
    indices: tuple[int, ...] | None,
    extract_all: bool,
    gate_b_screening_pool: bool,
) -> None:
    s3 = boto3.client("s3", region_name="us-east-2")
    objects = load_inventory(s3)
    wanted = (
        None
        if extract_all
        else (
            gate_b_screening_members()
            if gate_b_screening_pool
            else wanted_members(indices or ())
        )
    )
    remaining = None if wanted is None else set(wanted)
    stream = ConcatenatedS3Objects(s3, objects)
    extracted = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(
                    f"archive contains a non-regular member: {member.name}"
                )
            if wanted is not None and member.name not in wanted:
                continue
            destination = safe_destination(output_root, member.name)
            if destination.exists():
                if destination.stat().st_size != member.size:
                    raise ValueError(
                        f"existing staged file has wrong size: {destination}"
                    )
                if remaining is not None:
                    remaining.discard(member.name)
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"could not read archive member: {member.name}")
            temporary = destination.with_name(f".{destination.name}.partial")
            if temporary.exists():
                temporary.unlink()
            with temporary.open("xb") as target:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            if temporary.stat().st_size != member.size:
                raise ValueError(f"staged member size mismatch: {member.name}")
            os.rename(temporary, destination)
            extracted += 1
            if remaining is not None:
                remaining.discard(member.name)
                if not remaining:
                    break
    if remaining:
        raise ValueError(
            f"archive ended before {len(remaining)} required members were found"
        )
    print(
        f"Task_334 staging complete: extracted={extracted} "
        f"streamed_bytes={stream.bytes_read} output={output_root}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--candidate-indices", type=parse_indices)
    selection.add_argument("--gate-b-screening-pool", action="store_true")
    selection.add_argument("--all", action="store_true")
    args = parser.parse_args()
    stage(
        output_root=args.output_root,
        indices=args.candidate_indices,
        extract_all=args.all,
        gate_b_screening_pool=args.gate_b_screening_pool,
    )


if __name__ == "__main__":
    main()
