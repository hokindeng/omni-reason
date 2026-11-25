#!/usr/bin/env python3
"""Stream exact Task 628 AV2 archive versions into a Task 630 local Raw tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

import boto3


LOG_PATTERN = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def member_identity(member: tarfile.TarInfo) -> tuple[str, str] | None:
    parts = PurePosixPath(member.name).parts
    if len(parts) < 4 or parts[0] != "sensor" or parts[1] not in ("train", "val"):
        return None
    if not LOG_PATTERN.fullmatch(parts[2]):
        return None
    return parts[1], parts[2]


def selected_member(member: tarfile.TarInfo, logs: set[str]) -> tuple[str, ...] | None:
    identity = member_identity(member)
    if identity is None or identity[1] not in logs:
        return None
    parts = PurePosixPath(member.name).parts
    split, log = identity
    relative = parts[3:]
    if relative in (
        ("annotations.feather",),
        ("city_SE3_egovehicle.feather",),
        ("calibration", "intrinsics.feather"),
        ("calibration", "egovehicle_SE3_sensor.feather"),
    ):
        return (split, log, *relative)
    if (
        len(relative) == 4
        and relative[:2] == ("sensors", "cameras")
        and relative[2].startswith("ring_")
        and relative[3].endswith(".jpg")
        and relative[3][:-4].isdigit()
    ):
        return (split, log, *relative)
    if (
        len(relative) == 3
        and relative[:2] == ("sensors", "lidar")
        and relative[2].endswith(".feather")
        and relative[2][:-8].isdigit()
    ):
        return (split, log, *relative)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--archive", required=True, help="One sealed AV2 Sensor tar name")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--logs", required=True, help="Comma-separated log IDs")
    parser.add_argument(
        "--stop-after-selected-logs",
        action="store_true",
        help="Stop streaming when grouped tar order advances beyond all selected logs",
    )
    args = parser.parse_args()
    logs = set(args.logs.split(","))
    if not logs or any(not LOG_PATTERN.fullmatch(log) for log in logs):
        parser.error("logs must contain canonical AV2 log IDs")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "task628-full-av2-sensor-raw-manifest/1":
        parser.error("expected Task 628's sealed complete AV2 Sensor manifest")
    archives = {entry["name"]: entry for entry in manifest["archives"]}
    if args.archive not in archives:
        parser.error("archive is not present in the sealed manifest")
    item = archives[args.archive]
    prefix = "s3://__OMNI_TV2V_BUCKET__/"
    if not item["destination_uri"].startswith(prefix):
        parser.error("archive URI is outside the trusted Raw bucket")
    key = item["destination_uri"][len(prefix):]
    s3 = boto3.client("s3", region_name="us-east-2")
    head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key,
                          VersionId=item["destination_version_id"], ChecksumMode="ENABLED")
    if head["ContentLength"] != item["source_size"] or head.get("ChecksumSHA256") != item["composite_sha256"]:
        raise ValueError("archive version, size or checksum differs from the sealed manifest")
    stream = s3.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key,
                           VersionId=item["destination_version_id"])["Body"]
    count = 0
    total = 0
    seen_logs: set[str] = set()
    lidar_counts: dict[str, int] = {}
    camera_names: dict[str, set[str]] = {}
    auxiliary: dict[str, set[tuple[str, ...]]] = {}
    try:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                identity = member_identity(member)
                if (
                    args.stop_after_selected_logs
                    and seen_logs == logs
                    and identity is not None
                    and identity[1] not in logs
                ):
                    break
                relative = selected_member(member, logs)
                if relative is None:
                    continue
                if not member.isfile():
                    raise ValueError(f"required archive member is not a regular file: {member.name}")
                target = args.output.joinpath(*relative)
                if target.exists():
                    raise FileExistsError(f"refusing to overwrite materialized Raw file: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"unreadable archive member: {member.name}")
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".av2-", delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    try:
                        shutil.copyfileobj(source, temporary)
                    except Exception:
                        temporary_path.unlink(missing_ok=True)
                        raise
                if temporary_path.stat().st_size != member.size:
                    temporary_path.unlink(missing_ok=True)
                    raise ValueError(f"short archive member: {member.name}")
                temporary_path.replace(target)
                count += 1
                total += member.size
                log = relative[1]
                seen_logs.add(log)
                if relative[2:4] == ("sensors", "lidar"):
                    lidar_counts[log] = lidar_counts.get(log, 0) + 1
                elif relative[2:4] == ("sensors", "cameras"):
                    camera_names.setdefault(log, set()).add(relative[4])
                else:
                    auxiliary.setdefault(log, set()).add(relative[2:])
    finally:
        stream.close()
    expected_auxiliary = {
        ("annotations.feather",),
        ("city_SE3_egovehicle.feather",),
        ("calibration", "intrinsics.feather"),
        ("calibration", "egovehicle_SE3_sensor.feather"),
    }
    if seen_logs != logs:
        raise ValueError(f"selected log coverage differs: expected {logs}, got {seen_logs}")
    for log in logs:
        if auxiliary.get(log) != expected_auxiliary:
            raise ValueError(f"incomplete auxiliary files for {log}")
        if len(camera_names.get(log, set())) != 7:
            raise ValueError(f"incomplete seven-camera coverage for {log}")
        if lidar_counts.get(log, 0) < 50:
            raise ValueError(f"insufficient LiDAR frames for {log}")
    print(json.dumps({"archive": args.archive, "selected_logs": sorted(logs),
                      "selected_files": count, "selected_bytes": total,
                      "lidar_frames": lidar_counts, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
