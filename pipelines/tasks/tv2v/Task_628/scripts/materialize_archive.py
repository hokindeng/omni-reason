#!/usr/bin/env python3
"""Stream one versioned shared AV2 Sensor archive into a local Task 628 Raw tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

import boto3


def selected_member(member: tarfile.TarInfo, logs: set[str] | None) -> tuple[str, ...] | None:
    parts = PurePosixPath(member.name).parts
    if len(parts) < 4 or parts[0] != "sensor" or parts[1] not in ("train", "val"):
        return None
    split, log = parts[1:3]
    if not re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", log):
        return None
    if logs is not None and log not in logs:
        return None
    relative = parts[3:]
    if relative in (("annotations.feather",), ("city_SE3_egovehicle.feather",),
                    ("calibration", "intrinsics.feather"),
                    ("calibration", "egovehicle_SE3_sensor.feather")):
        return (split, log, *relative)
    if (len(relative) == 4 and relative[:2] == ("sensors", "cameras")
            and relative[2].startswith("ring_") and relative[3].endswith(".jpg")
            and relative[3][:-4].isdigit()):
        return (split, log, *relative)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--archive", required=True, help="One of the 20 official tar names")
    parser.add_argument("--output", required=True, type=Path,
                        help="Directory containing train/ and val/ after extraction")
    parser.add_argument("--logs", help="Optional comma-separated log IDs for a small Gate B subset")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["schema"] != "task628-full-av2-sensor-raw-manifest/1":
        parser.error("expected a sealed complete AV2 Sensor Raw manifest")
    archives = {entry["name"]: entry for entry in manifest["archives"]}
    if len(archives) != 20 or args.archive not in archives:
        parser.error("archive is not in the complete 20-shard Raw manifest")
    item = archives[args.archive]
    prefix = "s3://__OMNI_TV2V_BUCKET__/"
    if not item["destination_uri"].startswith(prefix):
        parser.error("archive URI is outside the trusted Raw bucket")
    key = item["destination_uri"][len(prefix):]
    s3 = boto3.client("s3", region_name="us-east-2")
    head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key,
                          VersionId=item["destination_version_id"], ChecksumMode="ENABLED")
    if head["ContentLength"] != item["source_size"] or head.get("ChecksumSHA256") != item["composite_sha256"]:
        raise ValueError("archive version, size or S3 checksum differs from sealed Raw manifest")
    stream = s3.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key,
                           VersionId=item["destination_version_id"])["Body"]
    logs = set(args.logs.split(",")) if args.logs else None
    count = 0
    total = 0
    seen_aux: dict[str, set[tuple[str, ...]]] = {}
    seen_cameras: dict[str, set[str]] = {}
    try:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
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
                if relative[2] == "sensors":
                    seen_cameras.setdefault(log, set()).add(relative[4])
                else:
                    seen_aux.setdefault(log, set()).add(relative[2:])
    finally:
        stream.close()
    expected_aux = {("annotations.feather",), ("city_SE3_egovehicle.feather",),
                    ("calibration", "intrinsics.feather"),
                    ("calibration", "egovehicle_SE3_sensor.feather")}
    if logs is not None and set(seen_aux) != logs:
        raise ValueError(f"selected log coverage differs: expected {logs}, got {set(seen_aux)}")
    for log, aux in seen_aux.items():
        if aux != expected_aux or len(seen_cameras.get(log, set())) != 7:
            raise ValueError(f"incomplete Task 628 materialization for log {log}")
    print(json.dumps({"archive": args.archive, "selected_files": count,
                      "selected_bytes": total, "output": str(args.output)}))


if __name__ == "__main__":
    main()
