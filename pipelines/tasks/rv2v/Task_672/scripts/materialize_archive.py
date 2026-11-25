#!/usr/bin/env python3
"""Stream one exact shared AV2 archive and retain Task 672 source files."""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import boto3

RING_CAMERAS = {
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_rear_left",
    "ring_rear_right",
    "ring_side_left",
    "ring_side_right",
}


def selected_member(member: tarfile.TarInfo, logs: set[str] | None) -> tuple[str, ...] | None:
    parts = Path(member.name).parts
    if len(parts) < 4 or parts[0] != "sensor" or parts[1] not in {"train", "val"}:
        return None
    split, log = parts[1], parts[2]
    if logs is not None and log not in logs:
        return None
    relative = parts[3:]
    if relative in {("annotations.feather",), ("city_SE3_egovehicle.feather",)}:
        return (split, log, *relative)
    if relative and relative[0] == "map" and len(relative) == 2:
        return (split, log, *relative)
    if (
        len(relative) == 4
        and relative[:2] == ("sensors", "cameras")
        and relative[2] in RING_CAMERAS
        and relative[3].endswith(".jpg")
    ):
        return (split, log, *relative)
    return None


def record_coverage(
    relative: tuple[str, ...],
    seen_aux: dict[str, set[tuple[str, ...]]],
    seen_cameras: dict[str, set[str]],
) -> None:
    """Record required auxiliary files and camera directories for one selected member."""
    log = relative[1]
    if relative[2:4] == ("sensors", "cameras"):
        seen_cameras.setdefault(log, set()).add(relative[4])
    else:
        seen_aux.setdefault(log, set()).add(relative[2:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--logs", help="Comma-separated log IDs")
    parser.add_argument(
        "--stop-after-selected-logs",
        action="store_true",
        help="Stop the stream after every selected log's contiguous tar block has ended",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    item = next((entry for entry in manifest["archives"] if entry["name"] == args.archive), None)
    if item is None:
        parser.error("archive is absent from the sealed manifest")
    prefix = "s3://__OMNI_TV2V_BUCKET__/"
    if not item["destination_uri"].startswith(prefix):
        raise ValueError("unexpected canonical Raw bucket")
    key = item["destination_uri"][len(prefix) :]
    s3 = boto3.client("s3")
    head = s3.head_object(
        Bucket="__OMNI_TV2V_BUCKET__",
        Key=key,
        VersionId=item["destination_version_id"],
        ChecksumMode="ENABLED",
    )
    if head["ContentLength"] != item["source_size"] or head.get("ChecksumSHA256") != item["composite_sha256"]:
        raise ValueError("archive version, size or checksum differs from sealed Raw manifest")
    stream = s3.get_object(
        Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=item["destination_version_id"]
    )["Body"]
    logs = set(args.logs.split(",")) if args.logs else None
    if args.stop_after_selected_logs and not logs:
        parser.error("--stop-after-selected-logs requires --logs")
    count = total = 0
    seen_aux: dict[str, set[tuple[str, ...]]] = {}
    seen_cameras: dict[str, set[str]] = {}
    completed_logs: set[str] = set()
    previous_log: str | None = None
    try:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                parts = Path(member.name).parts
                current_log = parts[2] if len(parts) >= 3 and parts[0] == "sensor" else None
                if current_log != previous_log:
                    if previous_log in (logs or set()):
                        completed_logs.add(previous_log)
                    if args.stop_after_selected_logs and completed_logs == logs:
                        break
                    previous_log = current_log
                relative = selected_member(member, logs)
                if relative is None:
                    continue
                if not member.isfile():
                    raise ValueError(f"required member is not a regular file: {member.name}")
                target = args.output.joinpath(*relative)
                if target.exists():
                    raise FileExistsError(f"refusing to overwrite materialized Raw: {target}")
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
                record_coverage(relative, seen_aux, seen_cameras)
            if previous_log in (logs or set()):
                completed_logs.add(previous_log)
    finally:
        stream.close()
    expected_logs = logs or set(seen_aux)
    if set(seen_aux) != expected_logs:
        raise ValueError("selected log coverage differs")
    if args.stop_after_selected_logs and completed_logs != expected_logs:
        raise ValueError("selected log tar blocks were not completed")
    for log, auxiliary in seen_aux.items():
        names = {item[-1] for item in auxiliary}
        if "annotations.feather" not in names or "city_SE3_egovehicle.feather" not in names:
            raise ValueError(f"missing annotations or ego poses for {log}")
        if not any(name.startswith("log_map_archive_") and name.endswith(".json") for name in names):
            raise ValueError(f"missing vector map for {log}")
        if seen_cameras.get(log, set()) != RING_CAMERAS:
            raise ValueError(f"incomplete ring-camera coverage for {log}")
    print(json.dumps({"archive": args.archive, "selected_files": count, "selected_bytes": total}))


if __name__ == "__main__":
    main()
