#!/usr/bin/env python3
"""Stream verified Task 255 Raw S3 archives into a local nuScenes data root."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import urlparse

TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVENTORY = TASK_ROOT / "config/2026-08-12_raw_archives.json"
EXPECTED_BUCKET_OWNER = "__OMNI_AWS_ACCOUNT__"
METADATA_SELECTION_CONTRACT = "task255-metadata-selection/2"


class HashingReader:
    def __init__(self, body: BinaryIO) -> None:
        self.body = body
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        payload = self.body.read(size)
        self.digest.update(payload)
        self.bytes_read += len(payload)
        return payload


def wanted(
    name: str, mode: str, selected_camera_members: set[str] | None = None
) -> bool:
    if mode == "metadata":
        return name.startswith(("v1.0-trainval/", "maps/")) or name in {
            "LICENSE",
            ".v1.0-trainval_meta.txt",
        }
    if mode == "camera_front":
        camera_member = name.startswith("samples/CAM_FRONT/") or name.startswith(
            "sweeps/CAM_FRONT/"
        )
        return camera_member and (
            selected_camera_members is None or name in selected_camera_members
        )
    raise ValueError(f"unsupported materialization mode: {mode}")


def safe_destination(dataroot: Path, member_name: str) -> Path:
    relative = PurePosixPath(member_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe archive member path")
    return dataroot.joinpath(*relative.parts)


def extract_archive(
    s3,
    inventory: dict,
    archive: dict,
    dataroot: Path,
    selected_camera_members: set[str] | None = None,
    archive_body: BinaryIO | None = None,
    transfer_mode: str = "direct-s3-version",
) -> dict:
    key = inventory["base_key"] + archive["name"]
    if archive_body is None:
        head = s3.head_object(
            Bucket=inventory["bucket"],
            Key=key,
            VersionId=archive["version_id"],
            ExpectedBucketOwner=EXPECTED_BUCKET_OWNER,
        )
        if head["ContentLength"] != archive["bytes"]:
            raise ValueError(f"Raw byte count changed: {archive['name']}")
        if head.get("ServerSideEncryption") != "AES256":
            raise ValueError(f"Raw encryption changed: {archive['name']}")
        response = s3.get_object(
            Bucket=inventory["bucket"],
            Key=key,
            VersionId=archive["version_id"],
            ExpectedBucketOwner=EXPECTED_BUCKET_OWNER,
        )
        archive_body = response["Body"]
    reader = HashingReader(archive_body)
    file_count = extracted_bytes = 0
    extracted_manifest = hashlib.sha256()
    extracted_names: set[str] = set()
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as source:
            for member in source:
                if not member.isfile() or not wanted(
                    member.name, archive["mode"], selected_camera_members
                ):
                    continue
                destination = safe_destination(dataroot, member.name)
                payload = source.extractfile(member)
                if payload is None:
                    raise ValueError(f"archive member has no payload: {member.name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                member_digest = hashlib.sha256()
                written = 0
                existing_digest = None
                partial = destination.with_name(f".{destination.name}.task255-partial")
                if destination.exists():
                    if not destination.is_file() or destination.stat().st_size != member.size:
                        raise FileExistsError(
                            f"existing archive member differs in size: {member.name}"
                        )
                    existing_digest = hashlib.sha256()
                    with destination.open("rb") as existing:
                        for block in iter(
                            lambda: existing.read(8 * 1024 * 1024), b""
                        ):
                            existing_digest.update(block)
                    output = None
                else:
                    if partial.exists():
                        if not partial.is_file():
                            raise FileExistsError(
                                f"partial extraction path is not a file: {member.name}"
                            )
                        partial.unlink()
                    output = partial.open("xb")
                try:
                    for block in iter(lambda: payload.read(8 * 1024 * 1024), b""):
                        if output is not None:
                            output.write(block)
                        member_digest.update(block)
                        written += len(block)
                finally:
                    if output is not None:
                        output.close()
                if written != member.size:
                    raise ValueError(f"extracted size mismatch: {member.name}")
                if (
                    existing_digest is not None
                    and existing_digest.hexdigest() != member_digest.hexdigest()
                ):
                    raise FileExistsError(
                        f"existing archive member differs in content: {member.name}"
                    )
                if existing_digest is None:
                    partial.replace(destination)
                extracted_manifest.update(
                    (
                        member.name
                        + "\0"
                        + str(written)
                        + "\0"
                        + member_digest.hexdigest()
                        + "\n"
                    ).encode("utf-8")
                )
                file_count += 1
                extracted_bytes += written
                extracted_names.add(member.name)
        for _ in iter(lambda: reader.read(8 * 1024 * 1024), b""):
            pass
    finally:
        archive_body.close()
    if reader.bytes_read != archive["bytes"]:
        raise ValueError(f"streamed byte count mismatch: {archive['name']}")
    if reader.digest.hexdigest() != archive["sha256"]:
        raise ValueError(f"streamed SHA-256 mismatch: {archive['name']}")
    if (
        archive["mode"] == "camera_front"
        and selected_camera_members is not None
        and extracted_names != selected_camera_members
    ):
        missing = sorted(selected_camera_members - extracted_names)
        raise ValueError(
            f"camera member selection was not fully present in {archive['name']}: "
            f"{missing[:3]}"
        )
    return {
        "source_file": archive["name"],
        "source_key": key,
        "source_version_id": archive["version_id"],
        "source_bytes": reader.bytes_read,
        "source_sha256": reader.digest.hexdigest(),
        "transfer_mode": transfer_mode,
        "mode": archive["mode"],
        "selection_contract": (
            METADATA_SELECTION_CONTRACT
            if archive["mode"] == "metadata"
            else "task255-camera-front-selection/1"
        ),
        "extracted_files": file_count,
        "extracted_bytes": extracted_bytes,
        "ordered_extracted_manifest_sha256": extracted_manifest.hexdigest(),
        "selected_camera_member_count": (
            len(selected_camera_members)
            if archive["mode"] == "camera_front"
            and selected_camera_members is not None
            else None
        ),
        "selected_camera_members_sha256": (
            hashlib.sha256(
                "".join(f"{name}\n" for name in sorted(selected_camera_members)).encode(
                    "utf-8"
                )
            ).hexdigest()
            if archive["mode"] == "camera_front"
            and selected_camera_members is not None
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, default=Path("/data/nuscenes"))
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--profile")
    parser.add_argument(
        "--archive",
        action="append",
        help="materialize only this archive basename; repeat for more than one",
    )
    parser.add_argument(
        "--camera-member-list",
        type=str,
        help=(
            "extract exactly these newline-delimited CAM_FRONT archive member paths; "
            "use '-' for stdin"
        ),
    )
    parser.add_argument(
        "--camera-members-json",
        help="JSON array alternative to --camera-member-list for archive stdin",
    )
    parser.add_argument(
        "--archive-stdin",
        action="store_true",
        help="read the one selected frozen archive from stdin and verify its full digest",
    )
    parser.add_argument(
        "--archive-url-stdin",
        action="store_true",
        help=(
            "read one HTTPS S3 URL from stdin, stream it without persisting the URL, "
            "and verify the full frozen archive digest"
        ),
    )
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if inventory.get("schema") != "task255-raw-archive-inventory/1":
        raise ValueError("unsupported Raw archive inventory schema")
    archives = inventory["archives"]
    if args.archive:
        requested = set(args.archive)
        archives = [archive for archive in archives if archive["name"] in requested]
        if {archive["name"] for archive in archives} != requested:
            raise ValueError("requested archive is absent from the frozen inventory")
    if not archives:
        raise ValueError("no archives selected")
    if args.camera_member_list and args.camera_members_json:
        parser.error("--camera-member-list and --camera-members-json are mutually exclusive")
    selected_camera_members = None
    if args.camera_members_json:
        raw_members = json.loads(args.camera_members_json)
        if not isinstance(raw_members, list) or any(
            not isinstance(member, str) for member in raw_members
        ):
            raise ValueError("--camera-members-json must be a JSON string array")
        lines = raw_members
    elif args.camera_member_list:
        lines = (
            sys.stdin.read().splitlines()
            if args.camera_member_list == "-"
            else Path(args.camera_member_list).read_text(encoding="utf-8").splitlines()
        )
    else:
        lines = None
    if lines is not None:
        selected_camera_members = {
            line.strip().removeprefix("./")
            for line in lines
            if line.strip()
        }
        if not selected_camera_members or any(
            not wanted(name, "camera_front") for name in selected_camera_members
        ):
            raise ValueError("camera member list is empty or contains a non-CAM_FRONT path")
        if sum(archive["mode"] == "camera_front" for archive in archives) != 1:
            raise ValueError(
                "--camera-member-list requires exactly one selected Camera archive"
            )
    if args.archive_stdin and args.archive_url_stdin:
        parser.error("--archive-stdin and --archive-url-stdin are mutually exclusive")
    external_stream = args.archive_stdin or args.archive_url_stdin
    if external_stream:
        if len(archives) != 1:
            parser.error("external archive streaming requires exactly one selected archive")
        if args.camera_member_list == "-":
            parser.error("archive bytes and camera member list cannot both use stdin")
    args.dataroot.mkdir(parents=True, exist_ok=True)
    marker_root = args.dataroot / ".task255_materialization"
    marker_root.mkdir(exist_ok=True)
    s3 = None
    if not external_stream:
        import boto3

        session = boto3.Session(profile_name=args.profile, region_name=inventory["region"])
        if session.client("sts").get_caller_identity()["Account"] != EXPECTED_BUCKET_OWNER:
            raise ValueError("unexpected AWS account")
        s3 = session.client("s3", region_name=inventory["region"])
    results = []
    for archive in archives:
        marker = marker_root / f"{archive['name']}.json"
        if marker.exists():
            previous = json.loads(marker.read_text(encoding="utf-8"))
            if previous.get("source_sha256") != archive["sha256"]:
                raise ValueError(f"existing marker identity mismatch: {archive['name']}")
            expected_selection_digest = (
                hashlib.sha256(
                    "".join(
                        f"{name}\n" for name in sorted(selected_camera_members or set())
                    ).encode("utf-8")
                ).hexdigest()
                if selected_camera_members is not None
                else None
            )
            if (
                previous.get("selected_camera_members_sha256")
                != expected_selection_digest
            ):
                raise ValueError(
                    f"existing marker selection mismatch: {archive['name']}"
                )
            metadata_selection_is_current = (
                archive["mode"] != "metadata"
                or previous.get("selection_contract") == METADATA_SELECTION_CONTRACT
            )
            if metadata_selection_is_current:
                results.append({"status": "skipped", **previous})
                continue
        archive_body = None
        transfer_mode = "direct-s3-version"
        if args.archive_stdin:
            archive_body = sys.stdin.buffer
            transfer_mode = "external-stdin"
        elif args.archive_url_stdin:
            url = sys.stdin.readline().strip()
            parsed = urlparse(url)
            if (
                parsed.scheme != "https"
                or parsed.hostname is None
                or not parsed.hostname.endswith(".amazonaws.com")
            ):
                raise ValueError("archive URL must be an HTTPS amazonaws.com URL")
            archive_body = urllib.request.urlopen(url, timeout=60)
            transfer_mode = "presigned-url-stdin"
        result = extract_archive(
            s3,
            inventory,
            archive,
            args.dataroot,
            selected_camera_members,
            archive_body,
            transfer_mode,
        )
        marker.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        results.append({"status": "written", **result})
        print(json.dumps(results[-1], sort_keys=True), flush=True)
    print(
        json.dumps(
            {
                "schema": "task255-materialization-result/1",
                "dataroot": str(args.dataroot),
                "results": results,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
