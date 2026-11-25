#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO, RawIOBase
import json
from pathlib import Path
import re
import struct
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
import zlib

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from PIL import Image


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"
RELEASE_ID = "mendeley-germpred-v2"
ARCHIVE_RELATIVE_KEY = "mendeley/germpred-v2/upstream/GermPredDataset.zip"
ARCHIVE_BYTES = 839827765
ARCHIVE_SHA256 = "faeb16c61e10150168fc5862020b0ebf45963e80ccfab14aafaec14e85f0090e"
BASE_TIME = datetime(2000, 1, 1, tzinfo=timezone.utc)
INTERVAL_SECONDS = 1800


class S3Seekable(RawIOBase):
    def __init__(self, s3: Any, *, size: int, version_id: str):
        self.s3 = s3
        self.size = size
        self.version_id = version_id
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.position = offset
        elif whence == 1:
            self.position += offset
        elif whence == 2:
            self.position = self.size + offset
        else:
            raise ValueError("invalid whence")
        return self.position

    def read(self, count: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        end = self.size - 1 if count < 0 else min(
            self.size - 1, self.position + count - 1
        )
        response = self.s3.get_object(
            Bucket=BUCKET,
            Key=PREFIX + ARCHIVE_RELATIVE_KEY,
            Range=f"bytes={self.position}-{end}",
        )
        try:
            if response.get("VersionId") != self.version_id:
                raise ValueError("GermPred archive VersionId drift")
            data = response["Body"].read()
        finally:
            response["Body"].close()
        self.position += len(data)
        return data


def archive_member_index(s3: Any, archive_head: dict[str, Any]) -> dict[str, dict[str, Any]]:
    source = S3Seekable(
        s3,
        size=archive_head["ContentLength"],
        version_id=archive_head["VersionId"],
    )
    result = {}
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            result[info.filename] = {
                "filename": info.filename,
                "header_offset": info.header_offset,
                "compress_size": info.compress_size,
                "file_size": info.file_size,
                "crc": info.CRC,
                "compress_type": info.compress_type,
                "flag_bits": info.flag_bits,
            }
    return result


def fetch_archive_member(
    s3: Any, *, member: dict[str, Any], archive_version_id: str
) -> bytes:
    if member["flag_bits"] & 1:
        raise ValueError("encrypted GermPred ZIP member")
    start = member["header_offset"]
    end = start + 30 + 65535 + member["compress_size"] - 1
    response = s3.get_object(
        Bucket=BUCKET,
        Key=PREFIX + ARCHIVE_RELATIVE_KEY,
        Range=f"bytes={start}-{end}",
    )
    try:
        if response.get("VersionId") != archive_version_id:
            raise ValueError("GermPred archive VersionId drift")
        blob = response["Body"].read()
    finally:
        response["Body"].close()
    if len(blob) < 30 or blob[:4] != b"PK\x03\x04":
        raise ValueError("invalid GermPred ZIP local header")
    fields = struct.unpack("<4s5H3L2H", blob[:30])
    name_length, extra_length = fields[-2:]
    data_start = 30 + name_length + extra_length
    compressed = blob[data_start : data_start + member["compress_size"]]
    if len(compressed) != member["compress_size"]:
        raise ValueError("truncated GermPred ZIP member")
    if member["compress_type"] == 0:
        data = compressed
    elif member["compress_type"] == 8:
        data = zlib.decompress(compressed, -15)
    else:
        raise ValueError(f"unsupported GermPred ZIP method {member['compress_type']}")
    if len(data) != member["file_size"]:
        raise ValueError("GermPred ZIP member size mismatch")
    if binascii.crc32(data) & 0xFFFFFFFF != member["crc"]:
        raise ValueError("GermPred ZIP member CRC mismatch")
    return data


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checksum(value: str) -> str:
    return base64.b64encode(bytes.fromhex(value)).decode("ascii")


def object_record(head: dict[str, Any], relative_key: str) -> dict[str, Any]:
    return {
        "relative_key": relative_key,
        "version_id": head["VersionId"],
        "bytes": head["ContentLength"],
        "sha256": head["Metadata"]["sha256"],
    }


def exact_head(s3: Any, relative_key: str, expected_sha256: str, expected_bytes: int) -> dict[str, Any] | None:
    try:
        head = s3.head_object(
            Bucket=BUCKET, Key=PREFIX + relative_key, ChecksumMode="ENABLED"
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    if (
        head["ContentLength"] != expected_bytes
        or head.get("Metadata", {}).get("sha256") != expected_sha256
        or head.get("ChecksumSHA256") != checksum(expected_sha256)
        or not head.get("VersionId")
    ):
        raise ValueError(f"existing Raw object differs: {relative_key}")
    return head


def upload_bytes(
    s3: Any,
    *,
    relative_key: str,
    data: bytes,
    content_type: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    digest = sha256_bytes(data)
    expected_metadata = {**metadata, "sha256": digest}
    head = exact_head(s3, relative_key, digest, len(data))
    if head is not None:
        if head.get("Metadata") != expected_metadata:
            raise ValueError(f"existing Raw metadata differs: {relative_key}")
        return object_record(head, relative_key)
    encoded = checksum(digest)
    response = s3.put_object(
        Bucket=BUCKET,
        Key=PREFIX + relative_key,
        Body=data,
        ContentLength=len(data),
        ContentType=content_type,
        ChecksumAlgorithm="SHA256",
        ChecksumSHA256=encoded,
        Metadata=expected_metadata,
    )
    if response.get("ChecksumSHA256") != encoded or not response.get("VersionId"):
        raise ValueError(f"Raw upload response is incomplete: {relative_key}")
    return {
        "relative_key": relative_key,
        "version_id": response["VersionId"],
        "bytes": len(data),
        "sha256": digest,
    }


def quality(image: Image.Image) -> dict[str, Any]:
    rgb = image.convert("RGB")
    scale = min(128 / rgb.width, 72 / rgb.height)
    width = max(1, round(rgb.width * scale))
    height = max(1, round(rgb.height * scale))
    resized = rgb.resize((width, height), Image.Resampling.BOX).convert("L")
    canvas = Image.new("L", (128, 72), 0)
    canvas.paste(resized, ((128 - width) // 2, (72 - height) // 2))
    pixels = canvas.tobytes()
    count = len(pixels)
    return {
        "decoded_pixel_sha256": sha256_bytes(pixels),
        "mean_luma": round(sum(pixels) / count, 6),
        "black_fraction": round(sum(value <= 16 for value in pixels) / count, 8),
        "white_fraction": round(sum(value >= 250 for value in pixels) / count, 8),
    }


def parse_annotation(data: bytes) -> dict[str, Any]:
    root = ET.fromstring(data)
    objects = []
    for item in root.findall("object"):
        box = item.find("bndbox")
        if box is None:
            raise ValueError("annotation object lacks bndbox")
        objects.append(
            {
                "label": item.findtext("name"),
                "box": [
                    int(float(box.findtext(key, "0")))
                    for key in ("xmin", "ymin", "xmax", "ymax")
                ],
            }
        )
    return {
        "width": int(root.findtext("size/width", "0")),
        "height": int(root.findtext("size/height", "0")),
        "objects": objects,
    }


def find_path(root: Path, sequence: str, ordinal: int, suffix: str) -> Path:
    pattern = f"{sequence}_img{ordinal:03d}.{suffix}"
    matches = list(root.rglob(pattern))
    if len(matches) != 1:
        raise ValueError(f"selected staging member differs: {pattern} matches={len(matches)}")
    return matches[0]


def ingest_member(
    s3: Any,
    root: Path | None,
    archive_members: dict[str, dict[str, Any]],
    archive_version_id: str,
    sequence: str,
    ordinal: int,
    expected_frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    annotation_member = expected_frame["member"].replace("/img/", "/true_ann/").replace(".jpg", ".xml")
    if root is not None:
        image_path = root / expected_frame["member"]
        annotation_path = root / annotation_member
        if not image_path.is_file() or not annotation_path.is_file():
            raise ValueError(
                f"selected staging member is missing: {sequence} {ordinal}"
            )
        image_data = image_path.read_bytes()
        annotation_data = annotation_path.read_bytes()
    else:
        try:
            image_info = archive_members[expected_frame["member"]]
            annotation_info = archive_members[annotation_member]
        except KeyError as error:
            raise ValueError(f"selected GermPred archive member is missing: {error}") from error
        image_data = fetch_archive_member(
            s3, member=image_info, archive_version_id=archive_version_id
        )
        annotation_data = fetch_archive_member(
            s3, member=annotation_info, archive_version_id=archive_version_id
        )
    if (
        len(image_data) != expected_frame["bytes"]
        or sha256_bytes(image_data) != expected_frame["sha256"]
    ):
        raise ValueError(f"selected source frame identity differs: {sequence} {ordinal}")
    opened = Image.open(BytesIO(image_data)).convert("RGB")
    opened.load()
    if (
        (opened.width, opened.height) != (624, 624)
        or sha256_bytes(opened.tobytes()) != expected_frame["decoded_pixel_sha256"]
    ):
        raise ValueError(f"selected source frame decode differs: {sequence} {ordinal}")
    parsed = parse_annotation(annotation_data)
    if parsed["width"] != 624 or parsed["height"] != 624 or len(parsed["objects"]) != 10:
        raise ValueError(f"selected annotation differs: {sequence} {ordinal}")
    image_relative = (
        f"mendeley/germpred-v2/frames/PennisetumGlaucum/{sequence}/"
        f"{sequence}_img{ordinal:03d}.jpg"
    )
    annotation_relative = (
        f"mendeley/germpred-v2/annotations/PennisetumGlaucum/{sequence}/"
        f"{sequence}_img{ordinal:03d}.xml"
    )
    image_object = upload_bytes(
        s3,
        relative_key=image_relative,
        data=image_data,
        content_type="image/jpeg",
        metadata={
            "archive-sha256": ARCHIVE_SHA256,
            "archive-member": expected_frame["member"],
            "sequence-id": sequence,
            "capture-ordinal": str(ordinal),
        },
    )
    annotation_object = upload_bytes(
        s3,
        relative_key=annotation_relative,
        data=annotation_data,
        content_type="application/xml",
        metadata={
            "archive-sha256": ARCHIVE_SHA256,
            "archive-member": annotation_member,
            "sequence-id": sequence,
            "capture-ordinal": str(ordinal),
        },
    )
    timestamp = BASE_TIME + timedelta(seconds=(ordinal - 1) * INTERVAL_SECONDS)
    frame_record = {
        "release_id": RELEASE_ID,
        "sequence_id": sequence,
        "camera_region": f"{sequence}:full-petri-dish",
        "archive_member": expected_frame["member"],
        "capture_order": ordinal - 1,
        "capture_timestamp": timestamp.isoformat(),
        "quality_method": "pillow-box-gray-still-v1",
        "width": 624,
        "height": 624,
        "quality": quality(opened),
        **image_object,
    }
    annotation_record = {
        "capture_order": ordinal - 1,
        "archive_member": annotation_member,
        "parsed": parsed,
        **annotation_object,
    }
    return frame_record, annotation_record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    capacity_data = args.capacity.read_bytes()
    capacity = json.loads(capacity_data)
    if (
        capacity.get("schema") != "task37-germpred-pearl-millet-capacity-audit/5"
        or capacity.get("status") != "PASS"
        or capacity.get("selected_sequence_count") != 65
        or capacity.get("selected_raw_frame_count")
        != capacity.get("selected_sequence_count") * 48
        or capacity.get("archive")
        != {"path": "GermPredDataset.zip", "bytes": ARCHIVE_BYTES, "sha256": ARCHIVE_SHA256}
    ):
        raise ValueError("GermPred capacity artifact is incomplete or drifted")
    session = boto3.Session()
    s3 = session.client(
        "s3",
        region_name="us-east-2",
        config=Config(
            max_pool_connections=args.workers + 4,
            retries={"mode": "standard", "max_attempts": 10},
        ),
    )
    archive_head = exact_head(s3, ARCHIVE_RELATIVE_KEY, ARCHIVE_SHA256, ARCHIVE_BYTES)
    if archive_head is None:
        raise ValueError("versioned GermPred archive is not present in Raw")
    archive_members = archive_member_index(s3, archive_head)
    capacity_object = upload_bytes(
        s3,
        relative_key="mendeley/germpred-v2/records/germpred-capacity-audit-v6.json",
        data=capacity_data,
        content_type="application/json",
        metadata={"archive-sha256": ARCHIVE_SHA256},
    )
    source_record_value = {
        "schema": "task37-germpred-source-record/1",
        "dataset": "GermPred: A dataset for germination prediction",
        "official_url": "https://data.mendeley.com/datasets/4wkt6thgp6/2",
        "doi": "10.17632/4wkt6thgp6.2",
        "version": 2,
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "camera": "fixed Raspberry Pi camera",
        "capture_interval_seconds": INTERVAL_SECONDS,
        "recorded_duration": "approximately two days",
        "recorded_condition": "water-sprayed petri-dish germination conditions",
        "selected_species": "pearl millet (Pennisetum glaucum)",
        "archive": object_record(archive_head, ARCHIVE_RELATIVE_KEY),
        "capacity_audit": capacity_object,
    }
    source_record_data = (json.dumps(source_record_value, indent=2, sort_keys=True) + "\n").encode()
    source_record = upload_bytes(
        s3,
        relative_key="mendeley/germpred-v2/records/source-record-v6.json",
        data=source_record_data,
        content_type="application/json",
        metadata={"archive-sha256": ARCHIVE_SHA256},
    )
    evidence_by_sequence = capacity["selected_frame_evidence"]
    selected_rows = {
        row["sequence_id"]: row
        for row in capacity["rows"]
        if row["status"] == "PASS"
    }
    futures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for sequence in capacity["selected_sequence_ids"]:
            frame_by_ordinal = {
                row["ordinal"]: row for row in evidence_by_sequence[sequence]["frames"]
            }
            selected_ordinals = sorted(frame_by_ordinal)
            if (
                len(selected_ordinals) != 48
                or selected_ordinals[-24:] != list(range(74, 98))
                or selected_ordinals[:24]
                != list(range(selected_ordinals[0], selected_ordinals[0] + 24))
            ):
                raise ValueError(f"invalid visible-sprout selection: {sequence}")
            for ordinal in selected_ordinals:
                future = executor.submit(
                    ingest_member,
                    s3,
                    args.root,
                    archive_members,
                    archive_head["VersionId"],
                    sequence,
                    ordinal,
                    frame_by_ordinal[ordinal],
                )
                futures[future] = (sequence, ordinal)
        results: dict[str, dict[int, tuple[dict[str, Any], dict[str, Any]]]] = {
            sequence: {} for sequence in capacity["selected_sequence_ids"]
        }
        for done, future in enumerate(as_completed(futures), 1):
            sequence, ordinal = futures[future]
            results[sequence][ordinal] = future.result()
            if done % 100 == 0 or done == len(futures):
                print(f"uploaded={done}/{len(futures)}", flush=True)

    releases = []
    all_frame_hashes = set()
    all_decoded_hashes = set()
    for sequence in capacity["selected_sequence_ids"]:
        ordered = [
            results[sequence][ordinal]
            for ordinal in sorted(results[sequence])
        ]
        frames = [item[0] for item in ordered]
        annotations = [item[1] for item in ordered]
        for frame in frames:
            if frame["sha256"] in all_frame_hashes or frame["quality"]["decoded_pixel_sha256"] in all_decoded_hashes:
                raise ValueError("cross-sequence selected frame identity collision")
            all_frame_hashes.add(frame["sha256"])
            all_decoded_hashes.add(frame["quality"]["decoded_pixel_sha256"])
        releases.append(
            {
                "sequence_id": sequence,
                "selected_frame_count": len(frames),
                "frames": frames,
                "annotations": annotations,
                "capacity_evidence": selected_rows[sequence],
            }
        )
    report = {
        "schema": "task37-germpred-selected-frame-ingest/2",
        "status": "PASS",
        "release_id": RELEASE_ID,
        "archive": object_record(archive_head, ARCHIVE_RELATIVE_KEY),
        "capacity_audit": capacity_object,
        "source_record": source_record,
        "selected_sequence_count": len(releases),
        "selected_frame_count": sum(row["selected_frame_count"] for row in releases),
        "globally_unique_jpeg_sha256_count": len(all_frame_hashes),
        "globally_unique_decoded_pixel_sha256_count": len(all_decoded_hashes),
        "sequences": releases,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "selected_sequence_count", "selected_frame_count",
        "globally_unique_jpeg_sha256_count", "globally_unique_decoded_pixel_sha256_count"
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
