#!/usr/bin/env python3
from __future__ import annotations

import argparse
import binascii
import json
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import cv2
import numpy as np
from botocore.config import Config
from botocore.exceptions import BotoCoreError


FLOW_P99_THRESHOLD_PX = 0.5
AUDIT_WIDTH = 160
AUDIT_HEIGHT = 120
SPARSE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
FLIR_ARCHIVE_VERSION_ID = "93Fah78gnr.1_0nSz2.ckSdd3lXBW8vQ"


class PreciseS3Zip:
    def __init__(self, client, bucket: str, key: str, version_id: str, infos):
        self.client = client
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        self.infos = tuple(infos)
        self.by_name = {info.filename: info for info in self.infos}

    def infolist(self):
        return self.infos

    def _range(self, start: int, end: int) -> bytes:
        payload = None
        for attempt in range(5):
            try:
                payload = self.client.get_object(
                    Bucket=self.bucket,
                    Key=self.key,
                    VersionId=self.version_id,
                    Range=f"bytes={start}-{end}",
                )["Body"].read()
                break
            except BotoCoreError:
                if attempt == 4:
                    raise
                time.sleep(0.25 * (2 ** attempt))
        if payload is None or len(payload) != end - start + 1:
            raise ValueError(f"short FLIR ZIP range read at {start}-{end}")
        return payload

    def read(self, name: str) -> bytes:
        info = self.by_name[name]
        header = self._range(info.header_offset, info.header_offset + 29)
        values = struct.unpack("<IHHHHHIIIHH", header)
        if values[0] != 0x04034B50:
            raise ValueError(f"invalid FLIR ZIP local header: {name}")
        name_length, extra_length = values[-2:]
        start = info.header_offset + 30 + name_length + extra_length
        compressed = self._range(start, start + info.compress_size - 1)
        if info.compress_type == zipfile.ZIP_STORED:
            payload = compressed
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(compressed, -15)
        else:
            raise ValueError(
                f"unsupported FLIR ZIP compression {info.compress_type}: {name}"
            )
        if len(payload) != info.file_size:
            raise ValueError(f"FLIR ZIP size mismatch: {name}")
        if (binascii.crc32(payload) & 0xFFFFFFFF) != info.CRC:
            raise ValueError(f"FLIR ZIP CRC mismatch: {name}")
        return payload


def thumbnail(payload: bytes, decode_image, letterbox, *, thermal: bool) -> np.ndarray:
    image = letterbox(decode_image(payload, thermal=thermal))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(
        gray,
        (AUDIT_WIDTH, AUDIT_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )


def flow_p99(reference: np.ndarray, frame: np.ndarray) -> float:
    flow = cv2.calcOpticalFlowFarneback(
        reference,
        frame,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    )
    magnitude = np.hypot(flow[..., 0], flow[..., 1])
    return float(np.percentile(magnitude, 99))


def sparse_indices(frame_count: int) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                round((frame_count - 1) * fraction)
                for fraction in SPARSE_FRACTIONS
            }
        )
    )


def sparse_scan(
    archive,
    candidates,
    decode_image,
    letterbox,
    *,
    workers: int,
    start_index: int,
    label: str,
) -> tuple[dict[int, dict], dict[tuple[int, str], np.ndarray]]:
    references: dict[tuple[int, str], np.ndarray] = {}
    records = {
        index: {
            "dataset": candidate.dataset,
            "source_id": candidate.source_id,
            "frame_count": len(candidate.input_members),
            "input_max_flow_p99_px": 0.0,
            "target_max_flow_p99_px": 0.0,
            "sparse_dynamic": False,
            "full_scan_completed": False,
        }
        for index, candidate in enumerate(candidates, start=start_index)
    }

    def fetch(index: int, role: str, member: str, thermal: bool):
        return index, role, thumbnail(
            archive.read(member),
            decode_image,
            letterbox,
            thermal=thermal,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        first_futures = []
        for index, candidate in enumerate(candidates, start=start_index):
            first_futures.append(
                executor.submit(
                    fetch,
                    index,
                    "input",
                    candidate.input_members[0],
                    False,
                )
            )
            first_futures.append(
                executor.submit(
                    fetch,
                    index,
                    "target",
                    candidate.target_members[0],
                    True,
                )
            )
        for completed, future in enumerate(as_completed(first_futures), start=1):
            index, role, frame = future.result()
            references[(index, role)] = frame
            if completed % 500 == 0:
                print(f"{label} reference frames {completed}/{len(first_futures)}", flush=True)

        sparse_futures = []
        for index, candidate in enumerate(candidates, start=start_index):
            for role, members, thermal in (
                ("input", candidate.input_members, False),
                ("target", candidate.target_members, True),
            ):
                for position in sparse_indices(len(members)):
                    if position == 0:
                        continue
                    sparse_futures.append(
                        executor.submit(
                            fetch,
                            index,
                            role,
                            members[position],
                            thermal,
                        )
                    )
        for completed, future in enumerate(as_completed(sparse_futures), start=1):
            index, role, frame = future.result()
            score = flow_p99(references[(index, role)], frame)
            key = f"{role}_max_flow_p99_px"
            records[index][key] = max(records[index][key], score)
            if score > FLOW_P99_THRESHOLD_PX:
                records[index]["sparse_dynamic"] = True
            if completed % 1000 == 0:
                print(f"{label} sparse frames {completed}/{len(sparse_futures)}", flush=True)
    return records, references


def full_scan_suspects(
    archive,
    candidates,
    records,
    references,
    decode_image,
    letterbox,
    *,
    workers: int,
    start_index: int,
    label: str,
) -> None:
    def fetch(member: str, *, thermal: bool) -> np.ndarray:
        return thumbnail(
            archive.read(member),
            decode_image,
            letterbox,
            thermal=thermal,
        )

    suspects = [index for index, record in records.items() if not record["sparse_dynamic"]]
    print(f"{label} sparse suspects requiring full scan: {len(suspects)}", flush=True)
    for completed, index in enumerate(suspects, start=1):
        candidate = candidates[index - start_index]
        dynamic = False
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for role, members, thermal in (
                ("input", candidate.input_members, False),
                ("target", candidate.target_members, True),
            ):
                futures = {
                    executor.submit(
                        fetch,
                        member,
                        thermal=thermal,
                    ): position
                    for position, member in enumerate(members)
                    if position != 0
                }
                for future in as_completed(futures):
                    score = flow_p99(references[(index, role)], future.result())
                    key = f"{role}_max_flow_p99_px"
                    records[index][key] = max(records[index][key], score)
                    if score > FLOW_P99_THRESHOLD_PX:
                        dynamic = True
                if dynamic:
                    break
        records[index]["full_scan_completed"] = True
        if completed % 20 == 0 or completed == len(suspects):
            print(f"{label} full-scan suspects {completed}/{len(suspects)}", flush=True)


def scan_flir(archive, candidates, decode_image, letterbox) -> dict[int, dict]:
    records: dict[int, dict] = {}
    for index, candidate in enumerate(candidates):
        record = {
            "dataset": candidate.dataset,
            "source_id": candidate.source_id,
            "frame_count": len(candidate.input_members),
            "input_max_flow_p99_px": 0.0,
            "target_max_flow_p99_px": 0.0,
            "sparse_dynamic": False,
            "full_scan_completed": False,
        }
        references = {}
        for role, members, thermal in (
            ("input", candidate.input_members, False),
            ("target", candidate.target_members, True),
        ):
            references[role] = thumbnail(
                archive.read(members[0]),
                decode_image,
                letterbox,
                thermal=thermal,
            )
            for position in sparse_indices(len(members)):
                if position == 0:
                    continue
                frame = thumbnail(
                    archive.read(members[position]),
                    decode_image,
                    letterbox,
                    thermal=thermal,
                )
                score = flow_p99(references[role], frame)
                key = f"{role}_max_flow_p99_px"
                record[key] = max(record[key], score)
                if score > FLOW_P99_THRESHOLD_PX:
                    record["sparse_dynamic"] = True
        if not record["sparse_dynamic"]:
            for role, members, thermal in (
                ("input", candidate.input_members, False),
                ("target", candidate.target_members, True),
            ):
                for position, member in enumerate(members):
                    if position == 0:
                        continue
                    frame = thumbnail(
                        archive.read(member),
                        decode_image,
                        letterbox,
                        thermal=thermal,
                    )
                    score = flow_p99(references[role], frame)
                    key = f"{role}_max_flow_p99_px"
                    record[key] = max(record[key], score)
                if record[f"{role}_max_flow_p99_px"] > FLOW_P99_THRESHOLD_PX:
                    break
            record["full_scan_completed"] = True
        records[index] = record
        if (index + 1) % 10 == 0 or index + 1 == len(candidates):
            print(f"FLIR candidates {index + 1}/{len(candidates)}", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    sys.path.insert(0, str(args.task_root.resolve()))
    from src.pipeline import config as defaults
    from src.pipeline.pipeline import (
        decode_image,
        enumerate_flir,
        enumerate_kaist,
        letterbox,
    )
    from src.pipeline.s3_tar import S3IndexedTar
    from src.pipeline.s3_zip import reader_for_uri

    started = time.time()
    s3 = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(
            max_pool_connections=max(32, args.workers * 2),
            retries={"max_attempts": 8, "mode": "adaptive"},
        ),
    )
    flir_uri = f"s3://__OMNI_TV2V_BUCKET__/{defaults.ARCHIVES[0][1]}"
    flir_head = s3.head_object(
        Bucket="__OMNI_TV2V_BUCKET__",
        Key=defaults.ARCHIVES[0][1],
        VersionId=FLIR_ARCHIVE_VERSION_ID,
    )
    if flir_head.get("VersionId") != FLIR_ARCHIVE_VERSION_ID:
        raise RuntimeError("FLIR archive VersionId differs from the frozen audit source")
    with zipfile.ZipFile(reader_for_uri(s3, flir_uri)) as flir_directory:
        flir_archive = PreciseS3Zip(
            s3,
            "__OMNI_TV2V_BUCKET__",
            defaults.ARCHIVES[0][1],
            FLIR_ARCHIVE_VERSION_ID,
            flir_directory.infolist(),
        )
    flir_candidates = enumerate_flir(flir_archive)
    flir_records, flir_references = sparse_scan(
        flir_archive,
        flir_candidates,
        decode_image,
        letterbox,
        workers=args.workers,
        start_index=0,
        label="FLIR",
    )
    full_scan_suspects(
        flir_archive,
        flir_candidates,
        flir_records,
        flir_references,
        decode_image,
        letterbox,
        workers=args.workers,
        start_index=0,
        label="FLIR",
    )

    kaist_archive = S3IndexedTar(
        s3,
        defaults.KAIST_ARCHIVE_URI,
        defaults.KAIST_INDEX_PATH,
        expected_size=defaults.KAIST_ARCHIVE_SIZE,
        expected_version_id=defaults.KAIST_ARCHIVE_VERSION_ID,
        expected_index_sha256=defaults.KAIST_INDEX_SHA256,
    )
    kaist_candidates = enumerate_kaist(kaist_archive)
    kaist_records, references = sparse_scan(
        kaist_archive,
        kaist_candidates,
        decode_image,
        letterbox,
        workers=args.workers,
        start_index=66,
        label="KAIST",
    )
    full_scan_suspects(
        kaist_archive,
        kaist_candidates,
        kaist_records,
        references,
        decode_image,
        letterbox,
        workers=args.workers,
        start_index=66,
        label="KAIST",
    )
    records = {**flir_records, **kaist_records}
    static = [
        index
        for index, record in sorted(records.items())
        if max(
            record["input_max_flow_p99_px"],
            record["target_max_flow_p99_px"],
        )
        <= FLOW_P99_THRESHOLD_PX
    ]
    for index, record in records.items():
        record["classification"] = "static" if index in static else "dynamic"
    by_dataset = {}
    for dataset in ("FLIR_ADAS_v2", "KAIST_Multispectral_CVPR15"):
        subset = [record for record in records.values() if record["dataset"] == dataset]
        static_subset = [record for record in subset if record["classification"] == "static"]
        by_dataset[dataset] = {
            "candidate_count": len(subset),
            "static_count": len(static_subset),
            "valid_dynamic_count": len(subset) - len(static_subset),
        }
    output = {
        "schema_version": "task36-static-motion-audit/1",
        "definition": {
            "classification": (
                "static only when both visible Input and thermal Target have "
                "maximum 99th-percentile dense optical-flow magnitude <= threshold "
                "against the first frame across every source frame"
            ),
            "flow_p99_threshold_px": FLOW_P99_THRESHOLD_PX,
            "audit_frame_geometry": f"{AUDIT_WIDTH}x{AUDIT_HEIGHT}",
            "source": "frozen raw paired JPEG frames before video encoding or review redaction",
            "sparse_fast_path": list(SPARSE_FRACTIONS),
            "fail_closed_full_scan": (
                "every sparse-static candidate was scanned over every frame; "
                "a sparse-dynamic candidate has a direct above-threshold source-frame witness"
            ),
        },
        "owner_failed_reference": {
            "candidate_index": 66,
            "expected_classification": "static",
        },
        "candidate_count": len(records),
        "static_count": len(static),
        "valid_dynamic_count": len(records) - len(static),
        "by_dataset": by_dataset,
        "static_candidate_indices": static,
        "records": [
            {"candidate_index": index, **record}
            for index, record in sorted(records.items())
        ],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    if 66 not in static:
        raise RuntimeError("Owner-failed candidate 66 did not classify static")
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "candidate_count": output["candidate_count"],
                "static_count": output["static_count"],
                "valid_dynamic_count": output["valid_dynamic_count"],
                "by_dataset": output["by_dataset"],
                "elapsed_seconds": output["elapsed_seconds"],
                "output": str(args.output),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
