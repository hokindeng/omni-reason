#!/usr/bin/env python3
"""Range-read DSEC RGB members for create-only motion/privacy census."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import ssl
import struct
import threading
import time
import urllib.request
import urllib.parse
import zlib
from pathlib import Path

import cv2
import numpy as np


MOTION_MEAN_THRESHOLD = 0.05
MOTION_CHANGED_FRACTION_THRESHOLD = 0.25
EDGE_CHANGE_FRACTION_THRESHOLD = 0.50
MIN_LUMA_MEAN = 6.0
MIN_LUMA_STD = 10.0
FACE_MIN_WIDTH = 40
PLATE_MIN_WIDTH = 60


class ByteCounter:
    def __init__(self):
        self.value = 0
        self.lock = threading.Lock()

    def add(self, amount: int):
        with self.lock:
            self.value += amount


def ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile="/etc/ssl/cert.pem")


_CONNECTION_LOCAL = threading.local()


def connection_for(host: str) -> http.client.HTTPSConnection:
    connection = getattr(_CONNECTION_LOCAL, "connection", None)
    connection_host = getattr(_CONNECTION_LOCAL, "host", None)
    if connection is None or connection_host != host:
        if connection is not None:
            connection.close()
        connection = http.client.HTTPSConnection(host, timeout=240, context=ssl_context())
        _CONNECTION_LOCAL.connection = connection
        _CONNECTION_LOCAL.host = host
    return connection


def range_get(url: str, start: int, end: int, counter: ByteCounter) -> bytes:
    if start < 0 or end < start:
        raise ValueError((start, end))
    last_error = None
    for attempt in range(5):
        parsed = urllib.parse.urlsplit(url)
        try:
            connection = connection_for(parsed.netloc)
            path = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, ""))
            connection.request(
                "GET",
                path,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "tv2v-dsec-pixel-census/1.0",
                    "Connection": "keep-alive",
                },
            )
            response = connection.getresponse()
            data = response.read()
            if response.status != 206:
                raise RuntimeError(f"range response was {response.status}")
            expected = end - start + 1
            if len(data) != expected:
                raise RuntimeError(f"range length {len(data)} != {expected}")
            counter.add(len(data))
            return data
        except Exception as error:
            last_error = error
            connection = getattr(_CONNECTION_LOCAL, "connection", None)
            if connection is not None:
                connection.close()
            _CONNECTION_LOCAL.connection = None
            if attempt == 4:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"range failed after 5 attempts: {url} {start}-{end}: {last_error}")


def parse_zip64_extra(extra: bytes, uncomp: int, comp: int, offset: int):
    cursor = 0
    while cursor + 4 <= len(extra):
        field_id, field_size = struct.unpack_from("<HH", extra, cursor)
        field = extra[cursor + 4:cursor + 4 + field_size]
        cursor += 4 + field_size
        if field_id != 0x0001:
            continue
        values = []
        pos = 0
        for current in (uncomp, comp, offset):
            if current == 0xFFFFFFFF:
                if pos + 8 > len(field):
                    raise RuntimeError("truncated ZIP64 extra")
                values.append(struct.unpack_from("<Q", field, pos)[0])
                pos += 8
            else:
                values.append(current)
        return tuple(values)
    if 0xFFFFFFFF in (uncomp, comp, offset):
        raise RuntimeError("missing ZIP64 extra")
    return uncomp, comp, offset


class RemoteZip:
    def __init__(self, url: str, length: int, counter: ByteCounter):
        self.url = url
        self.length = length
        self.counter = counter
        tail_start = max(0, length - 131072)
        tail = range_get(url, tail_start, length - 1, counter)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos < 0:
            raise RuntimeError("EOCD not found")
        eocd = struct.unpack_from("<4s4H2LH", tail, eocd_pos)
        entries_total, cd_size, cd_offset = eocd[4], eocd[5], eocd[6]
        if entries_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
            locator_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
            if locator_pos < 0:
                raise RuntimeError("ZIP64 locator not found")
            _, _, zip64_offset, _ = struct.unpack_from("<4sLQL", tail, locator_pos)
            zip64 = range_get(url, zip64_offset, zip64_offset + 55, counter)
            values = struct.unpack_from("<4sQ2H2L4Q", zip64, 0)
            if values[0] != b"PK\x06\x06":
                raise RuntimeError("invalid ZIP64 EOCD")
            entries_total, cd_size, cd_offset = values[7], values[8], values[9]
        central = range_get(url, cd_offset, cd_offset + cd_size - 1, counter)
        self.entries = {}
        cursor = 0
        while cursor < len(central):
            values = struct.unpack_from("<4s6H3L5H2L", central, cursor)
            if values[0] != b"PK\x01\x02":
                raise RuntimeError(f"invalid central directory at {cursor}")
            compression, crc, comp, uncomp = values[4], values[7], values[8], values[9]
            name_len, extra_len, comment_len, offset = values[10], values[11], values[12], values[16]
            name_start = cursor + 46
            name = central[name_start:name_start + name_len].decode("utf-8")
            extra = central[name_start + name_len:name_start + name_len + extra_len]
            uncomp, comp, offset = parse_zip64_extra(extra, uncomp, comp, offset)
            self.entries[name] = {
                "compression": compression,
                "crc": crc,
                "compressed_size": comp,
                "uncompressed_size": uncomp,
                "offset": offset,
                "central_extra_length": extra_len,
            }
            cursor = name_start + name_len + extra_len + comment_len
        if len(self.entries) != entries_total:
            raise RuntimeError(f"central entry count {len(self.entries)} != {entries_total}")

    def read(self, name: str) -> bytes:
        entry = self.entries[name]
        probe_end = entry["offset"] + 30 + len(name.encode()) + entry["central_extra_length"] + entry["compressed_size"] - 1
        block = range_get(self.url, entry["offset"], probe_end, self.counter)
        header = struct.unpack_from("<4s5H3L2H", block, 0)
        if header[0] != b"PK\x03\x04":
            raise RuntimeError(f"invalid local header for {name}")
        name_len, extra_len = header[9], header[10]
        data_start = 30 + name_len + extra_len
        data_end = data_start + entry["compressed_size"]
        if data_end > len(block):
            block += range_get(
                self.url,
                entry["offset"] + len(block),
                entry["offset"] + data_end - 1,
                self.counter,
            )
        compressed = block[data_start:data_end]
        if entry["compression"] == 0:
            data = compressed
        elif entry["compression"] == 8:
            data = zlib.decompress(compressed, -15)
        else:
            raise RuntimeError(f"unsupported compression {entry['compression']}")
        if len(data) != entry["uncompressed_size"] or zlib.crc32(data) & 0xFFFFFFFF != entry["crc"]:
            raise RuntimeError(f"integrity failure for {name}")
        return data


def decode_frame(data: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("PNG decode failed")
    return cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)


def detections(gray: np.ndarray, cascade: cv2.CascadeClassifier, min_size: tuple[int, int]):
    found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=min_size)
    return [[int(v) for v in row] for row in found]


def analyze_pair(first: np.ndarray, last: np.ndarray, face, plate):
    gray_first = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    gray_last = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(gray_first, gray_last)
    mean_absdiff = float(difference.mean() / 255.0)
    changed_fraction = float((difference >= 12).mean())
    edge_first = cv2.Canny(gray_first, 60, 150) > 0
    edge_last = cv2.Canny(gray_last, 60, 150) > 0
    edge_union = np.logical_or(edge_first, edge_last)
    edge_change_fraction = float(np.logical_xor(edge_first, edge_last).sum() / max(1, edge_union.sum()))
    motion_pass = (
        mean_absdiff >= MOTION_MEAN_THRESHOLD
        and changed_fraction >= MOTION_CHANGED_FRACTION_THRESHOLD
    )
    luma_mean = min(float(gray_first.mean()), float(gray_last.mean()))
    luma_std = min(float(gray_first.std()), float(gray_last.std()))
    quality_pass = luma_mean >= MIN_LUMA_MEAN and luma_std >= MIN_LUMA_STD

    face_boxes = detections(gray_first, face, (FACE_MIN_WIDTH, FACE_MIN_WIDTH)) + detections(gray_last, face, (FACE_MIN_WIDTH, FACE_MIN_WIDTH))
    plate_boxes = detections(gray_first, plate, (PLATE_MIN_WIDTH, 15)) + detections(gray_last, plate, (PLATE_MIN_WIDTH, 15))
    privacy_pass = not face_boxes and not plate_boxes
    return {
        "motion_mean_absdiff": round(mean_absdiff, 8),
        "motion_changed_fraction": round(changed_fraction, 8),
        "edge_change_fraction": round(edge_change_fraction, 8),
        "motion_pass": bool(motion_pass),
        "min_luma_mean": round(luma_mean, 6),
        "min_luma_std": round(luma_std, 6),
        "quality_pass": bool(quality_pass),
        "face_boxes": face_boxes,
        "plate_boxes": plate_boxes,
        "privacy_pass": bool(privacy_pass),
        "privacy_screening": "opencv_haar_start_and_last_frame_at_640x480_plus_required_human_pilot_review",
    }


def sequence_pixel_census(record, windows, output_file: Path, counter: ByteCounter):
    if output_file.exists():
        return json.loads(output_file.read_text(encoding="utf-8"))
    image_object = record["objects"]["images_rectified_left"]
    archive = RemoteZip(image_object["url"], image_object["content_length"], counter)
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    plate = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")
    if face.empty() or plate.empty():
        raise RuntimeError("OpenCV privacy cascades unavailable")
    results = []
    for window in windows:
        first_name = f"{window['start_frame']:06d}.png"
        last_name = f"{window['end_frame_exclusive'] - 1:06d}.png"
        if first_name not in archive.entries or last_name not in archive.entries:
            result = {**window, "pixel_census_error": "missing_image_member", "qualified": False}
        else:
            first = decode_frame(archive.read(first_name))
            last = decode_frame(archive.read(last_name))
            metrics = analyze_pair(first, last, face, plate)
            result = {
                **window,
                **metrics,
                "first_image_member": first_name,
                "last_image_member": last_name,
                "qualified": bool(window["sync_ok"] and metrics["motion_pass"] and metrics["quality_pass"] and metrics["privacy_pass"]),
            }
        results.append(result)
    payload = {"split": record["split"], "sequence": record["sequence"], "windows": results}
    output_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", errors="strict")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--sequence")
    args = parser.parse_args()
    inventory_summary = json.loads((args.inventory_dir / "summary.json").read_text())
    sequence_records = json.loads((args.inventory_dir / "sequence_inventory.json").read_text())
    windows = [json.loads(line) for line in (args.inventory_dir / "window_sync_inventory.jsonl").read_text().splitlines()]
    windows_by_sequence = {}
    for window in windows:
        windows_by_sequence.setdefault((window["split"], window["sequence"]), []).append(window)
    if args.sequence:
        sequence_records = [record for record in sequence_records if record["sequence"] == args.sequence]
        if len(sequence_records) != 1:
            raise SystemExit(f"expected exactly one sequence named {args.sequence}; got {len(sequence_records)}")
    if args.max_sequences:
        sequence_records = sequence_records[: args.max_sequences]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "run_config.json"
    config = {
        "schema": "task420-dsec-pixel-census-config/1",
        "inventory_summary_sha256": hashlib.sha256((args.inventory_dir / "summary.json").read_bytes()).hexdigest(),
        "sequence_inventory_sha256": hashlib.sha256((args.inventory_dir / "sequence_inventory.json").read_bytes()).hexdigest(),
        "window_inventory_sha256": hashlib.sha256((args.inventory_dir / "window_sync_inventory.jsonl").read_bytes()).hexdigest(),
        "thresholds": {
            "motion_mean": MOTION_MEAN_THRESHOLD,
            "motion_changed_fraction": MOTION_CHANGED_FRACTION_THRESHOLD,
            "edge_change_fraction": EDGE_CHANGE_FRACTION_THRESHOLD,
            "min_luma_mean": MIN_LUMA_MEAN,
            "min_luma_std": MIN_LUMA_STD,
            "face_min_width": FACE_MIN_WIDTH,
            "plate_min_width": PLATE_MIN_WIDTH,
        },
        "sequence_count": len(sequence_records),
    }
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise SystemExit("create-only refusal: run config drift")
    else:
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    results_dir = args.output_dir / "sequences"
    results_dir.mkdir(exist_ok=True)
    counter = ByteCounter()
    payloads = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = []
        for record in sequence_records:
            key = (record["split"], record["sequence"])
            output_file = results_dir / f"{record['split']}__{record['sequence']}.json"
            futures.append(executor.submit(sequence_pixel_census, record, windows_by_sequence[key], output_file, counter))
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            payload = future.result()
            payloads.append(payload)
            qualified = sum(window["qualified"] for window in payload["windows"])
            print(f"pixels {index:02d}/{len(futures)} {payload['split']}/{payload['sequence']} qualified={qualified}/{len(payload['windows'])} transferred={counter.value / 1e9:.3f}GB", flush=True)
    all_windows = [window for payload in payloads for window in payload["windows"]]
    summary = {
        "schema": "task420-dsec-pixel-census/1",
        "inventory_summary": inventory_summary,
        "sequence_count": len(payloads),
        "window_count": len(all_windows),
        "sync_pass_count": sum(window["sync_ok"] for window in all_windows),
        "motion_pass_count": sum(window.get("motion_pass", False) for window in all_windows),
        "quality_pass_count": sum(window.get("quality_pass", False) for window in all_windows),
        "privacy_pass_count": sum(window.get("privacy_pass", False) for window in all_windows),
        "qualified_count": sum(window["qualified"] for window in all_windows),
        "scale_threshold": 1000,
        "scale_pass": len(payloads) == 53 and sum(window["qualified"] for window in all_windows) >= 1000,
        "range_bytes_transferred_this_invocation": counter.value,
    }
    summary_path = args.output_dir / "summary.json"
    if summary_path.exists():
        if json.loads(summary_path.read_text()) != summary:
            raise SystemExit("create-only refusal: summary already exists with different bytes")
    else:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
