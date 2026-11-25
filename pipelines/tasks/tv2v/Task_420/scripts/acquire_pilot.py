#!/usr/bin/env python3
"""Create-only acquisition of the minimum official DSEC Raw for a Pilot plan."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import ssl
import time
import urllib.request
from pathlib import Path

from census_pixels import ByteCounter, RemoteZip, range_get


def context():
    return ssl.create_default_context(cafile="/etc/ssl/cert.pem")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_segmented(url: str, destination: Path, partial: Path, expected_size: int):
    prefix_size = partial.stat().st_size if partial.exists() else 0
    if prefix_size > expected_size:
        raise RuntimeError(f"partial exceeds expected size: {partial}")
    if prefix_size < expected_size:
        segment_size = 16 * 1024 * 1024
        segments_root = destination.parent / (destination.name + ".segments")
        segments_root.mkdir(exist_ok=True)
        ranges = [
            (start, min(expected_size - 1, start + segment_size - 1))
            for start in range(prefix_size, expected_size, segment_size)
        ]
        counter = ByteCounter()

        def fetch_segment(bounds):
            start, end = bounds
            path = segments_root / f"{start:012d}-{end:012d}.part"
            expected = end - start + 1
            if path.exists():
                if path.stat().st_size != expected:
                    raise RuntimeError(f"existing segment size mismatch: {path}")
                return path
            data = range_get(url, start, end, counter)
            with path.open("xb") as handle:
                handle.write(data)
            return path

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            segment_paths = list(executor.map(fetch_segment, ranges))
        mode = "ab" if partial.exists() else "xb"
        with partial.open(mode) as handle:
            for path in segment_paths:
                with path.open("rb") as segment:
                    while True:
                        block = segment.read(8 * 1024 * 1024)
                        if not block:
                            break
                        handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
    if partial.stat().st_size != expected_size:
        raise RuntimeError(f"segmented size {partial.stat().st_size} != {expected_size}")
    os.rename(partial, destination)


def download_create_only(url: str, destination: Path, expected_size: int | None = None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_size is not None and destination.stat().st_size != expected_size:
            raise RuntimeError(f"existing size mismatch: {destination}")
        return
    partial = destination.with_suffix(destination.suffix + ".partial")
    if expected_size is not None and expected_size >= 8 * 1024 * 1024:
        download_segmented(url, destination, partial, expected_size)
        return
    for attempt in range(8):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "tv2v-dsec-pilot-acquisition/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=300, context=context()) as response:
                if offset and response.status != 206:
                    raise RuntimeError(f"resume expected 206, got {response.status}")
                mode = "ab" if offset else "xb"
                with partial.open(mode) as handle:
                    while True:
                        block = response.read(8 * 1024 * 1024)
                        if not block:
                            break
                        handle.write(block)
                    handle.flush()
                    os.fsync(handle.fileno())
            if expected_size is not None and partial.stat().st_size != expected_size:
                raise RuntimeError(f"downloaded size {partial.stat().st_size} != {expected_size}")
            os.rename(partial, destination)
            return
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(30, 2**attempt))


def acquire_sequence(sequence_record, selected_windows, raw_root: Path):
    split = sequence_record["split"]
    sequence = sequence_record["sequence"]
    sequence_root = raw_root / split / sequence
    sequence_root.mkdir(parents=True, exist_ok=True)
    manifest_path = sequence_root / "raw_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())

    events_record = sequence_record["events_left"]
    calibration_record = sequence_record["calibration"]
    events_path = sequence_root / f"{sequence}_events_left.zip"
    calibration_path = sequence_root / f"{sequence}_calibration.zip"
    timestamps_path = sequence_root / f"{sequence}_image_timestamps.txt"
    exposures_path = sequence_root / f"{sequence}_image_exposure_timestamps_left.txt"
    download_create_only(events_record["url"], events_path, events_record["content_length"])
    download_create_only(calibration_record["url"], calibration_path, calibration_record["content_length"])
    download_create_only(sequence_record["image_timestamps_url"], timestamps_path)
    download_create_only(sequence_record["image_exposure_timestamps_left_url"], exposures_path)

    required_indices = sorted({index for window in selected_windows for index in window["image_indices"]})
    images_root = sequence_root / "images_rectified_left"
    images_root.mkdir(exist_ok=True)
    counter = ByteCounter()
    image_record = sequence_record["images_rectified_left"]
    archive = RemoteZip(image_record["url"], image_record["content_length"], counter)
    def fetch_image(index):
        name = f"{index:06d}.png"
        path = images_root / name
        if not path.exists():
            data = archive.read(name)
            with path.open("xb") as handle:
                handle.write(data)
        return {"member": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        image_records = list(executor.map(fetch_image, required_indices))

    payload = {
        "schema": "task420-dsec-sequence-raw/1",
        "split": split,
        "sequence": sequence,
        "events_left": {**events_record, "local_file": events_path.name, "sha256": sha256_file(events_path)},
        "calibration": {**calibration_record, "local_file": calibration_path.name, "sha256": sha256_file(calibration_path)},
        "image_timestamps": {"url": sequence_record["image_timestamps_url"], "local_file": timestamps_path.name, "bytes": timestamps_path.stat().st_size, "sha256": sha256_file(timestamps_path)},
        "image_exposure_timestamps_left": {"url": sequence_record["image_exposure_timestamps_left_url"], "local_file": exposures_path.name, "bytes": exposures_path.stat().st_size, "sha256": sha256_file(exposures_path)},
        "images_rectified_left_archive": image_record,
        "selected_image_count": len(image_records),
        "selected_images_range_bytes": counter.value,
        "selected_images": image_records,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    selection_bytes = args.selection.read_bytes()
    selection = json.loads(selection_bytes)
    args.raw_root.mkdir(parents=True, exist_ok=True)
    run_config_path = args.raw_root / "acquisition_config.json"
    run_config = {
        "schema": "task420-dsec-acquisition-config/1",
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "source_sequence_count": selection["source_sequence_count"],
        "selected_window_count": selection["selected_count"],
    }
    if run_config_path.exists():
        if json.loads(run_config_path.read_text()) != run_config:
            raise SystemExit("create-only refusal: acquisition config drift")
    else:
        run_config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n")

    windows_by_sequence = {}
    for window in selection["windows"]:
        windows_by_sequence.setdefault((window["split"], window["sequence"]), []).append(window)
    payloads = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                acquire_sequence,
                record,
                windows_by_sequence[(record["split"], record["sequence"])],
                args.raw_root,
            )
            for record in selection["raw_sequences"]
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            payload = future.result()
            payloads.append(payload)
            print(f"acquired {index:02d}/{len(futures)} {payload['split']}/{payload['sequence']} images={payload['selected_image_count']}", flush=True)
    payloads.sort(key=lambda item: (item["split"], item["sequence"]))
    summary = {
        "schema": "task420-dsec-pilot-raw-manifest/1",
        "selection_sha256": run_config["selection_sha256"],
        "sequence_count": len(payloads),
        "selected_window_count": selection["selected_count"],
        "event_archive_bytes": sum(item["events_left"]["content_length"] for item in payloads),
        "selected_image_count": sum(item["selected_image_count"] for item in payloads),
        "selected_image_bytes": sum(sum(image["bytes"] for image in item["selected_images"]) for item in payloads),
        "sequences": payloads,
    }
    summary_path = args.raw_root / "raw_manifest.json"
    if summary_path.exists():
        if json.loads(summary_path.read_text()) != summary:
            raise SystemExit("create-only refusal: raw manifest drift")
    else:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: summary[key] for key in ("sequence_count", "selected_window_count", "event_archive_bytes", "selected_image_count", "selected_image_bytes")}, indent=2))


if __name__ == "__main__":
    main()
