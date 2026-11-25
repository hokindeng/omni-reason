#!/usr/bin/env python3
"""Create-only, resumable acquisition for Task 420 Pilot or Full selections."""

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


CHUNK_SIZE = 16 * 1024 * 1024


def context():
    return ssl.create_default_context(cafile="/etc/ssl/cert.pem")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_create_only(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def download_segmented(url: str, destination: Path, partial: Path, expected_size: int):
    """Append verified HTTP ranges directly to one partial file.

    This avoids the old acquisition path's `.segments` directory, which retained
    a second full copy of every large event archive.
    """
    prefix_size = partial.stat().st_size if partial.exists() else 0
    if prefix_size > expected_size:
        raise RuntimeError(f"partial exceeds expected size: {partial}")
    if prefix_size < expected_size:
        mode = "ab" if partial.exists() else "xb"
        counter = ByteCounter()
        with partial.open(mode) as handle:
            for start in range(prefix_size, expected_size, CHUNK_SIZE):
                end = min(expected_size - 1, start + CHUNK_SIZE - 1)
                data = range_get(url, start, end, counter)
                if len(data) != end - start + 1:
                    raise RuntimeError(f"range length mismatch: {start}-{end}")
                handle.write(data)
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
        headers = {"User-Agent": "tv2v-dsec-acquisition/2.0"}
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


def expected_image_members(selected_windows: list[dict]) -> list[str]:
    indices = set()
    for window in selected_windows:
        indices.update(window.get(
            "image_indices",
            range(window["start_frame"], window["end_frame_exclusive"]),
        ))
    return [
        f"{index:06d}.png"
        for index in sorted(indices)
    ]


def validate_existing_sequence_manifest(
    payload: dict,
    *,
    split: str,
    sequence: str,
    selected_windows: list[dict],
    sequence_root: Path,
) -> dict:
    if (payload.get("split"), payload.get("sequence")) != (split, sequence):
        raise RuntimeError(f"existing sequence manifest identity drift: {split}/{sequence}")
    expected = expected_image_members(selected_windows)
    observed = [record["member"] for record in payload.get("selected_images", [])]
    if observed != expected:
        raise RuntimeError(f"existing sequence manifest selection drift: {split}/{sequence}")
    for record in payload["selected_images"]:
        path = sequence_root / "images_rectified_left" / record["member"]
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"existing selected image missing or size drift: {path}")
    for field in ("events_left", "calibration", "image_timestamps", "image_exposure_timestamps_left"):
        record = payload[field]
        path = sequence_root / record["local_file"]
        if not path.is_file():
            raise RuntimeError(f"existing Raw object missing: {path}")
        expected_size = record.get("content_length", record.get("bytes"))
        if expected_size is not None and path.stat().st_size != expected_size:
            raise RuntimeError(f"existing Raw object size drift: {path}")
    return payload


def acquire_sequence(
    sequence_record: dict,
    selected_windows: list[dict],
    raw_root: Path,
) -> dict:
    split = sequence_record["split"]
    sequence = sequence_record["sequence"]
    sequence_root = raw_root / split / sequence
    sequence_root.mkdir(parents=True, exist_ok=True)
    manifest_path = sequence_root / "raw_manifest.json"
    if manifest_path.exists():
        return validate_existing_sequence_manifest(
            json.loads(manifest_path.read_text()),
            split=split,
            sequence=sequence,
            selected_windows=selected_windows,
            sequence_root=sequence_root,
        )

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

    required_members = expected_image_members(selected_windows)
    images_root = sequence_root / "images_rectified_left"
    images_root.mkdir(exist_ok=True)
    counter = ByteCounter()
    image_record = sequence_record["images_rectified_left"]
    archive = RemoteZip(image_record["url"], image_record["content_length"], counter)

    def fetch_image(name: str) -> dict:
        path = images_root / name
        if not path.exists():
            data = archive.read(name)
            with path.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        return {"member": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        image_records = list(executor.map(fetch_image, required_members))

    payload = {
        "schema": "task420-dsec-sequence-raw/2",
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
    write_json_create_only(manifest_path, payload)
    return payload


def build_acquisition_plan(selection: dict, selection_sha256: str) -> dict:
    windows_by_sequence = {}
    for window in selection["windows"]:
        windows_by_sequence.setdefault((window["split"], window["sequence"]), []).append(window)
    declared = {
        (record["split"], record["sequence"]): record
        for record in selection["raw_sequences"]
    }
    if len(declared) != len(selection["raw_sequences"]) or set(declared) != set(windows_by_sequence):
        raise ValueError("Raw sequence records do not exactly cover selected windows")
    records = []
    for key in sorted(declared):
        record = declared[key]
        members = expected_image_members(windows_by_sequence[key])
        records.append({
            "split": key[0],
            "sequence": key[1],
            "selected_window_count": len(windows_by_sequence[key]),
            "selected_image_count": len(members),
            "first_selected_image": members[0],
            "last_selected_image": members[-1],
            "events_left_bytes": record["events_left"]["content_length"],
            "images_rectified_left_archive_bytes": record["images_rectified_left"]["content_length"],
        })
    return {
        "schema": "task420-dsec-acquisition-plan/1",
        "selection_sha256": selection_sha256,
        "source_sequence_count": len(records),
        "selected_window_count": selection["selected_count"],
        "selected_image_count": sum(record["selected_image_count"] for record in records),
        "event_archive_bytes": sum(record["events_left_bytes"] for record in records),
        "complete_rgb_archive_bytes_not_downloaded": sum(
            record["images_rectified_left_archive_bytes"] for record in records
        ),
        "rgb_acquisition": "exact_selected_members_via_http_range",
        "large_archive_resume": "single_partial_direct_chunk_append_no_shadow_segment_copy",
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--plan-output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    selection_bytes = args.selection.read_bytes()
    selection = json.loads(selection_bytes)
    if selection["selected_count"] != len(selection["windows"]):
        raise SystemExit("selection count does not match windows")
    if selection["source_sequence_count"] != len(selection["raw_sequences"]):
        raise SystemExit("selection sequence count does not match Raw records")

    selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
    if args.plan_only:
        if args.raw_root is not None:
            raise SystemExit("--plan-only does not accept --raw-root")
        if args.plan_output is None:
            raise SystemExit("--plan-only requires --plan-output")
        if args.plan_output.exists():
            raise SystemExit(f"create-only refusal: plan output exists: {args.plan_output}")
        plan = build_acquisition_plan(selection, selection_sha256)
        write_json_create_only(args.plan_output, plan)
        print(json.dumps({
            key: plan[key]
            for key in (
                "source_sequence_count", "selected_window_count", "selected_image_count",
                "event_archive_bytes", "complete_rgb_archive_bytes_not_downloaded",
            )
        }, indent=2))
        return
    if args.raw_root is None:
        raise SystemExit("acquisition requires --raw-root")
    if args.plan_output is not None:
        raise SystemExit("--plan-output is only valid with --plan-only")

    args.raw_root.mkdir(parents=True, exist_ok=True)
    run_config_path = args.raw_root / "acquisition_config.json"
    run_config = {
        "schema": "task420-dsec-acquisition-config/2",
        "selection_sha256": selection_sha256,
        "source_sequence_count": selection["source_sequence_count"],
        "selected_window_count": selection["selected_count"],
    }
    if run_config_path.exists():
        if json.loads(run_config_path.read_text()) != run_config:
            raise SystemExit("create-only refusal: acquisition config drift")
    else:
        write_json_create_only(run_config_path, run_config)

    windows_by_sequence = {}
    for window in selection["windows"]:
        windows_by_sequence.setdefault((window["split"], window["sequence"]), []).append(window)
    declared_keys = {(record["split"], record["sequence"]) for record in selection["raw_sequences"]}
    if declared_keys != set(windows_by_sequence):
        raise SystemExit("Raw sequence records do not exactly cover selected windows")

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
            print(
                f"acquired {index:02d}/{len(futures)} {payload['split']}/{payload['sequence']} "
                f"images={payload['selected_image_count']}",
                flush=True,
            )
    payloads.sort(key=lambda item: (item["split"], item["sequence"]))
    summary = {
        "schema": "task420-dsec-raw-manifest/2",
        "selection_sha256": selection_sha256,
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
        write_json_create_only(summary_path, summary)
    print(json.dumps({
        key: summary[key]
        for key in (
            "sequence_count", "selected_window_count", "event_archive_bytes",
            "selected_image_count", "selected_image_bytes",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
