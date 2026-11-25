#!/usr/bin/env python3
"""Create-only official DSEC inventory and timestamp/synchronization census."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import ssl
import statistics
import time
import urllib.request
from pathlib import Path


DOWNLOAD_PAGE = "https://dsec.ifi.uzh.ch/dsec-datasets/download/"
PROJECT_PAGE = "https://dsec.ifi.uzh.ch/"
REQUIRED_KINDS = (
    "calibration",
    "events_left",
    "image_timestamps",
    "image_exposure_timestamps_left",
    "images_rectified_left",
)
URL_RE = re.compile(
    r'https://download\.ifi\.uzh\.ch/rpg/DSEC/'
    r'(?P<split>train|test)/(?P<sequence>[^/]+)/'
    r'(?P=sequence)_(?P<kind>calibration|events_left|image_timestamps|'
    r'image_exposure_timestamps_left|images_rectified_left)\.(?P<ext>zip|txt)'
)


def ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile="/etc/ssl/cert.pem")


def request_bytes(url: str, *, method: str = "GET", timeout: int = 180):
    last_error = None
    for attempt in range(5):
        request = urllib.request.Request(url, method=method, headers={"User-Agent": "tv2v-dsec-census/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response:
                return response.read(), dict(response.headers.items()), response.status
        except Exception as error:  # transient official-host TLS/HTTP failures are retried deterministically
            last_error = error
            if attempt == 4:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"request failed after 5 attempts: {method} {url}: {last_error}")


def get_text(url: str) -> tuple[str, dict[str, str]]:
    data, headers, status = request_bytes(url)
    if status != 200:
        raise RuntimeError(f"GET {url} returned {status}")
    return data.decode("utf-8"), headers


def head(url: str) -> dict[str, object]:
    _, headers, status = request_bytes(url, method="HEAD")
    return {
        "url": url,
        "status": status,
        "content_length": int(headers.get("Content-Length", 0)),
        "accept_ranges": headers.get("Accept-Ranges", "").lower(),
        "etag": headers.get("ETag"),
        "last_modified": headers.get("Last-Modified"),
        "content_type": headers.get("Content-Type"),
    }


def parse_timestamps(text: str) -> list[int]:
    return [int(line.strip()) for line in text.splitlines() if line.strip() and not line.startswith("#")]


def parse_exposures(text: str) -> list[tuple[int, int]]:
    values = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        start, end = line.split(",")
        values.append((int(start.strip()), int(end.strip())))
    return values


def sequence_census(item: tuple[tuple[str, str], dict[str, str]]):
    (split, sequence), urls = item
    timestamps_text, timestamps_headers = get_text(urls["image_timestamps"])
    exposures_text, exposures_headers = get_text(urls["image_exposure_timestamps_left"])
    timestamps = parse_timestamps(timestamps_text)
    exposures = parse_exposures(exposures_text)
    objects = {kind: head(urls[kind]) for kind in ("calibration", "events_left", "images_rectified_left")}

    if len(timestamps) != len(exposures):
        raise RuntimeError(f"{sequence}: timestamp/exposure count mismatch")
    if len(timestamps) < 41:
        raise RuntimeError(f"{sequence}: fewer than 41 timestamps")

    deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
    exposure_durations = [end - start for start, end in exposures]
    timestamp_inside_exposure = [start <= ts <= end for ts, (start, end) in zip(timestamps, exposures)]
    object_ok = all(
        record["status"] == 200
        and record["content_length"] > 0
        and record["accept_ranges"] == "bytes"
        for record in objects.values()
    )

    windows = []
    for start_index in range(0, len(timestamps) - 40, 40):
        boundary_index = start_index + 40
        local_deltas = deltas[start_index:boundary_index]
        exposure_ok = all(timestamp_inside_exposure[start_index:boundary_index])
        cadence_ok = len(local_deltas) == 40 and all(49_000 <= delta <= 51_000 for delta in local_deltas)
        duration_us = timestamps[boundary_index] - timestamps[start_index]
        sync_ok = object_ok and exposure_ok and cadence_ok and 1_999_000 <= duration_us <= 2_001_000
        windows.append({
            "candidate_id": f"{split}/{sequence}:{start_index:06d}-{boundary_index:06d}",
            "split": split,
            "sequence": sequence,
            "start_frame": start_index,
            "end_frame_exclusive": boundary_index,
            "start_timestamp_us": timestamps[start_index],
            "end_timestamp_us": timestamps[boundary_index],
            "duration_us": duration_us,
            "cadence_min_us": min(local_deltas),
            "cadence_max_us": max(local_deltas),
            "exposure_sync_ok": exposure_ok,
            "archive_objects_ok": object_ok,
            "sync_ok": sync_ok,
            "pixel_census": None,
        })

    duration_s = (timestamps[-1] - timestamps[0]) / 1_000_000
    return {
        "split": split,
        "sequence": sequence,
        "urls": urls,
        "objects": objects,
        "timestamp_source": {
            "count": len(timestamps),
            "etag": timestamps_headers.get("ETag"),
            "last_modified": timestamps_headers.get("Last-Modified"),
            "sha256": hashlib.sha256(timestamps_text.encode()).hexdigest(),
        },
        "exposure_source": {
            "count": len(exposures),
            "etag": exposures_headers.get("ETag"),
            "last_modified": exposures_headers.get("Last-Modified"),
            "sha256": hashlib.sha256(exposures_text.encode()).hexdigest(),
        },
        "duration_s": duration_s,
        "cadence_median_us": statistics.median(deltas),
        "cadence_min_us": min(deltas),
        "cadence_max_us": max(deltas),
        "exposure_duration_median_us": statistics.median(exposure_durations),
        "timestamp_inside_exposure_count": sum(timestamp_inside_exposure),
        "event_archive_bytes_per_second": objects["events_left"]["content_length"] / duration_s,
        "nonoverlap_windows": len(windows),
        "sync_pass_windows": sum(window["sync_ok"] for window in windows),
        "windows": windows,
    }


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"create-only refusal: output exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    download_html, download_headers = get_text(DOWNLOAD_PAGE)
    project_html, project_headers = get_text(PROJECT_PAGE)
    if "CC BY-SA 4.0" not in project_html:
        raise RuntimeError("official project page no longer exposes expected CC BY-SA 4.0 marker")
    (args.output_dir / "official_download_page.html").write_text(download_html, encoding="utf-8")
    (args.output_dir / "official_project_page.html").write_text(project_html, encoding="utf-8")

    grouped: dict[tuple[str, str], dict[str, str]] = {}
    for match in URL_RE.finditer(download_html):
        key = (match.group("split"), match.group("sequence"))
        grouped.setdefault(key, {})[match.group("kind")] = match.group(0)
    malformed = {f"{split}/{sequence}": sorted(set(REQUIRED_KINDS) - set(urls)) for (split, sequence), urls in grouped.items() if set(urls) != set(REQUIRED_KINDS)}
    if len(grouped) != 53 or malformed:
        raise RuntimeError(f"expected 53 complete sequences; got {len(grouped)}; malformed={malformed}")

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(sequence_census, item) for item in sorted(grouped.items())]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            record = future.result()
            records.append(record)
            print(f"inventory {index:02d}/53 {record['split']}/{record['sequence']} windows={record['nonoverlap_windows']} sync={record['sync_pass_windows']}", flush=True)
    records.sort(key=lambda record: (record["split"], record["sequence"]))
    windows = [window for record in records for window in record.pop("windows")]

    summary = {
        "schema": "task420-dsec-census/1",
        "task_id": "Task_420",
        "task_name": "rgb_to_event_camera_motion_translation",
        "dataset": "DSEC",
        "official_project_url": PROJECT_PAGE,
        "official_download_url": DOWNLOAD_PAGE,
        "license": "CC BY-SA 4.0",
        "download_page_sha256": hashlib.sha256(download_html.encode()).hexdigest(),
        "project_page_sha256": hashlib.sha256(project_html.encode()).hexdigest(),
        "download_page_last_modified": download_headers.get("Last-Modified"),
        "project_page_last_modified": project_headers.get("Last-Modified"),
        "sequence_count": len(records),
        "train_sequence_count": sum(record["split"] == "train" for record in records),
        "test_sequence_count": sum(record["split"] == "test" for record in records),
        "timestamp_frame_count": sum(record["timestamp_source"]["count"] for record in records),
        "duration_seconds_sum": sum(record["duration_s"] for record in records),
        "nonoverlap_2s_window_count": len(windows),
        "sync_pass_window_count": sum(window["sync_ok"] for window in windows),
        "pixel_census_required_before_scale_pass": True,
        "scale_threshold": 1000,
    }
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "sequence_inventory.json", records)
    with (args.output_dir / "window_sync_inventory.jsonl").open("x", encoding="utf-8") as handle:
        for window in windows:
            handle.write(json.dumps(window, sort_keys=True) + "\n")
    with (args.output_dir / "sequence_inventory.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "sequence", "duration_s", "nonoverlap_windows", "sync_pass_windows", "event_archive_bytes_per_second"])
        writer.writeheader()
        for record in records:
            writer.writerow({key: record[key] for key in writer.fieldnames})
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
