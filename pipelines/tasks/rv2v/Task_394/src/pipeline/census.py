from __future__ import annotations

import concurrent.futures
import hashlib
import html
import json
import re
import urllib.request
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from .config import (
    ADAPTER_ID,
    EXPECTED_ARCHIVE_BYTES,
    EXPECTED_CANDIDATE_COUNT,
    EXPECTED_DISPARITY_FRAME_COUNT,
    EXPECTED_REMAINDER_FRAME_COUNT,
    EXPECTED_SEQUENCE_COUNT,
    FPS,
    FRAME_COUNT,
    HEIGHT,
    MAX_DISPARITY_SOURCE_PIXELS,
    PIPELINE_VERSION,
    REFERENCE_PATH,
    SOURCE_DATASET,
    SOURCE_ID,
    SOURCE_LICENSE,
    SOURCE_LICENSE_URL,
    SOURCE_PAGE,
    SOURCE_SPLIT,
    TASK_FULL_ID,
    TASK_ID,
    TASK_NAME,
    TEST_FAMILIES,
    VALIDATION_FAMILIES,
    WIDTH,
)

ARCHIVE_KINDS = (
    "disparity_image",
    "images_rectified_left",
    "images_rectified_right",
)
REQUIRED_KINDS = frozenset((*ARCHIVE_KINDS, "disparity_timestamps"))
LINK_PATTERN = re.compile(
    r"/DSEC/train/([^/]+)/\1_"
    r"(images_rectified_left|images_rectified_right|disparity_image)\.zip$"
)
TIMESTAMP_PATTERN = re.compile(
    r"/DSEC/train/([^/]+)/\1_disparity_timestamps\.txt$"
)


class CensusError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sealed(value: dict[str, Any], field: str) -> dict[str, Any]:
    result = deepcopy(value)
    result[field] = digest(result)
    return result


def family_for(sequence: str) -> str:
    family, separator, suffix = sequence.rpartition("_")
    if not separator or len(suffix) != 1 or not suffix.isalpha():
        raise CensusError(f"unexpected DSEC sequence name: {sequence}")
    return family


def split_for(sequence: str) -> str:
    family = family_for(sequence)
    if family in VALIDATION_FAMILIES:
        return "validation"
    if family in TEST_FAMILIES:
        return "test"
    return "train"


def discover_source_links(page_bytes: bytes) -> tuple[str, dict[str, dict[str, str]]]:
    page_text = page_bytes.decode("utf-8")
    links = [
        urljoin(SOURCE_PAGE, html.unescape(match))
        for match in re.findall(r'href=["\x27]([^"\x27]+)', page_text)
    ]
    records: dict[str, dict[str, str]] = defaultdict(dict)
    for url in links:
        archive = LINK_PATTERN.search(url)
        if archive:
            records[archive.group(1)][archive.group(2)] = url
        timestamps = TIMESTAMP_PATTERN.search(url)
        if timestamps:
            records[timestamps.group(1)]["disparity_timestamps"] = url

    incomplete = {
        sequence: sorted(REQUIRED_KINDS - set(assets))
        for sequence, assets in records.items()
        if set(assets) != REQUIRED_KINDS
    }
    usable = {
        sequence: assets
        for sequence, assets in records.items()
        if set(assets) == REQUIRED_KINDS
    }
    if incomplete:
        raise CensusError(f"incomplete DSEC Train source rows: {incomplete}")
    if len(usable) != EXPECTED_SEQUENCE_COUNT:
        raise CensusError(
            f"expected {EXPECTED_SEQUENCE_COUNT} complete sequences, got {len(usable)}"
        )
    return hashlib.sha256(page_bytes).hexdigest(), dict(usable)


def _headers_identity(response: Any) -> dict[str, Any]:
    length = response.headers.get("Content-Length")
    if length is None:
        raise CensusError(f"Content-Length missing for {response.geturl()}")
    return {
        "url": response.geturl(),
        "bytes": int(length),
        "etag": response.headers.get("ETag", ""),
        "last_modified": response.headers.get("Last-Modified", ""),
    }


def inspect_sequence(item: tuple[str, dict[str, str]]) -> dict[str, Any]:
    sequence, urls = item
    assets: dict[str, dict[str, Any]] = {}
    timestamps: list[int] = []
    for kind, url in sorted(urls.items()):
        if kind == "disparity_timestamps":
            with urllib.request.urlopen(url, timeout=90) as response:
                payload = response.read()
                identity = _headers_identity(response)
            try:
                timestamps = [
                    int(line)
                    for line in payload.decode("utf-8").splitlines()
                    if line.strip()
                ]
            except ValueError as exc:
                raise CensusError(f"nonnumeric timestamps for {sequence}") from exc
            if not timestamps or any(
                right <= left for left, right in zip(timestamps, timestamps[1:])
            ):
                raise CensusError(f"timestamps are not strictly increasing: {sequence}")
            identity.update(
                sha256=hashlib.sha256(payload).hexdigest(),
                frame_count=len(timestamps),
            )
            assets[kind] = identity
        else:
            request = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(request, timeout=90) as response:
                assets[kind] = _headers_identity(response)

    frame_count = len(timestamps)
    candidate_count, remainder = divmod(frame_count, FRAME_COUNT)
    return {
        "sequence": sequence,
        "family": family_for(sequence),
        "split": split_for(sequence),
        "frame_count": frame_count,
        "candidate_count": candidate_count,
        "remainder_frames": remainder,
        "timestamps": timestamps,
        "assets": assets,
    }


def build_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: item["sequence"]):
        timestamps = row["timestamps"]
        for start in range(0, len(timestamps) - FRAME_COUNT + 1, FRAME_COUNT):
            stop = start + FRAME_COUNT
            ordinal = len(candidates)
            candidates.append(
                {
                    "ordinal": ordinal,
                    "sample_id": f"{TASK_FULL_ID}_{ordinal:09d}",
                    "source_id": SOURCE_ID,
                    "source_dataset": SOURCE_DATASET,
                    "source_sample_id": (
                        f"DSEC/train/{row['sequence']}/"
                        f"disparity-ordinals/{start:06d}-{stop - 1:06d}"
                    ),
                    "sequence": row["sequence"],
                    "family": row["family"],
                    "split": row["split"],
                    "start_disparity_ordinal": start,
                    "stop_disparity_ordinal_exclusive": stop,
                    "timestamp_start_us": timestamps[start],
                    "timestamp_end_us": timestamps[stop - 1],
                    "frame_count": FRAME_COUNT,
                }
            )
    return candidates


def adapter_contract() -> dict[str, Any]:
    value = {
        "schema_version": "rv2v-source-adapter-contract/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source": {
            "id": SOURCE_ID,
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "license": SOURCE_LICENSE,
            "license_url": SOURCE_LICENSE_URL,
        },
        "adapter_id": ADAPTER_ID,
        "pipeline_version": PIPELINE_VERSION,
        "relationship": {
            "input": "30 synchronized rectified left RGB frames",
            "reference": {
                "path": REFERENCE_PATH,
                "meaning": "same frame names from rectified right RGB camera",
            },
            "target": (
                "official DSEC image-view uint16 disparity; value/256 is "
                "source-resolution pixels; deterministic visualization only"
            ),
            "prompt": "fixed task-level prompt",
        },
        "temporal_policy": {
            "source_rate_hz": FPS,
            "frames_per_sample": FRAME_COUNT,
            "window_stride_frames": FRAME_COUNT,
            "overlap": 0,
            "tail_policy": "reject-and-count-remainder",
            "interpolation": "forbidden",
        },
        "split_policy": {
            "unit": "source family; no family crosses splits",
            "validation_families": sorted(VALIDATION_FAMILIES),
            "test_families": sorted(TEST_FAMILIES),
            "all_other_families": "train",
        },
        "render_policy": {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "disparity_scale": "uint16 / 256",
            "visualization_range_source_pixels": [
                0,
                MAX_DISPARITY_SOURCE_PIXELS,
            ],
            "colormap": "OpenCV COLORMAP_TURBO",
            "invalid_value": 0,
            "invalid_color": "black",
            "disparity_resize": "nearest",
        },
        "rejections": [
            "DSEC test sequences because image disparity ground truth is withheld",
            "incomplete 30-frame sequence tails",
            "missing or nonmatching left/right/disparity frame names",
            "duplicate, nonmonotonic, or changed source timestamps",
            "archive identity drift",
            "estimated, interpolated, or hole-filled target disparity",
        ],
    }
    return sealed(value, "adapter_contract_sha256")


def _write_create_or_identical(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise CensusError(f"refusing to overwrite changed artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def run_census(output_dir: Path) -> dict[str, Any]:
    with urllib.request.urlopen(SOURCE_PAGE, timeout=60) as response:
        page_bytes = response.read()
        page_identity = {
            "url": response.geturl(),
            "bytes": len(page_bytes),
            "etag": response.headers.get("ETag", ""),
            "last_modified": response.headers.get("Last-Modified", ""),
        }
    page_sha256, discovered = discover_source_links(page_bytes)
    page_identity["sha256"] = page_sha256

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = sorted(
            pool.map(inspect_sequence, discovered.items()),
            key=lambda item: item["sequence"],
        )
    candidates = build_candidates(rows)

    archive_bytes = sum(
        row["assets"][kind]["bytes"]
        for row in rows
        for kind in ARCHIVE_KINDS
    )
    summary = {
        "sequence_count": len(rows),
        "disparity_frame_count": sum(row["frame_count"] for row in rows),
        "candidate_count": len(candidates),
        "remainder_frame_count": sum(row["remainder_frames"] for row in rows),
        "archive_bytes": archive_bytes,
        "split_candidate_counts": {
            split: sum(candidate["split"] == split for candidate in candidates)
            for split in ("train", "validation", "test")
        },
    }
    expected = {
        "sequence_count": EXPECTED_SEQUENCE_COUNT,
        "disparity_frame_count": EXPECTED_DISPARITY_FRAME_COUNT,
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "remainder_frame_count": EXPECTED_REMAINDER_FRAME_COUNT,
        "archive_bytes": EXPECTED_ARCHIVE_BYTES,
    }
    for key, value in expected.items():
        if summary[key] != value:
            raise CensusError(
                f"source drift for {key}: expected {value}, got {summary[key]}"
            )

    inventory = sealed(
        {
            "schema_version": "rv2v-raw-source-inventory/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "source_id": SOURCE_ID,
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "source_page": page_identity,
            "sequence_count": len(rows),
            "records": [
                {
                    key: value
                    for key, value in row.items()
                    if key != "timestamps"
                }
                for row in rows
            ],
        },
        "inventory_sha256",
    )
    census = sealed(
        {
            "schema_version": "rv2v-source-census/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "source_id": SOURCE_ID,
            "adapter_id": ADAPTER_ID,
            "window_policy": {
                "frame_count": FRAME_COUNT,
                "stride_frames": FRAME_COUNT,
                "overlap_frames": 0,
            },
            "summary": summary,
            "candidates": candidates,
        },
        "census_sha256",
    )
    adapter = adapter_contract()
    gate_a = sealed(
        {
            "schema_version": "rv2v-gate-a-source-bundle/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "source_id": SOURCE_ID,
            "inventory_sha256": inventory["inventory_sha256"],
            "census_sha256": census["census_sha256"],
            "adapter_contract_sha256": adapter["adapter_contract_sha256"],
            "summary": summary,
            "full_expected_units": len(candidates),
            "formal_validation_status": "not-started",
            "final_status": "not-authorized",
        },
        "gate_a_bundle_sha256",
    )

    _write_create_or_identical(output_dir / "dsec-source-inventory.json", inventory)
    _write_create_or_identical(output_dir / "dsec-census.json", census)
    _write_create_or_identical(output_dir / "dsec-adapter-contract.json", adapter)
    _write_create_or_identical(output_dir / "gate-a-summary.json", gate_a)
    return gate_a
