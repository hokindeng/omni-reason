#!/usr/bin/env python3
"""Recompute Task 37 fixed-grid capacity with rendered-crop continuity v4.

The script streams exact, version-bound endpoint objects from S3 and keeps only
decoded analysis buffers in memory.  It never materializes a Raw dataset tree.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import botocore.session
from botocore.config import Config
import networkx as nx
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts import prepare_multisource as prepare  # noqa: E402
from src.pipeline import continuity, pipeline  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    MAX_INPUT_FIRST_GREEN_FRACTION,
    MIN_ENDPOINT_GREEN_DELTA,
    MIN_FULL_GREEN_DELTA,
    MIN_FULL_GREEN_RATIO,
    MIN_PROMPT_DAYS,
)


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"
LEGACY_CROP_BOXES = (
    (0, 0, 256, 144),
    (128, 0, 384, 144),
    (256, 0, 512, 144),
    (0, 144, 256, 288),
    (128, 144, 384, 288),
    (256, 144, 512, 288),
)
GRID_X_EDGES = (0, 102, 205, 307, 410, 512)
GRID_Y_EDGES = (0, 72, 144, 216, 288)
GRID_ALIGNED_2X2_CROP_BOXES = tuple(
    (
        GRID_X_EDGES[column],
        GRID_Y_EDGES[row],
        GRID_X_EDGES[column + 2],
        GRID_Y_EDGES[row + 2],
    )
    for row in range(3)
    for column in range(4)
)
CROP_BOXES = tuple(dict.fromkeys(LEGACY_CROP_BOXES + GRID_ALIGNED_2X2_CROP_BOXES))
THREAD = threading.local()
PROCESS_DECODED: dict[str, dict[str, Any]] | None = None
PROCESS_NODES: dict[str, dict[str, Any]] | None = None


@lru_cache(maxsize=8)
def _cached_hoyer_grid(
    input_rgb: bytes, target_rgb: bytes
) -> tuple[Any, ...]:
    """Reuse one exact endpoint grid across its candidate crop evaluations."""
    return _ORIGINAL_HOYER_GRID(input_rgb, target_rgb)


_ORIGINAL_HOYER_GRID = continuity._hoyer_grid
continuity._hoyer_grid = _cached_hoyer_grid


def _client() -> Any:
    value = getattr(THREAD, "s3", None)
    if value is None:
        value = botocore.session.get_session().create_client(
            "s3",
            region_name="us-east-2",
            config=Config(
                max_pool_connections=16,
                connect_timeout=20,
                read_timeout=120,
                retries={"max_attempts": 10, "mode": "standard"},
            ),
        )
        THREAD.s3 = value
    return value


def _stamp(frame: dict[str, Any]) -> tuple[datetime, int, str]:
    return (
        datetime.fromisoformat(frame["capture_timestamp"]),
        int(frame["capture_order"]),
        frame["relative_key"],
    )


def _crop_name(value: str) -> str:
    lower = value.lower()
    for needle, natural in (
        ("arabidopsis", "Arabidopsis"),
        ("tomato", "tomato"),
        ("rapeseed", "rapeseed"),
        ("bean", "bean"),
    ):
        if needle in lower:
            return natural
    raise ValueError(f"unsupported crop: {value}")


def _condition(release_id: str) -> str:
    if release_id == "hoyer-col0-16h-zenodo-249478-v1":
        return "a 16-hour daily photoperiod"
    if release_id.startswith("hoyer-"):
        return "an 8-hour daily photoperiod"
    if release_id.startswith("aberystwyth-"):
        return "watering maintained at 75% field capacity"
    raise ValueError(f"unsupported fixed-grid release: {release_id}")


def _exact_endpoint(frame: dict[str, Any]) -> tuple[str, dict[str, Any], int]:
    key = PREFIX + frame["relative_key"]
    last_error: Exception | None = None
    for attempt in range(1, 6):
        response = None
        try:
            response = _client().get_object(
                Bucket=BUCKET,
                Key=key,
                VersionId=frame["version_id"],
            )
            body = response["Body"]
            data = body.read()
            if response.get("VersionId") != frame["version_id"]:
                raise ValueError(f"VersionId drift: {key}")
            if (
                len(data) != frame["bytes"]
                or hashlib.sha256(data).hexdigest() != frame["sha256"]
            ):
                raise ValueError(f"source identity drift: {key}")
            suffix = Path(frame["relative_key"]).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix) as temporary:
                temporary.write(data)
                temporary.flush()
                path = Path(temporary.name)
                gray = pipeline._gray_pixels(path)
                green = pipeline._green_fraction(path)
            expected_pixels = frame["quality"]["decoded_pixel_sha256"]
            if hashlib.sha256(gray).hexdigest() != expected_pixels:
                raise ValueError(f"decoded identity drift: {key}")
            return frame["relative_key"], {
                "gray": gray,
                "green": green,
                "rgb": continuity.rgb_bytes_from_encoded(data),
            }, len(data)
        except Exception as error:  # noqa: BLE001 - retry exact read failures
            last_error = error
            if attempt == 5:
                raise
            time.sleep(attempt)
        finally:
            if response is not None:
                response["Body"].close()
    if last_error is None:
        raise RuntimeError("exact endpoint read failed without an exception")
    raise last_error


def _fast_mad(first: bytes, last: bytes) -> float:
    left = np.frombuffer(first, dtype=np.uint8).astype(np.int16)
    right = np.frombuffer(last, dtype=np.uint8).astype(np.int16)
    return round(float(np.abs(left - right).mean()), 6)


def _fast_ssim(first: bytes, last: bytes) -> float:
    left = np.frombuffer(first, dtype=np.uint8).astype(np.float64)
    right = np.frombuffer(last, dtype=np.uint8).astype(np.float64)
    mean_left = float(left.mean())
    mean_right = float(right.mean())
    variance_left = float(left.var())
    variance_right = float(right.var())
    covariance = float(((left - mean_left) * (right - mean_right)).mean())
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    denominator = (mean_left**2 + mean_right**2 + c1) * (
        variance_left + variance_right + c2
    )
    if denominator == 0:
        return 1.0
    return round(
        ((2 * mean_left * mean_right + c1) * (2 * covariance + c2))
        / denominator,
        8,
    )


def _green_box(rgb: bytes, box: tuple[int, int, int, int]) -> float:
    pixels = np.frombuffer(rgb, dtype=np.uint8).reshape(288, 512, 3)
    x0, y0, x1, y1 = box
    crop = pixels[y0:y1, x0:x1]
    red = crop[:, :, 0].astype(np.int16)
    green = crop[:, :, 1].astype(np.int16)
    blue = crop[:, :, 2].astype(np.int16)
    mask = (
        (green > 35)
        & (2 * green - red - blue > 18)
        & (green > red * 1.04)
        & (green > blue * 1.04)
    )
    return float(mask.mean())


def _semantic(
    input_first: float,
    input_last: float,
    target_first: float,
    target_last: float,
) -> dict[str, float]:
    return {
        "input_first_green_fraction": input_first,
        "input_last_green_fraction": input_last,
        "target_first_green_fraction": target_first,
        "target_last_green_fraction": target_last,
        "boundary_green_delta": target_first - input_last,
        "boundary_green_ratio": target_first / max(input_last, 1e-6),
        "full_green_delta": target_last - input_first,
        "full_green_ratio": target_last / max(input_first, 1e-6),
    }


def _semantic_pass(value: dict[str, float], prompt_days: int, *, crop: bool) -> bool:
    return (
        prompt_days >= MIN_PROMPT_DAYS
        and (not crop or value["input_first_green_fraction"] >= 0.0005)
        and value["input_first_green_fraction"] <= MAX_INPUT_FIRST_GREEN_FRACTION
        and value["full_green_delta"] >= MIN_FULL_GREEN_DELTA
        and value["full_green_ratio"] >= MIN_FULL_GREEN_RATIO
        and value["target_last_green_fraction"]
        - value["input_last_green_fraction"]
        >= MIN_ENDPOINT_GREEN_DELTA
    )


def _score(value: dict[str, float], prompt_days: int) -> float:
    return (
        value["full_green_delta"]
        + 0.75
        * (
            value["target_last_green_fraction"]
            - value["input_last_green_fraction"]
        )
        + 0.05 * math.log1p(max(value["full_green_ratio"] - 1.0, 0.0))
        + 0.001 * min(prompt_days, 30)
    )


def _evaluate_candidate(row: dict[str, Any]) -> dict[str, Any]:
    if PROCESS_DECODED is None or PROCESS_NODES is None:
        raise RuntimeError("candidate worker was not initialized")
    input_node = PROCESS_NODES[row["input_node_id"]]
    target_node = PROCESS_NODES[row["target_node_id"]]
    input_first = PROCESS_DECODED[input_node["frames"][0]["relative_key"]]
    input_last = PROCESS_DECODED[input_node["frames"][-1]["relative_key"]]
    target_first = PROCESS_DECODED[target_node["frames"][0]["relative_key"]]
    target_last = PROCESS_DECODED[target_node["frames"][-1]["relative_key"]]
    horizon = (
        _stamp(target_node["frames"][-1])[0]
        - _stamp(input_node["frames"][-1])[0]
    ).total_seconds()
    prompt_days = max(1, round(horizon / 86400))
    quality = {
        "input_first_last_ssim": _fast_ssim(input_first["gray"], input_last["gray"]),
        "input_first_last_mad": _fast_mad(input_first["gray"], input_last["gray"]),
        "target_first_last_ssim": _fast_ssim(target_first["gray"], target_last["gray"]),
        "target_first_last_mad": _fast_mad(target_first["gray"], target_last["gray"]),
        "full_first_last_ssim": _fast_ssim(input_first["gray"], target_last["gray"]),
        "full_first_last_mad": _fast_mad(input_first["gray"], target_last["gray"]),
    }
    quality_failure = prepare._quality_pass(
        [frame["quality"] for frame in input_node["frames"] + target_node["frames"]],
        quality,
    )
    full_semantic = _semantic(
        input_first["green"],
        input_last["green"],
        target_first["green"],
        target_last["green"],
    )
    profile = continuity.profile_for_release(input_node["release_id"])
    chosen_box: list[int] | None = None
    chosen_semantic: dict[str, float] | None = None
    chosen_continuity: dict[str, Any] | None = None
    chosen_score: float | None = None
    if quality_failure is None and _semantic_pass(full_semantic, prompt_days, crop=False):
        measured = continuity.measure_rgb_continuity(
            input_last["rgb"],
            target_last["rgb"],
            profile=profile,
            crop_box=[0, 0, 512, 288],
        )
        if measured["status"] == "PASS":
            chosen_box = [0, 0, 512, 288]
            chosen_semantic = full_semantic
            chosen_continuity = measured
            chosen_score = _score(full_semantic, prompt_days)
    if quality_failure is None and prompt_days >= MIN_PROMPT_DAYS:
        for raw_box in CROP_BOXES:
            region_semantic = _semantic(
                _green_box(input_first["rgb"], raw_box),
                _green_box(input_last["rgb"], raw_box),
                _green_box(target_first["rgb"], raw_box),
                _green_box(target_last["rgb"], raw_box),
            )
            if not _semantic_pass(region_semantic, prompt_days, crop=True):
                continue
            measured = continuity.measure_rgb_continuity(
                input_last["rgb"],
                target_last["rgb"],
                profile=profile,
                crop_box=list(raw_box),
            )
            if measured["status"] != "PASS":
                continue
            region_score = _score(region_semantic, prompt_days)
            if chosen_score is None or region_score > chosen_score:
                chosen_box = list(raw_box)
                chosen_semantic = region_semantic
                chosen_continuity = measured
                chosen_score = region_score
    return {
        "candidate_id": row["candidate_id"],
        "input_node_id": row["input_node_id"],
        "target_node_id": row["target_node_id"],
        "prompt_days": prompt_days,
        "prior_prompt_days": row.get("prompt_days"),
        "strict_pass": chosen_box is not None,
        "quality_failure": quality_failure,
        "quality": quality,
        "crop_box": chosen_box,
        "semantic_quality": chosen_semantic or full_semantic,
        "continuity_quality": chosen_continuity,
        "semantic_score": chosen_score if chosen_score is not None else _score(full_semantic, prompt_days),
    }


def _source_sort(source: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(source["source_priority"]),
        source["sequence_id"],
        source["input_frames"][0]["capture_timestamp"],
        int(source["source_block_index"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-inventory", type=Path, required=True)
    parser.add_argument("--static-supplement", type=Path, required=True)
    parser.add_argument("--prior-candidate-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    base_inventory = json.loads(args.base_inventory.read_text(encoding="utf-8"))
    supplement = json.loads(args.static_supplement.read_text(encoding="utf-8"))
    prior = json.loads(args.prior_candidate_audit.read_text(encoding="utf-8"))
    if supplement.get("schema") != "task37-stage-repair-static-supplement/1":
        raise ValueError("unexpected static supplement schema")
    if not isinstance(prior.get("candidate_results"), list):
        raise ValueError("prior candidate audit is incomplete")

    templates: dict[tuple[str, str], dict[str, Any]] = {}
    blocks: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for source in base_inventory["sources"]:
        if not source["release_id"].startswith(("hoyer-", "aberystwyth-")):
            continue
        key = (
            source["release_id"],
            source["sequence_id"],
            int(source["source_block_index"]),
        )
        if key in blocks:
            raise ValueError(f"duplicate base block: {key}")
        blocks[key] = source["input_frames"] + source["target_frames"]
        templates.setdefault((source["release_id"], source["sequence_id"]), source)
    for item in supplement["blocks"]:
        if not item["release_id"].startswith(("hoyer-", "aberystwyth-")):
            continue
        key = (
            item["release_id"],
            item["sequence_id"],
            int(item["source_block_index"]),
        )
        if key in blocks:
            raise ValueError(f"supplement collides with base block: {key}")
        blocks[key] = item["frames"]

    grouped: dict[tuple[str, str], list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    for (release_id, sequence_id, block_index), frames in blocks.items():
        if len(frames) != 48 or frames != sorted(frames, key=_stamp):
            raise ValueError(f"block is not 48 chronological frames: {(release_id, sequence_id, block_index)}")
        grouped[(release_id, sequence_id)].append((block_index, frames))

    nodes: dict[str, dict[str, Any]] = {}
    sequence_nodes: dict[tuple[str, str], list[str]] = defaultdict(list)
    for group, source_blocks in sorted(grouped.items()):
        source_blocks.sort(key=lambda item: item[0])
        for block_index, frames in source_blocks:
            for half in (0, 1):
                node_id = f"{group[0]}:{group[1]}:block-{block_index:04d}:half-{half}"
                node_frames = frames[half * 24 : (half + 1) * 24]
                nodes[node_id] = {
                    "node_id": node_id,
                    "release_id": group[0],
                    "sequence_id": group[1],
                    "block_index": block_index,
                    "half": half,
                    "frames": node_frames,
                }
                sequence_nodes[group].append(node_id)
    positions: dict[str, int] = {}
    for group, node_ids in sequence_nodes.items():
        node_ids.sort(key=lambda item: _stamp(nodes[item]["frames"][0]))
        positions.update({node_id: index for index, node_id in enumerate(node_ids)})
        if any(
            _stamp(nodes[left]["frames"][-1]) >= _stamp(nodes[right]["frames"][0])
            for left, right in zip(node_ids, node_ids[1:])
        ):
            raise ValueError(f"24-frame nodes overlap or reverse: {group}")

    rows = [
        row
        for row in prior["candidate_results"]
        if row["input_node_id"] in nodes and row["target_node_id"] in nodes
    ]
    rows.sort(key=lambda row: (row["input_node_id"], row["target_node_id"]))
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]

    endpoints: dict[str, dict[str, Any]] = {}
    for row in rows:
        for node_id in (row["input_node_id"], row["target_node_id"]):
            frames = nodes[node_id]["frames"]
            for frame in (frames[0], frames[-1]):
                key = frame["relative_key"]
                if key in endpoints and endpoints[key] != frame:
                    raise ValueError(f"endpoint identity collision: {key}")
                endpoints[key] = frame
    print(
        f"blocks={len(blocks)} nodes={len(nodes)} candidates={len(rows)} endpoints={len(endpoints)}",
        flush=True,
    )

    decoded: dict[str, dict[str, Any]] = {}
    downloaded_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_exact_endpoint, frame): key for key, frame in endpoints.items()}
        for done, future in enumerate(as_completed(futures), 1):
            key, value, size = future.result()
            decoded[key] = value
            downloaded_bytes += size
            if done % 100 == 0 or done == len(futures):
                print(
                    f"endpoint={done}/{len(futures)} bytes={downloaded_bytes}",
                    flush=True,
                )

    global PROCESS_DECODED, PROCESS_NODES
    PROCESS_DECODED = decoded
    PROCESS_NODES = nodes
    results: list[dict[str, Any]] = []
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
    ) as executor:
        futures = {executor.submit(_evaluate_candidate, row): row for row in rows}
        for done, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if done % 100 == 0 or done == len(futures):
                strict = sum(item["strict_pass"] for item in results)
                print(f"candidate={done}/{len(futures)} strict={strict}", flush=True)
    results.sort(key=lambda row: (row["input_node_id"], row["target_node_id"]))

    graph = nx.Graph()
    candidate_by_nodes: dict[frozenset[str], dict[str, Any]] = {}
    for result in results:
        if not result["strict_pass"]:
            continue
        input_node = nodes[result["input_node_id"]]
        target_node = nodes[result["target_node_id"]]
        group = (input_node["release_id"], input_node["sequence_id"])
        if group != (target_node["release_id"], target_node["sequence_id"]):
            raise ValueError("candidate crosses a release or sequence")
        template = templates[group]
        input_frames = input_node["frames"]
        target_frames = target_node["frames"]
        boundary_seconds = (
            _stamp(target_frames[0])[0] - _stamp(input_frames[-1])[0]
        ).total_seconds()
        horizon_seconds = (
            _stamp(target_frames[-1])[0] - _stamp(input_frames[-1])[0]
        ).total_seconds()
        box = result["crop_box"]
        candidate = {
            "candidate_id": result["candidate_id"],
            "source_priority": int(template["source_priority"]),
            "source_block_index": (
                300000000
                + positions[result["input_node_id"]] * 10000
                + positions[result["target_node_id"]]
            ),
            "source_id": result["candidate_id"],
            "release_id": group[0],
            "dataset": template["dataset"],
            "crop": _crop_name(template["crop"]),
            "split": prepare._split(*group),
            "sequence_id": group[1],
            "camera_region": (
                f"{group[1]}:fixed-crop-{box[0]}-{box[1]}-{box[2]}-{box[3]}"
            ),
            "crop_box": box,
            "input_phase": "germination or early seedling growth",
            "license": template["license"],
            "regime": {
                "type": template["regime"]["type"],
                "prompt_summary": _condition(group[0]),
                "record": deepcopy(template["regime"]["record"]),
            },
            "prompt_days": result["prompt_days"],
            "boundary_gap_seconds": boundary_seconds,
            "prediction_horizon_seconds": horizon_seconds,
            "source_block_count": len(sequence_nodes[group]) // 2,
            "reserved_middle_frame_count": 0,
            "construction_method": "global-rendered-crop-half-block-matching-v7",
            "quality": result["quality"],
            "semantic_quality": result["semantic_quality"],
            "continuity_quality": result["continuity_quality"],
            "semantic_score": result["semantic_score"],
            "input_frames": input_frames,
            "target_frames": target_frames,
        }
        key = frozenset((result["input_node_id"], result["target_node_id"]))
        if key in candidate_by_nodes:
            raise ValueError(f"duplicate candidate edge: {sorted(key)}")
        candidate_by_nodes[key] = candidate
        graph.add_edge(
            result["input_node_id"],
            result["target_node_id"],
            weight=result["semantic_score"],
        )

    matching = nx.max_weight_matching(graph, maxcardinality=True, weight="weight")
    selected = [candidate_by_nodes[frozenset(edge)] for edge in matching]
    selected.sort(key=lambda item: (-item["semantic_score"], _source_sort(item)))
    if args.limit is not None:
        status = "DIAGNOSTIC"
    else:
        status = "PASS" if len(selected) >= 489 else "FAIL"
    compact_results = []
    for result in results:
        measured = result["continuity_quality"]
        compact_results.append(
            {
                **result,
                "continuity_quality": (
                    None
                    if measured is None
                    else {
                        key: measured[key]
                        for key in (
                            "schema",
                            "profile",
                            "anchor_method",
                            "input_occupied_region_count",
                            "matched_input_region_count",
                            "unmatched_input_region_count",
                            "pot_layout_mismatch_count",
                            "status",
                        )
                    }
                ),
            }
        )
    report = {
        "schema": "task37-fixed-grid-rendered-crop-capacity/7",
        "status": status,
        "continuity_schema": continuity.CONTINUITY_SCHEMA,
        "base_block_count": len(blocks),
        "node_count": len(nodes),
        "endpoint_count": len(endpoints),
        "downloaded_endpoint_bytes": downloaded_bytes,
        "candidate_count": len(results),
        "strict_candidate_count": graph.number_of_edges(),
        "matched_count": len(selected),
        "required_count": 489,
        "semantic_policy": {
            "minimum_prompt_days": MIN_PROMPT_DAYS,
            "maximum_input_first_green_fraction": MAX_INPUT_FIRST_GREEN_FRACTION,
            "minimum_full_green_delta": MIN_FULL_GREEN_DELTA,
            "minimum_full_green_ratio": MIN_FULL_GREEN_RATIO,
            "minimum_endpoint_green_delta": MIN_ENDPOINT_GREEN_DELTA,
            "ranking": "maximum-cardinality frame-disjoint node matching, then strongest visible-growth score",
        },
        "continuity_policy": {
            "schema": continuity.CONTINUITY_SCHEMA,
            "crop_geometry": "rendered 512x288 crop including every visible full or partial pot cell",
            "selection": "all final-Input crowns persist at the same rendered Target pot location",
        },
        "release_counts": dict(
            sorted(Counter(item["release_id"] for item in selected).items())
        ),
        "selected_matching": selected,
        "candidate_results": compact_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "base_block_count",
                    "node_count",
                    "candidate_count",
                    "strict_candidate_count",
                    "matched_count",
                    "release_counts",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if status in {"PASS", "DIAGNOSTIC"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
