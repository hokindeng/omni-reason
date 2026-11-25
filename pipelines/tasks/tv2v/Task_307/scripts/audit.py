#!/usr/bin/env python3
"""Audit Task_307 four-file, Metadata, media decode, and GT-track invariants."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.generator import decode_rgb_frames, validate_sample  # noqa: E402
from src.generator.overlay import raster_center  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _support_mask(tracks: list[dict[str, object]], frame_index: int) -> Image.Image:
    mask = Image.new("L", (config.WIDTH, config.HEIGHT), 0)
    draw = ImageDraw.Draw(mask)
    for track in tracks:
        positions = track["positions_xy"]
        occluded = track["occluded"]
        center = raster_center(tuple(positions[frame_index]))
        radius = config.HOLLOW_RADIUS if occluded[frame_index] else config.DOT_RADIUS
        draw.ellipse(
            (
                center[0] - radius,
                center[1] - radius,
                center[0] + radius,
                center[1] + radius,
            ),
            fill=255,
        )
        if not occluded[frame_index]:
            start = max(0, frame_index - config.TRAIL_LENGTH + 1)
            for history_index in range(start, frame_index):
                if occluded[history_index]:
                    continue
                history = raster_center(tuple(positions[history_index]))
                draw.ellipse(
                    (
                        history[0] - config.TRAIL_RADIUS,
                        history[1] - config.TRAIL_RADIUS,
                        history[0] + config.TRAIL_RADIUS,
                        history[1] + config.TRAIL_RADIUS,
                    ),
                    fill=255,
                )
    expansion = config.CODEC_SUPPORT_EXPANSION * 2 + 1
    return mask.filter(ImageFilter.MaxFilter(expansion))


def _outside_difference_metrics(
    clean: Image.Image,
    annotated: Image.Image,
    support: Image.Image,
) -> tuple[float, float]:
    difference = ImageChops.difference(clean, annotated)
    outside = Image.composite(
        difference, Image.new("RGB", difference.size), ImageOps.invert(support)
    )
    histogram = outside.histogram()
    masked_pixels = sum(1 for value in support.getdata() if value)
    outside_pixels = config.WIDTH * config.HEIGHT - masked_pixels
    if outside_pixels <= 0:
        raise ValueError("codec support mask unexpectedly covers the whole frame")
    total = 0
    combined = [0] * 256
    for channel in range(3):
        values = histogram[channel * 256 : (channel + 1) * 256]
        values[0] -= masked_pixels
        for value, count in enumerate(values):
            total += value * count
            combined[value] += count
    denominator = outside_pixels * 3
    threshold = math.ceil(denominator * 0.99)
    cumulative = 0
    percentile = 0
    for value, count in enumerate(combined):
        cumulative += count
        if cumulative >= threshold:
            percentile = value
            break
    return total / denominator, float(percentile)


def _minimum_color_l1(
    frame: Image.Image,
    center: tuple[int, int],
    color: tuple[int, int, int],
    *,
    hollow: bool,
) -> int:
    distances: list[int] = []
    outer = config.HOLLOW_RADIUS + 1 if hollow else 2
    inner = config.HOLLOW_RADIUS - config.HOLLOW_STROKE - 1 if hollow else 0
    for y in range(
        max(0, center[1] - outer), min(config.HEIGHT, center[1] + outer + 1)
    ):
        for x in range(
            max(0, center[0] - outer), min(config.WIDTH, center[0] + outer + 1)
        ):
            radius = math.hypot(x - center[0], y - center[1])
            if hollow and not (inner <= radius <= outer):
                continue
            pixel = frame.getpixel((x, y))
            distances.append(
                sum(abs(pixel[channel] - color[channel]) for channel in range(3))
            )
    return min(distances)


def _decoded_overlay_audit(
    input_frames: list[Image.Image],
    target_frames: list[Image.Image],
    tracks: list[dict[str, object]],
) -> dict[str, object]:
    marker_checks = 0
    outside_means: list[float] = []
    outside_p99s: list[float] = []
    for frame_index, (input_frame, target_frame) in enumerate(
        zip(input_frames, target_frames)
    ):
        for role, frame in (("input", input_frame), ("target", target_frame)):
            if role == "input" and frame_index >= config.QUERY_FRAMES:
                continue
            for track in tracks:
                point_id = int(track["point_id"])
                center = raster_center(tuple(track["positions_xy"][frame_index]))
                hollow = role == "target" and bool(track["occluded"][frame_index])
                distance = _minimum_color_l1(
                    frame,
                    center,
                    config.POINT_COLORS[point_id],
                    hollow=hollow,
                )
                if distance > config.DECODED_MARKER_COLOR_L1_TOLERANCE:
                    raise ValueError(
                        f"frame {frame_index}: {role} marker {point_id} color/position decode failure"
                    )
                marker_checks += 1
        if frame_index >= config.QUERY_FRAMES:
            mean_abs, p99_abs = _outside_difference_metrics(
                input_frame,
                target_frame,
                _support_mask(tracks, frame_index),
            )
            if mean_abs > config.DECODED_OUTSIDE_MEAN_ABS_TOLERANCE:
                raise ValueError(
                    f"frame {frame_index}: decoded outside-support mean drift {mean_abs}"
                )
            if p99_abs > config.DECODED_OUTSIDE_P99_ABS_TOLERANCE:
                raise ValueError(
                    f"frame {frame_index}: decoded outside-support p99 drift {p99_abs}"
                )
            outside_means.append(mean_abs)
            outside_p99s.append(p99_abs)
    return {
        "marker_color_position_checks": marker_checks,
        "outside_support_frames": len(outside_means),
        "maximum_outside_mean_abs_difference": max(outside_means),
        "maximum_outside_p99_abs_difference": max(outside_p99s),
    }


def _reappears(values: list[bool]) -> bool:
    after = [
        index for index in range(config.QUERY_FRAMES, len(values)) if values[index]
    ]
    return bool(after) and any(not item for item in values[after[0] + 1 :])


def audit(root: Path, expected_commit: str) -> dict[str, object]:
    sample_dirs = sorted(
        item
        for item in root.iterdir()
        if item.is_dir()
        and item.name.startswith(f"{config.TASK_ID}_{config.TASK_NAME}_")
    )
    if not sample_dirs:
        raise ValueError("no Task_307 samples found")
    inventory: list[dict[str, object]] = []
    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    seeds: set[int] = set()
    candidate_indices: set[int] = set()
    scene_configurations: set[str] = set()
    total_bytes = 0
    for sample_root in sample_dirs:
        try:
            candidate_index = int(sample_root.name.rsplit("_", 1)[1])
        except ValueError as exc:
            raise ValueError(
                f"invalid Task_307 sample directory: {sample_root.name}"
            ) from exc
        result = validate_sample(
            sample_root, commit=expected_commit, candidate_index=candidate_index
        )
        metadata = json.loads(
            (sample_root / "metadata.json").read_text(encoding="utf-8")
        )
        tracks = metadata["optional"]["gt_tracks"]
        if len(tracks) != config.NUM_QUERY_POINTS:
            raise ValueError(f"{sample_root}: expected exactly eight GT tracks")
        if [item["point_id"] for item in tracks] != list(
            range(config.NUM_QUERY_POINTS)
        ):
            raise ValueError(f"{sample_root}: point/color identity order drift")
        overlay_audit = metadata["optional"].get("overlay_audit")
        if not isinstance(overlay_audit, dict) or overlay_audit.get("status") != "PASS":
            raise ValueError(f"{sample_root}: missing passing pre-encode overlay audit")
        records = overlay_audit.get("drawing_records")
        if not isinstance(records, list) or len(records) != config.NUM_FRAMES:
            raise ValueError(f"{sample_root}: incomplete pre-encode drawing records")
        for track in tracks:
            if (
                len(track["positions_xy"]) != config.NUM_FRAMES
                or len(track["occluded"]) != config.NUM_FRAMES
            ):
                raise ValueError(f"{sample_root}: incomplete GT trajectory")
            if any(track["occluded"][: config.QUERY_FRAMES]):
                raise ValueError(
                    f"{sample_root}: query point occluded during input query frames"
                )
            for x, y in track["positions_xy"]:
                if not float(x).is_integer() or not float(y).is_integer():
                    raise ValueError(
                        f"{sample_root}: GT position is not an integer pixel center"
                    )
                if not (0 <= x < config.WIDTH and 0 <= y < config.HEIGHT):
                    raise ValueError(
                        f"{sample_root}: GT point leaves the drawable frame"
                    )
        for frame_index in range(config.NUM_FRAMES):
            centers = [
                raster_center(tuple(track["positions_xy"][frame_index]))
                for track in tracks
            ]
            for first_index, first in enumerate(centers):
                for second in centers[first_index + 1 :]:
                    if math.dist(first, second) < config.MIN_MARKER_CENTER_SEPARATION:
                        raise ValueError(
                            f"{sample_root}: frame {frame_index} identity markers overlap"
                        )
        for frame_index, record in enumerate(records):
            expected_centers = [
                list(raster_center(tuple(track["positions_xy"][frame_index])))
                for track in tracks
            ]
            expected_occluded = [track["occluded"][frame_index] for track in tracks]
            if record != {
                "frame_index": frame_index,
                "centers_xy": expected_centers,
                "occluded": expected_occluded,
            }:
                raise ValueError(
                    f"{sample_root}: frame {frame_index} draw record differs from GT"
                )
        if (
            sum(_reappears(item["occluded"]) for item in tracks)
            < config.REQUIRED_REAPPEARING_TRACKS
        ):
            raise ValueError(
                f"{sample_root}: insufficient cross-occlusion reappearance coverage"
            )
        input_frames = decode_rgb_frames(sample_root / "input_video.mp4")
        target_frames = decode_rgb_frames(sample_root / "target_video.mp4")
        decoded_audit = _decoded_overlay_audit(input_frames, target_frames, tracks)
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        seed = metadata["optional"]["seed"]
        metadata_candidate_index = metadata["optional"]["candidate_index"]
        configuration = json.dumps(
            metadata["optional"]["scene_config"],
            sort_keys=True,
            separators=(",", ":"),
        )
        if (
            fingerprint in fingerprints
            or source_id in source_ids
            or seed in seeds
            or metadata_candidate_index in candidate_indices
            or configuration in scene_configurations
        ):
            raise ValueError(
                f"{sample_root}: duplicate identity, seed, or scene configuration"
            )
        fingerprints.add(fingerprint)
        source_ids.add(source_id)
        seeds.add(seed)
        candidate_indices.add(metadata_candidate_index)
        scene_configurations.add(configuration)
        sizes = {
            name: (sample_root / name).stat().st_size
            for name in sorted(result["file_sha256"])
        }
        total_bytes += sum(sizes.values())
        inventory.append(
            {
                "sample_id": sample_root.name,
                "source_id": source_id,
                "fingerprint": fingerprint,
                "decoded_overlay_audit": decoded_audit,
                "files": {
                    name: {"bytes": sizes[name], "sha256": result["file_sha256"][name]}
                    for name in sorted(sizes)
                },
            }
        )
    return {
        "schema": "task307-full-audit/1",
        "status": "PASS",
        "expected_commit": expected_commit,
        "sample_count": len(sample_dirs),
        "object_count": len(sample_dirs) * 4,
        "payload_bytes": total_bytes,
        "unique_source_count": len(source_ids),
        "unique_fingerprint_count": len(fingerprints),
        "unique_seed_count": len(seeds),
        "unique_candidate_index_count": len(candidate_indices),
        "unique_scene_configuration_count": len(scene_configurations),
        "inventory_sha256": hashlib.sha256(
            json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "inventory": inventory,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = audit(Path(args.root), args.expected_commit)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "inventory"},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
