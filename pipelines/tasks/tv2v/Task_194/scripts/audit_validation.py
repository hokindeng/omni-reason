#!/usr/bin/env python3
"""Reconstruct and independently audit Task 194 Validation samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT, validate_metadata  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.corruption import ERROR_TYPES, Box, build_corruption_plan  # noqa: E402
from src.pipeline.pipeline import EXPECTED_FILES  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    decode_mp4_rgb,
    line_width,
    render_pair_frames,
    resize_rgb,
    scale_box,
    sha256_file,
    validate_decoded_pair,
)
from src.pipeline.source import (  # noqa: E402
    Candidate,
    load_candidate_inventory,
    load_candidate_source,
    s3_client,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", required=True)
    parser.add_argument("--generation-audit", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    return parser.parse_args()


def exact_fraction(text: str) -> float:
    numerator, denominator = text.split("/", 1)
    return int(numerator) / int(denominator)


def probe_video(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    value = json.loads(subprocess.run(command, check=True, capture_output=True).stdout)
    streams = value.get("streams", [])
    video_streams = [item for item in streams if item.get("codec_type") == "video"]
    audio_streams = [item for item in streams if item.get("codec_type") == "audio"]
    if len(video_streams) != 1 or audio_streams or len(streams) != 1:
        raise ValueError(
            f"{path.name} must contain exactly one video stream and no other streams"
        )
    video = video_streams[0]
    if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv444p":
        raise ValueError(f"{path.name} codec/pixel format violates frozen config")
    if exact_fraction(str(video["avg_frame_rate"])) != DEFAULT_CONFIG.output_fps:
        raise ValueError(f"{path.name} average FPS is not 10")
    if int(video.get("nb_frames", 0)) != DEFAULT_CONFIG.output_frames:
        raise ValueError(f"{path.name} does not contain exactly 60 frames")
    if video.get("color_space") != "bt709":
        raise ValueError(f"{path.name} color space is not bt709")
    return {
        "stream_count": len(streams),
        "codec": video["codec_name"],
        "pixel_format": video["pix_fmt"],
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": exact_fraction(str(video["avg_frame_rate"])),
        "num_frames": int(video["nb_frames"]),
        "duration": float(value["format"]["duration"]),
    }


def center_distance(first: Box, second: Box) -> float:
    return math.hypot(
        first.center_x - second.center_x, first.center_y - second.center_y
    )


def intersects(box: Box, width: int, height: int) -> bool:
    return (
        box.x + box.width > 0
        and box.y + box.height > 0
        and box.x < width
        and box.y < height
    )


def audit_corruption_geometry(
    gt_boxes: list[Box], plan: Any, width: int, height: int
) -> dict[str, Any]:
    config = DEFAULT_CONFIG
    episode_frames: set[int] = set()
    type_checks: list[dict[str, Any]] = []
    if len(plan.episodes) not in {1, 2}:
        raise ValueError("episode count is not one or two")
    previous_end: int | None = None
    for episode in plan.episodes:
        if episode.type not in ERROR_TYPES:
            raise ValueError("unknown corruption type")
        if episode.frame_start < config.anchor_frames or episode.frame_end > 60:
            raise ValueError("episode falls outside frames 10..59")
        if previous_end is not None and episode.frame_start <= previous_end:
            raise ValueError("two episodes lack a non-corrupted recovery frame")
        previous_end = episode.frame_end
        indexes = range(episode.frame_start, episode.frame_end)
        episode_frames.update(indexes)
        if episode.type == "drift":
            ratios = [
                center_distance(plan.input_boxes[index], gt_boxes[index])
                / gt_boxes[index].diagonal
                for index in indexes
            ]
            if not all(value > 0 for value in ratios):
                raise ValueError("drift contains a zero center offset")
            if any(
                current + 1e-12 < previous
                for previous, current in zip(ratios, ratios[1:])
            ):
                raise ValueError("drift normalized offset is not monotonic")
            if ratios[-1] + 1e-12 < 1.0:
                raise ValueError("drift final offset is below one diagonal")
            detail = {"final_offset_diagonal_ratio": ratios[-1]}
        elif episode.type == "wrong_target_jump":
            ratios = [
                center_distance(plan.input_boxes[index], gt_boxes[index])
                / gt_boxes[index].diagonal
                for index in indexes
            ]
            visible = sum(
                intersects(plan.input_boxes[index], width, height) for index in indexes
            )
            if min(ratios) + 1e-12 < 1.5 or visible < 1:
                raise ValueError("wrong-target jump violates distance/visibility bound")
            detail = {
                "minimum_offset_diagonal_ratio": min(ratios),
                "visible_wrong_outline_frames": visible,
            }
        elif episode.type == "lag_or_freeze":
            if episode.params["submode"] == "fixed_lag":
                lag = int(episode.params["lag_frames"])
                if lag < 8 or any(
                    plan.input_boxes[index] != gt_boxes[index - lag]
                    for index in indexes
                ):
                    raise ValueError("fixed-lag geometry mismatch")
                detail = {"submode": "fixed_lag", "minimum_lag_frames": lag}
            else:
                history = int(episode.params["history_frame"])
                if episode.frame_start - history < 8 or any(
                    plan.input_boxes[index] != gt_boxes[history] for index in indexes
                ):
                    raise ValueError("freeze geometry mismatch")
                detail = {
                    "submode": "freeze",
                    "minimum_lag_frames": episode.frame_start - history,
                    "maximum_lag_frames": episode.frame_end - 1 - history,
                }
        elif episode.type == "scale_distortion":
            factor = float(episode.params["scale_factor"])
            allowed = 0.4 <= factor <= 0.7 or 1.5 <= factor <= 2.5
            if not allowed:
                raise ValueError("scale factor violates frozen ranges")
            for index in indexes:
                actual = plan.input_boxes[index]
                gt = gt_boxes[index]
                if (
                    not math.isclose(actual.center_x, gt.center_x)
                    or not math.isclose(actual.center_y, gt.center_y)
                    or not math.isclose(actual.width / gt.width, factor)
                    or not math.isclose(actual.height / gt.height, factor)
                ):
                    raise ValueError("scale distortion geometry mismatch")
            detail = {"branch": episode.params["branch"], "scale_factor": factor}
        else:
            visible = sum(
                intersects(gt_boxes[index], width, height) for index in indexes
            )
            if episode.length < 10 or visible < 10:
                raise ValueError(
                    "premature disappearance violates length/visibility bound"
                )
            if any(plan.input_boxes[index] is not None for index in indexes):
                raise ValueError("premature disappearance still renders an Input box")
            detail = {"visible_gt_frames": visible}
        type_checks.append(
            {
                "type": episode.type,
                "frame_start": episode.frame_start,
                "frame_end": episode.frame_end,
                **detail,
            }
        )
    if len(episode_frames) < 18 or len(episode_frames) > 42:
        raise ValueError("corrupted frame count violates 18..42")
    if plan.corrupted_frame_ratio != len(episode_frames) / 60:
        raise ValueError("corruption ratio does not equal episode union / 60")
    for index in range(60):
        if index not in episode_frames and plan.input_boxes[index] != gt_boxes[index]:
            raise ValueError("Input does not return to exact GT outside episodes")
    if any(plan.input_boxes[index] != gt_boxes[index] for index in range(10)):
        raise ValueError("identity anchor differs from exact GT")
    return {
        "episode_count": len(plan.episodes),
        "corrupted_frame_count": len(episode_frames),
        "corrupted_frame_ratio": plan.corrupted_frame_ratio,
        "recovery_gap_frames": (
            plan.episodes[1].frame_start - plan.episodes[0].frame_end
            if len(plan.episodes) == 2
            else None
        ),
        "episodes": type_checks,
    }


def audit_sample(
    candidate: Candidate,
    generation_result: dict[str, Any],
    *,
    validation_root: Path,
    expected_commit: str,
    profile: str,
    region: str,
    ffprobe: str,
) -> dict[str, Any]:
    sample_dir = validation_root / candidate.sample_id
    if {path.name for path in sample_dir.iterdir()} != EXPECTED_FILES:
        raise ValueError("sample does not contain the exact four-file set")
    prompt_bytes = (sample_dir / "prompt.txt").read_bytes()
    if prompt_bytes != DEFAULT_CONFIG.prompt.encode("utf-8") or prompt_bytes.endswith(
        b"\n"
    ):
        raise ValueError("Prompt bytes violate the frozen template")
    metadata_text = (sample_dir / "metadata.json").read_text(encoding="utf-8")
    metadata = json.loads(metadata_text)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["optional"]["corruption"] != candidate.corruption:
        raise ValueError("Metadata corruption differs from frozen inventory")
    if metadata["source"]["uri"] != candidate.source_uri:
        raise ValueError("Metadata source URI differs from frozen inventory")
    file_records = {
        name: {
            "bytes": (sample_dir / name).stat().st_size,
            "sha256": sha256_file(sample_dir / name),
        }
        for name in sorted(EXPECTED_FILES)
    }
    if file_records != generation_result["files"]:
        raise ValueError("generated files differ from generation audit identities")

    client = s3_client(profile, region)
    with tempfile.TemporaryDirectory(
        prefix=f"audit-{candidate.sample_id}-"
    ) as temporary:
        images, gt_boxes = load_candidate_source(
            candidate, client=client, temp_root=Path(temporary)
        )
    plan = build_corruption_plan(
        candidate.sequence_id,
        candidate.window_start,
        gt_boxes,
        candidate.source_width,
        candidate.source_height,
    )
    if plan.to_metadata() != candidate.corruption:
        raise ValueError("recomputed corruption differs from frozen inventory")
    geometry_audit = audit_corruption_geometry(
        gt_boxes, plan, candidate.source_width, candidate.source_height
    )
    base_frames = [resize_rgb(image) for image in images]
    target_boxes = [
        scale_box(
            box,
            candidate.source_width,
            candidate.source_height,
            candidate.output_width,
            candidate.output_height,
        )
        for box in gt_boxes
    ]
    input_boxes = [
        None
        if box is None
        else scale_box(
            box,
            candidate.source_width,
            candidate.source_height,
            candidate.output_width,
            candidate.output_height,
        )
        for box in plan.input_boxes
    ]
    expected_input, expected_target, union_masks = render_pair_frames(
        base_frames, input_boxes, target_boxes
    )
    media_validation = validate_decoded_pair(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        expected_input,
        expected_target,
        union_masks,
        codec_tolerance=3,
    )
    input_probe = probe_video(sample_dir / "input_video.mp4", ffprobe)
    target_probe = probe_video(sample_dir / "target_video.mp4", ffprobe)
    if input_probe != target_probe:
        raise ValueError("Input and Target stream properties differ")
    if (input_probe["width"], input_probe["height"]) != (
        candidate.output_width,
        candidate.output_height,
    ):
        raise ValueError("decoded video geometry differs from inventory")
    decoded_input = decode_mp4_rgb(
        sample_dir / "input_video.mp4",
        candidate.output_width,
        candidate.output_height,
        60,
    )
    decoded_target = decode_mp4_rgb(
        sample_dir / "target_video.mp4",
        candidate.output_width,
        candidate.output_height,
        60,
    )
    anchor_mismatch = sum(
        int(np.count_nonzero(decoded_input[index] != decoded_target[index]))
        for index in range(10)
    )
    if anchor_mismatch:
        raise ValueError("decoded Input/Target identity anchor is not exact")
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.index,
        "source": {
            "sequence_id": candidate.sequence_id,
            "chunk": candidate.chunk,
            "window_start": candidate.window_start,
            "uri": candidate.source_uri,
        },
        "strata_metrics": candidate.strata_metrics,
        "corruption": geometry_audit,
        "render": {
            "box_color": DEFAULT_CONFIG.box_color_hex,
            "line_width_pixels": line_width(
                candidate.output_width, candidate.output_height
            ),
            "stream": input_probe,
            **media_validation,
            "anchor_input_target_mismatch_values": anchor_mismatch,
        },
        "files": file_records,
        "metadata_sha256": hashlib.sha256(metadata_text.encode("utf-8")).hexdigest(),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "status": "PASS",
    }


def main() -> int:
    args = parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise SystemExit("--expected-commit must be a full lowercase 40-character SHA")
    if not args.ffprobe:
        raise SystemExit("ffprobe was not found; pass --ffprobe explicitly")
    inventory, candidates = load_candidate_inventory(
        args.source_inventory, profile=args.profile, region=args.region
    )
    candidate_by_id = {candidate.sample_id: candidate for candidate in candidates}
    generation = json.loads(args.generation_audit.read_text(encoding="utf-8"))
    if generation.get("pipeline_commit") != args.expected_commit:
        raise SystemExit("generation audit commit differs from expected commit")
    if generation.get("candidate_inventory_digest") != inventory["inventory_digest"]:
        raise SystemExit("generation audit inventory digest mismatch")
    if generation.get("failure_count") != 0:
        raise SystemExit("generation audit contains failures")
    results = generation.get("results", [])
    if not results:
        raise SystemExit("generation audit contains no completed sample")
    if len({item["sample_id"] for item in results}) != len(results):
        raise SystemExit("generation audit contains duplicate sample IDs")
    reports = [
        audit_sample(
            candidate_by_id[item["sample_id"]],
            item,
            validation_root=args.validation_root,
            expected_commit=args.expected_commit,
            profile=args.profile,
            region=args.region,
            ffprobe=args.ffprobe,
        )
        for item in results
    ]
    fingerprints = [item["sample_fingerprint"] for item in reports]
    if len(fingerprints) != len(set(fingerprints)):
        raise SystemExit("Validation contains duplicate sample fingerprints")
    output = {
        "schema_version": "task194-validation-machine-audit/1",
        "status": "PASS",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "pipeline_commit": args.expected_commit,
        "candidate_inventory_digest": inventory["inventory_digest"],
        "candidate_inventory_count": len(candidates),
        "sample_count": len(reports),
        "checks": {
            "exact_four_file_set": "PASS",
            "metadata_contract_1_2": "PASS",
            "prompt_exact_no_newline": "PASS",
            "seed_and_corruption_reconstruction": "PASS",
            "source_frame_and_official_gt_reconstruction": "PASS",
            "identity_anchor": "PASS",
            "codec_timing_geometry_and_no_audio": "PASS",
            "expected_raster_codec_tolerance": "PASS",
            "decoded_background_equality_outside_expected_outlines": "PASS",
            "unique_fingerprints": "PASS",
        },
        "samples": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": len(reports),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
