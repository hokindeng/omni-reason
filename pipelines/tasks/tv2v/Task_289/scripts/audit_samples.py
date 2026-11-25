#!/usr/bin/env python3
"""Complete Task_289 local/S3 media, boundary, identity, and hash audit."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import boto3
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import EXPECTED_FILES, sha256_file  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BAR_MISTAKE_RGB,
    BAR_NEUTRAL_RGB,
    BAR_OK_RGB,
    OUTPUT_NUM_FRAMES,
    SOURCE_FRAME_STEP,
)
from src.pipeline.manifest import (  # noqa: E402
    load_gate_b_selection,
    load_manifest,
    select_candidates,
)
from src.pipeline.pipeline import validate_raw_head, validate_task_sample  # noqa: E402
from src.pipeline.render import bar_geometry  # noqa: E402
from src.pipeline.s3io import (  # noqa: E402
    download_raw_clip,
    inspect_s3_sample,
    parse_s3_prefix,
)


def require_video_only(path: Path) -> None:
    payload = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
    )
    streams = [item.get("codec_type") for item in payload.get("streams", [])]
    if streams != ["video"]:
        raise ValueError(f"expected exactly one video stream and no audio: {path}")


def expected_bgr(status: str) -> np.ndarray:
    rgb = {
        "mistake": BAR_MISTAKE_RGB,
        "ok": BAR_OK_RGB,
        "none": BAR_NEUTRAL_RGB,
    }[status]
    return np.array(tuple(reversed(rgb)), dtype=np.float64)


def audit_media(directory: Path, metadata: dict) -> dict:
    input_capture = cv2.VideoCapture(str(directory / "input_video.mp4"))
    target_capture = cv2.VideoCapture(str(directory / "target_video.mp4"))
    if not input_capture.isOpened() or not target_capture.isOpened():
        raise ValueError("cannot open Input/Target for complete media audit")
    runs = metadata["optional"]["state_runs"]
    bar = metadata["optional"]["status_bar"]
    y0 = int(bar["y"])
    y1 = y0 + int(bar["height"])
    width = int(bar["width"])
    if bar.get("position") != "top" or y0 != 0:
        raise ValueError("status bar is not bound to the frozen top position")
    if bar.get("font_family") != "Aileron":
        raise ValueError("status bar font family drift")
    status_x = bar_geometry(width, int(metadata["media"]["target"]["height"]))["status_x"]
    run_index = 0
    frame_index = 0
    color_error_sum = 0.0
    color_error_max = 0.0
    sampled_sse = 0.0
    sampled_values = 0
    status_frames: Counter[str] = Counter()
    while True:
        input_ok, input_frame = input_capture.read()
        target_ok, target_frame = target_capture.read()
        if input_ok != target_ok:
            raise ValueError("Input/Target decode ended at different frames")
        if not input_ok:
            break
        while frame_index >= int(runs[run_index]["end_frame_exclusive"]):
            run_index += 1
            if run_index >= len(runs):
                raise ValueError("display-state runs end before Target")
        run = runs[run_index]
        if not int(run["start_frame"]) <= frame_index < int(run["end_frame_exclusive"]):
            raise ValueError("display-state run gap during complete audit")
        patch = target_frame[y0 + 14 : y0 + 22, status_x + 14 : status_x + 22]
        if patch.shape != (8, 8, 3):
            raise ValueError("status color probe lies outside Target")
        error = np.abs(patch.astype(np.float64).mean(axis=(0, 1)) - expected_bgr(run["status"]))
        color_error_sum += float(error.mean())
        color_error_max = max(color_error_max, float(error.max()))
        status_frames[run["status"]] += 1
        input_outside = np.concatenate((input_frame[:y0], input_frame[y1:]), axis=0)
        target_outside = np.concatenate((target_frame[:y0], target_frame[y1:]), axis=0)
        delta = input_outside.astype(np.float64) - target_outside.astype(np.float64)
        sampled_sse += float(np.square(delta).sum())
        sampled_values += int(delta.size)
        frame_index += 1
    input_capture.release()
    target_capture.release()
    expected_frames = int(metadata["media"]["input"]["num_frames"])
    if frame_index != expected_frames:
        raise ValueError(f"complete decoded frame count mismatch: {frame_index} != {expected_frames}")
    if run_index != len(runs) - 1 or frame_index != int(runs[-1]["end_frame_exclusive"]):
        raise ValueError("display-state runs do not end with Target")
    color_mae = color_error_sum / frame_index
    if color_error_max > 24.0 or color_mae > 8.0:
        raise ValueError(
            f"status-color audit failed: max={color_error_max:.3f}, mean={color_mae:.3f}"
        )
    mse = sampled_sse / sampled_values
    psnr = math.inf if mse == 0 else 10.0 * math.log10((255.0**2) / mse)
    if psnr < 38.0:
        raise ValueError(f"outside-bar decoded PSNR below 38 dB: {psnr:.3f}")
    return {
        "decoded_frames": frame_index,
        "state_run_count": len(runs),
        "status_frames": dict(sorted(status_frames.items())),
        "status_color_mae": color_mae,
        "status_color_max_channel_error": color_error_max,
        "outside_bar_sample_stride_frames": 1,
        "outside_bar_sampled_psnr_db": psnr,
    }


def audit_input_sampling(
    directory: Path, metadata: dict, raw_video: Path
) -> dict[str, float | int]:
    """Verify all 81 Input frames against the declared every-sixth Raw frames."""

    window = metadata["optional"]["semantic_window"]
    source_start = int(window["source_start_frame"])
    source_last = int(window["sampled_source_last_frame"])
    if int(window["source_frame_step"]) != SOURCE_FRAME_STEP:
        raise ValueError("semantic-window source-frame step drift")
    input_capture = cv2.VideoCapture(str(directory / "input_video.mp4"))
    raw_capture = cv2.VideoCapture(str(raw_video))
    if not input_capture.isOpened() or not raw_capture.isOpened():
        raise ValueError("cannot open Input/Raw for sampling audit")
    raw_capture.set(cv2.CAP_PROP_POS_FRAMES, source_start)
    frame_index = 0
    raw_index = source_start
    sse = 0.0
    values = 0
    while frame_index < OUTPUT_NUM_FRAMES:
        input_ok, input_frame = input_capture.read()
        if not input_ok:
            raise ValueError("Input ended before the sampled-source audit")
        raw_frame = None
        while raw_index <= source_last:
            raw_ok, observed_raw = raw_capture.read()
            if not raw_ok:
                raise ValueError("Raw ended before the sampled-source audit")
            if (raw_index - source_start) % SOURCE_FRAME_STEP == 0:
                raw_frame = observed_raw
                raw_index += 1
                break
            raw_index += 1
        if raw_frame is None or raw_frame.shape != input_frame.shape:
            raise ValueError("Input/Raw sampled geometry or frame mapping drift")
        delta = raw_frame.astype(np.float64) - input_frame.astype(np.float64)
        sse += float(np.square(delta).sum())
        values += int(delta.size)
        frame_index += 1
    extra, _ = input_capture.read()
    input_capture.release()
    raw_capture.release()
    if extra or frame_index != OUTPUT_NUM_FRAMES:
        raise ValueError("Input does not contain exactly 81 sampled frames")
    mse = sse / values
    psnr = math.inf if mse == 0 else 10.0 * math.log10((255.0**2) / mse)
    if psnr < 38.0:
        raise ValueError(f"Input/Raw sampled PSNR below 38 dB: {psnr:.3f}")
    return {
        "source_start_frame": source_start,
        "source_last_sampled_frame": source_last,
        "source_frame_step": SOURCE_FRAME_STEP,
        "decoded_input_frames": frame_index,
        "input_raw_sampled_psnr_db": psnr,
    }


def download_s3_sample(s3, prefix: str, sample_id: str, destination: Path) -> None:
    bucket, root = parse_s3_prefix(prefix)
    destination.mkdir(parents=True)
    for name in sorted(EXPECTED_FILES):
        s3.download_file(bucket, f"{root}{sample_id}/{name}", str(destination / name))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "selected_manifest_v3.json"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--output", type=Path)
    source.add_argument("--s3-prefix")
    parser.add_argument("--expected-commit", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--source-ids", nargs="+")
    selection.add_argument("--selection", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists; choose a new exact path")
    manifest = load_manifest(args.manifest)
    if args.selection:
        selected = load_gate_b_selection(args.selection, manifest)
    else:
        selected = select_candidates(
            manifest, num_samples=args.num_samples, source_ids=args.source_ids
        )
    session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
    s3 = session.client("s3")
    results = []
    with tempfile.TemporaryDirectory(prefix="task289-audit-") as temporary_name:
        audit_root = Path(temporary_name)
        raw_cache: dict[str, Path] = {}
        for candidate in selected:
            process = manifest["processes"][candidate["process_index"]]
            if args.s3_prefix:
                remote = inspect_s3_sample(
                    s3,
                    args.s3_prefix,
                    candidate["sample_id"],
                    expected_commit=args.expected_commit,
                )
                if remote["status"] != "complete":
                    raise ValueError(
                        f"S3 sample is not complete: {candidate['sample_id']}: {remote['status']}"
                    )
                directory = audit_root / candidate["sample_id"]
                download_s3_sample(s3, args.s3_prefix, candidate["sample_id"], directory)
            else:
                directory = args.output / candidate["sample_id"]
            parent_source_id = str(candidate["parent_source_id"])
            raw_video = raw_cache.get(parent_source_id)
            if raw_video is None:
                raw_video = audit_root / (
                    f"raw-{int(candidate['parent_candidate_index']):09d}.mp4"
                )
                raw_head = download_raw_clip(
                    s3, candidate["raw_clip_uri"], raw_video
                )
                clip_sha = validate_raw_head(raw_head, candidate, process)
                if sha256_file(raw_video) != clip_sha:
                    raise ValueError("audit Raw clip SHA-256 mismatch")
                raw_cache[parent_source_id] = raw_video
            metadata = validate_task_sample(
                directory, candidate, process, expected_commit=args.expected_commit
            )
            require_video_only(directory / "input_video.mp4")
            require_video_only(directory / "target_video.mp4")
            media = audit_media(directory, metadata)
            sampling = audit_input_sampling(directory, metadata, raw_video)
            files = {
                name: {
                    "size": (directory / name).stat().st_size,
                    "sha256": sha256_file(directory / name),
                }
                for name in sorted(EXPECTED_FILES)
            }
            result = {
                "sample_id": candidate["sample_id"],
                "source_id": candidate["source_id"],
                "view": candidate["view"],
                "risk_facts": candidate["risk_facts"],
                "fingerprint": metadata["identity"]["sample_fingerprint"],
                "files": files,
                "media_audit": media,
                "sampling_audit": sampling,
                "status": "PASS",
            }
            results.append(result)
            print(json.dumps({"sample_id": candidate["sample_id"], "status": "PASS"}), flush=True)
    fingerprints = [item["fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("selected outputs contain duplicate sample fingerprints")
    report = {
        "schema": "task289-output-audit/1",
        "expected_commit": args.expected_commit,
        "manifest_sha256": sha256_file(args.manifest),
        "semantic_candidate_inventory_sha256": manifest[
            "semantic_candidate_inventory_sha256"
        ],
        "source": args.s3_prefix or str(args.output),
        "sample_count": len(results),
        "payload_object_count": 4 * len(results),
        "payload_bytes": sum(
            item["files"][name]["size"] for item in results for name in EXPECTED_FILES
        ),
        "results": results,
        "status": "PASS",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "sample_count": len(results), "status": "PASS"}))


if __name__ == "__main__":
    main()
