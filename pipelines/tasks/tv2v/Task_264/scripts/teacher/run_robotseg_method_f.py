#!/usr/bin/env python3
"""Method F RobotSeg worker with decoded-output parity and no review-only media."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROBOTSEG_REPOSITORY = Path("/data/task261/third_party/RobotSeg")
sys.path.insert(0, str(ROBOTSEG_REPOSITORY / "test"))

from robotseg.build_robotseg import build_robotseg_video_predictor  # noqa: E402
from utils import guided_refine_mask  # noqa: E402

RESULT_PREFIX = "TASK264_WORKER_RESULT "


def ffmpeg_writer(path: Path, width: int, height: int, fps: float):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def close_writer(process: subprocess.Popen) -> None:
    if process.stdin is None:
        raise RuntimeError("ffmpeg stdin is unavailable")
    process.stdin.close()
    code = process.wait()
    if code:
        raise RuntimeError(f"ffmpeg writer failed: {code}")


def extract_frames(video: Path, frame_dir: Path) -> list[Path]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frame_dir.glob("*.jpg"))
    if existing:
        return existing
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-vsync",
            "0",
            "-q:v",
            "2",
            str(frame_dir / "%05d.jpg"),
        ],
        check=True,
    )
    return sorted(frame_dir.glob("*.jpg"))


def load_predictor():
    return build_robotseg_video_predictor(
        "configs/robotseg-infer",
        str(ROBOTSEG_REPOSITORY / "checkpoints/robotseg.pt"),
    )


def process_video(
    predictor: Any,
    video: Path,
    output: Path,
    category: str,
    fps: float,
) -> dict[str, Any]:
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    frames = extract_frames(video, output.parent / "frames")
    if not frames:
        raise RuntimeError("no frames extracted")
    image0 = cv2.imread(str(frames[0]))
    if image0 is None:
        raise RuntimeError(f"cannot decode {frames[0]}")
    height, width = image0.shape[:2]
    mask_dir = output / "masks"
    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    mask_dir.mkdir()

    seen: set[int] = set()
    state = None
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = predictor.init_state(
                video_path=str(output.parent / "frames"),
                async_loading_frames=False,
                offload_video_to_cpu=False,
                offload_state_to_cpu=False,
            )
            predictor.add_new_robot(
                inference_state=state,
                frame_idx=0,
                obj_id=0,
                robot=category,
            )
            for frame_idx, object_ids, logits in predictor.propagate_in_video(
                inference_state=state,
                robot=category,
            ):
                index = int(frame_idx)
                position = list(object_ids).index(0)
                mask = (logits[position] > 0).detach().cpu().numpy().squeeze()
                raw = mask.astype(np.uint8) * 255
                if raw.shape != (height, width):
                    raw = cv2.resize(
                        raw, (width, height), interpolation=cv2.INTER_NEAREST
                    )
                image = cv2.imread(str(frames[index]))
                if image is None:
                    raise RuntimeError(f"cannot decode {frames[index]}")
                refined = guided_refine_mask(raw, image)
                if not cv2.imwrite(str(mask_dir / f"{index + 1:05d}.png"), refined):
                    raise RuntimeError(f"cannot write refined mask {index}")
                seen.add(index)
    finally:
        if state is not None:
            predictor.reset_state(state)
        torch.cuda.empty_cache()

    writer = ffmpeg_writer(output / "binary-mask.mp4", width, height, fps)
    areas: list[float] = []
    temporal_ious: list[float] = []
    previous: np.ndarray | None = None
    missing = 0
    try:
        if writer.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        for index, _frame_path in enumerate(frames):
            mask = cv2.imread(
                str(mask_dir / f"{index + 1:05d}.png"), cv2.IMREAD_GRAYSCALE
            )
            if mask is None:
                mask = np.zeros((height, width), np.uint8)
                missing += 1
            binary = mask > 127
            areas.append(float(binary.mean()))
            if previous is not None:
                union = np.logical_or(binary, previous).sum()
                temporal_ious.append(
                    float(np.logical_and(binary, previous).sum() / union)
                    if union
                    else 1.0
                )
            previous = binary
            writer.stdin.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).tobytes())
    finally:
        close_writer(writer)

    report = {
        "schema": "task264-robotseg-method-f-v1",
        "category": category,
        "source": str(video),
        "frames": len(frames),
        "inference_frames_returned": len(seen),
        "missing_masks": missing,
        "fps": fps,
        "mean_area_fraction": float(np.mean(areas)),
        "min_area_fraction": float(np.min(areas)),
        "max_area_fraction": float(np.max(areas)),
        "empty_frame_count": int(sum(area == 0 for area in areas)),
        "mean_temporal_iou": (
            float(np.mean(temporal_ious)) if temporal_ious else None
        ),
        "seconds": time.monotonic() - started,
        "execution_profile": "method-f-required-artifacts-only",
        "postprocess": {
            "guided_refine_mask": True,
            "cuda_fill_holes": "unavailable_python_abi_mismatch",
        },
        "checkpoint_sha256": (
            "1384c38c4f313487a32503025d4566ac1d815f6be983199362fc4af19aaa06a2"
        ),
        "robotseg_commit": "dafb8c0d507276e2f96d2b07ac3661a7b3a41a5f",
        "outputs": ["binary-mask.mp4", "masks/"],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def emit(value: dict[str, Any]) -> None:
    print(RESULT_PREFIX + json.dumps(value, sort_keys=True), flush=True)


def serve() -> None:
    predictor = load_predictor()
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("command") == "stop":
            emit({"status": "stopped"})
            return
        try:
            report = process_video(
                predictor=predictor,
                video=Path(request["video"]),
                output=Path(request["output"]),
                category=request.get("category", "robot"),
                fps=float(request.get("fps", 15.0)),
            )
            emit({"status": "ok", "report": report})
        except Exception as error:
            emit({"status": "error", "error": repr(error)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--video")
    parser.add_argument("--out")
    parser.add_argument("--category", choices=["robot"], default="robot")
    parser.add_argument("--fps", type=float, default=15.0)
    arguments = parser.parse_args()
    if arguments.serve:
        serve()
        return
    if not arguments.video or not arguments.out:
        parser.error("--video and --out are required outside --serve")
    report = process_video(
        predictor=load_predictor(),
        video=Path(arguments.video),
        output=Path(arguments.out),
        category=arguments.category,
        fps=arguments.fps,
    )
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
