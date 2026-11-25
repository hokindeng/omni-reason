#!/usr/bin/env python3
"""Frozen Method F fusion for Task264 teacher generation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

FROZEN_EXPERIMENT_RUN_ID = (
    "36e31a3bfad2cdb02876dcfe51818c90f2c941e799a67bc5772cb17f60fee55d"
)
PARAMETERS = {
    "body_core_erosion_px": 3,
    "gripper_core_erosion_px": 1,
    "shell_support_px": 10,
    "visual_detail_px": 45,
}
_DILATION_KERNELS: dict[int, np.ndarray] = {}
_EROSION_KERNELS: dict[int, np.ndarray] = {}


def open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    return capture


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel = _DILATION_KERNELS.setdefault(
        radius, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    )
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel = _EROSION_KERNELS.setdefault(
        radius,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        ),
    )
    return cv2.erode(mask.astype(np.uint8), kernel) > 0


def component_core(
    mask: np.ndarray, radius: int, fallback_radius: int = 2
) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    output = np.zeros_like(mask)
    for component in range(1, count):
        if int(stats[component, cv2.CC_STAT_AREA]) < 8:
            continue
        x = int(stats[component, cv2.CC_STAT_LEFT])
        y = int(stats[component, cv2.CC_STAT_TOP])
        width = int(stats[component, cv2.CC_STAT_WIDTH])
        height = int(stats[component, cv2.CC_STAT_HEIGHT])
        margin = radius + fallback_radius + 2
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(mask.shape[1], x + width + margin)
        y1 = min(mask.shape[0], y + height + margin)
        region = labels[y0:y1, x0:x1] == component
        inner = erode(region, radius)
        if inner.any():
            output[y0:y1, x0:x1] |= inner
            continue
        distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        seed_y, seed_x = np.unravel_index(int(np.argmax(distance)), distance.shape)
        seed = np.zeros_like(region)
        seed[seed_y, seed_x] = True
        output[y0:y1, x0:x1] |= np.logical_and(
            dilate(seed, fallback_radius), region
        )
    return output


def fuse_frame(
    geometry: np.ndarray, gripper: np.ndarray, robot: np.ndarray
) -> np.ndarray:
    """The exact frozen Method F mask rule; no per-video parameters."""
    gripper_zone = dilate(gripper, 3)
    body = np.logical_and(geometry, np.logical_not(gripper_zone))
    protected = np.logical_or(
        component_core(body, PARAMETERS["body_core_erosion_px"]),
        component_core(
            gripper, PARAMETERS["gripper_core_erosion_px"], fallback_radius=1
        ),
    )
    supported_shell = np.logical_and(
        geometry, dilate(robot, PARAMETERS["shell_support_px"])
    )
    visual_detail = np.logical_and(
        robot, dilate(geometry, PARAMETERS["visual_detail_px"])
    )
    return np.logical_or.reduce([protected, supported_shell, visual_detail])


def iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 1.0


def tint(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = frame.copy()
    green = np.zeros_like(frame)
    green[:, :, 1] = 255
    output[mask] = (0.45 * output[mask] + 0.55 * green[mask]).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)
    return output


def encoder(path: Path, width: int, height: int, fps: float):
    return subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
            "-r", f"{fps:.8f}", "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ],
        stdin=subprocess.PIPE,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    item = sys.argv[1]
    work_root = Path(sys.argv[2])
    genesis_root = Path(sys.argv[3])
    result_root = Path(sys.argv[4])
    output = result_root / "results" / item
    if output.exists():
        raise RuntimeError(f"create-only collision: {output}")
    output.mkdir(parents=True)
    work = work_root / item
    genesis = genesis_root / item
    captures = {
        "frame": open_video(work / "original-video.mp4"),
        "robot": open_video(work / "robotseg/robot/binary-mask.mp4"),
        "panda": open_video(genesis / "genesis-panda-mask.mp4"),
        "gripper": open_video(genesis / "genesis-gripper-mask.mp4"),
    }
    frame_counts = {
        int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures.values()
    }
    if len(frame_counts) != 1 or not frame_counts or next(iter(frame_counts)) <= 0:
        raise RuntimeError(f"frame-count mismatch for {item}: {frame_counts}")
    frame_count = next(iter(frame_counts))
    fps_values = {
        name: float(capture.get(cv2.CAP_PROP_FPS) or 15.0)
        for name, capture in captures.items()
    }
    fps = fps_values["frame"]
    if any(abs(fps - value) > 0.05 for value in fps_values.values()):
        raise RuntimeError(f"fps mismatch for {item}")
    width = int(captures["frame"].get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(captures["frame"].get(cv2.CAP_PROP_FRAME_HEIGHT))
    paths = {
        "overlay": output / "review-method-f-green.mp4",
        "mask": output / "method-f-binary-mask.mp4",
        "gray": output / "method-f-masked-video-gray.mp4",
    }
    writers = {name: encoder(path, width, height, fps) for name, path in paths.items()}
    sample_indices = set(np.linspace(0, frame_count - 1, 6).round().astype(int))
    thumbnails = []
    areas: list[int] = []
    temporal: list[float] = []
    gripper_recall: list[float] = []
    robot_ious: list[float] = []
    outside_support: list[float] = []
    previous_mask: np.ndarray | None = None
    try:
        for index in range(frame_count):
            decoded = {name: capture.read() for name, capture in captures.items()}
            if not all(ok for ok, _image in decoded.values()):
                raise RuntimeError(f"decode mismatch for {item} at frame {index}")
            frame = decoded["frame"][1]
            robot = cv2.cvtColor(decoded["robot"][1], cv2.COLOR_BGR2GRAY) >= 128
            panda = cv2.cvtColor(decoded["panda"][1], cv2.COLOR_BGR2GRAY) >= 128
            gripper = (
                cv2.cvtColor(decoded["gripper"][1], cv2.COLOR_BGR2GRAY) >= 128
            )
            geometry = np.logical_or(panda, gripper)
            mask = fuse_frame(geometry, gripper, robot)
            area = int(mask.sum())
            areas.append(area)
            if previous_mask is not None:
                temporal.append(iou(previous_mask, mask))
            previous_mask = mask
            if gripper.any():
                gripper_recall.append(
                    float(np.logical_and(mask, gripper).sum() / max(1, gripper.sum()))
                )
            robot_ious.append(iou(mask, robot))
            outside_support.append(
                float(
                    np.logical_and(mask, np.logical_not(dilate(robot, 12))).sum()
                    / max(1, area)
                )
            )
            overlay = tint(frame, mask)
            gray = np.full_like(frame, 128)
            gray[mask] = frame[mask]
            encoded = {
                "overlay": overlay,
                "mask": cv2.cvtColor(
                    mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR
                ),
                "gray": gray,
            }
            for name, image in encoded.items():
                if writers[name].stdin is None:
                    raise RuntimeError("ffmpeg stdin is unavailable")
                writers[name].stdin.write(image.tobytes())
            if index in sample_indices:
                thumbnail = cv2.resize(overlay, (640, 360))
                cv2.putText(
                    thumbnail,
                    f"{item} frame {index}",
                    (12, 340),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                thumbnails.append(thumbnail)
        if any(capture.read()[0] for capture in captures.values()):
            raise RuntimeError(f"unexpected trailing frames for {item}")
    finally:
        for capture in captures.values():
            capture.release()
        for process in writers.values():
            if process.stdin is not None:
                process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed for {item}")

    area_values = np.asarray(areas, dtype=np.float64)
    jumps = np.abs(np.diff(area_values)) / np.maximum(1.0, area_values[:-1])
    metrics = {
        "empty_frames": int(np.sum(area_values == 0)),
        "mean_coverage": float(np.mean(area_values / (height * width))),
        "mean_temporal_iou": float(np.mean(temporal)) if temporal else 1.0,
        "p95_area_jump": float(np.percentile(jumps, 95)) if len(jumps) else 0.0,
        "mean_gripper_geometry_recall": (
            float(np.mean(gripper_recall)) if gripper_recall else 1.0
        ),
        "mean_robot_iou": float(np.mean(robot_ious)),
        "mean_outside_robot_support_ratio": float(np.mean(outside_support)),
    }
    flags = []
    severe = []
    if metrics["mean_temporal_iou"] < 0.78:
        flags.append("low_temporal_consistency")
    if metrics["p95_area_jump"] > 0.42:
        flags.append("large_area_jump")
    if metrics["mean_gripper_geometry_recall"] < 0.90:
        flags.append("low_gripper_geometry_recall")
    if (
        metrics["empty_frames"]
        or metrics["mean_temporal_iou"] < 0.60
        or metrics["p95_area_jump"] > 0.80
    ):
        severe.append("unsafe_proxy")
    tier = "quarantine" if severe else "review" if flags else "proxy_pass"

    sheet = np.vstack([
        np.hstack(thumbnails[:2]), np.hstack(thumbnails[2:4]), np.hstack(thumbnails[4:6])
    ])
    cv2.imwrite(str(output / "review-keyframes.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

    report = {
        "schema_version": "task264-method-f/1",
        "state": "review_only_not_training_promoted",
        "item": item,
        "frames": frame_count,
        "fps": fps,
        "method": "Genesis protected body/gripper core plus RobotSeg-supported shell and nearby visual detail",
        "frozen_experiment_run_id": FROZEN_EXPERIMENT_RUN_ID,
        "parameters": PARAMETERS,
        "per_video_parameter_tuning": False,
        "sam3_used": False,
        "metrics": metrics,
        "quality": {"proxy_tier": tier, "flags": flags, "severe": severe},
        "limitations": [
            "Machine proxy QC is not pixel ground truth.",
            "Genesis geometry has no real-scene depth occlusion model.",
            "Attached cables depend on nearby RobotSeg visual detail.",
        ],
        "outputs": {},
    }
    for name, path in paths.items():
        report["outputs"][name] = {
            "path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)
        }
    keyframes = output / "review-keyframes.jpg"
    report["outputs"]["keyframes"] = {
        "path": str(keyframes), "bytes": keyframes.stat().st_size, "sha256": sha256(keyframes)
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"item": item, "proxy_tier": tier, "flags": flags, "metrics": metrics}), flush=True)


if __name__ == "__main__":
    main()
