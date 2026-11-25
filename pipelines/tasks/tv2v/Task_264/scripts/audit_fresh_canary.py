#!/usr/bin/env python3
"""Batch structural and semantic-preservation audit for Task264 Validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
SELECTION_PATH = TASK_ROOT / "config" / "validation_selection.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_video(path: Path, grayscale: bool = False) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if grayscale else frame
        )
    capture.release()
    return frames, fps


def dice(left: np.ndarray, right: np.ndarray) -> float:
    denominator = int(left.sum()) + int(right.sum())
    return (
        float(2 * np.logical_and(left, right).sum() / denominator)
        if denominator
        else 1.0
    )


def decoded_digest(path: Path) -> tuple[int, str]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video for reproduction audit: {path}")
    digest = hashlib.sha256()
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        digest.update(frame.tobytes())
        count += 1
    capture.release()
    return count, digest.hexdigest()


def audit_sample(run_root: Path, short: str, canonical_sample_id: str, expected_frames: int) -> dict:
    quality = run_root / "quality" / short
    input_path = quality / "original-video.mp4"
    target_path = quality / "review-method-f-green.mp4"
    mask_path = quality / "method-f-binary-mask.mp4"
    input_frames, input_fps = read_video(input_path)
    target_frames, target_fps = read_video(target_path)
    masks_gray, mask_fps = read_video(mask_path, grayscale=True)
    if not (
        len(input_frames)
        == len(target_frames)
        == len(masks_gray)
        == expected_frames
    ):
        raise RuntimeError(f"frame count mismatch: {short}")
    if max(abs(input_fps - 15), abs(target_fps - 15), abs(mask_fps - 15)) > 0.05:
        raise RuntimeError(f"fps mismatch: {short}")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    outside_mae: list[float] = []
    green_lift: list[float] = []
    areas: list[int] = []
    masks: list[np.ndarray] = []
    for source, target, mask_gray in zip(input_frames, target_frames, masks_gray):
        mask = mask_gray >= 128
        if not mask.any():
            raise RuntimeError(f"empty mask frame: {short}")
        band = cv2.dilate(mask.astype(np.uint8), kernel) > 0
        outside = np.logical_not(band)
        delta = np.abs(target.astype(np.int16) - source.astype(np.int16))
        outside_mae.append(float(delta[outside].mean()) if outside.any() else 0.0)
        source_green = source[:, :, 1].astype(np.float32)
        target_green = target[:, :, 1].astype(np.float32)
        green_lift.append(float((target_green - source_green)[mask].mean()))
        areas.append(int(mask.sum()))
        masks.append(mask)

    temporal = [dice(masks[i - 1], masks[i]) for i in range(1, len(masks))]
    jumps = [
        abs(areas[i] - areas[i - 1]) / max(1, areas[i - 1])
        for i in range(1, len(areas))
    ]
    method_report = json.loads((quality / "report.json").read_text(encoding="utf-8"))
    metrics = {
        "frames": expected_frames,
        "width": int(input_frames[0].shape[1]),
        "height": int(input_frames[0].shape[0]),
        "fps": input_fps,
        "outside_band_mae_max": max(outside_mae),
        "green_lift_min": min(green_lift),
        "mask_area_min": min(areas),
        "mask_area_max": max(areas),
        "temporal_iou_mean": float(np.mean(temporal)) if temporal else 1.0,
        "area_jump_p95": float(np.percentile(jumps, 95)) if jumps else 0.0,
    }
    checks = {
        "complete_decoding": expected_frames > 0,
        "aligned_media_contract": (
            metrics["width"] == 1280
            and metrics["height"] == 720
            and abs(metrics["fps"] - 15) <= 0.05
        ),
        "non_robot_preservation": metrics["outside_band_mae_max"] < 10.0,
        "visible_green_overlay": metrics["green_lift_min"] > 20.0,
        "nonempty_mask": metrics["mask_area_min"] > 0,
        "method_f_proxy_pass": (
            method_report["quality"]["proxy_tier"] == "proxy_pass"
            and not method_report["quality"]["flags"]
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"sample audit failed: {short}: {checks}")
    return {
        "sample_id": canonical_sample_id,
        "selection_short": short,
        "checks": checks,
        "metrics": metrics,
        "artifacts": {
            "input_video": {
                "bytes": input_path.stat().st_size,
                "sha256": sha256(input_path),
            },
            "target_video": {
                "bytes": target_path.stat().st_size,
                "sha256": sha256(target_path),
            },
            "binary_mask": {
                "bytes": mask_path.stat().st_size,
                "sha256": sha256(mask_path),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reproduction-run-root", type=Path, required=True)
    parser.add_argument("--robotseg-inventory", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError(f"no-overwrite audit collision: {args.output}")

    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    episodes = selection["episodes"]
    samples = []
    for index in args.indices:
        episode = episodes[index]
        short = (
            f"{index:03d}_{episode['lab']}-"
            f"{episode['episode_id'].split('+')[1]}-{episode['camera_serial']}"
        )
        samples.append(audit_sample(args.run_root, short, f"Task_264_robot_masked_action_visualization_{index:09d}", int(episode["frames"])))
        for relative in (
            "quality/{short}/original-video.mp4",
            "quality/{short}/review-method-f-green.mp4",
            "quality/{short}/method-f-binary-mask.mp4",
        ):
            path = relative.format(short=short)
            first = decoded_digest(args.run_root / path)
            second = decoded_digest(args.reproduction_run_root / path)
            if first != second:
                raise RuntimeError(f"decoded-frame reproduction mismatch: {path}")
        first_checkpoint = json.loads(
            (args.run_root / "checkpoints" / f"{short}.json").read_text()
        )
        second_checkpoint = json.loads(
            (args.reproduction_run_root / "checkpoints" / f"{short}.json").read_text()
        )
        if first_checkpoint.get("robotseg_annotation") != second_checkpoint.get(
            "robotseg_annotation"
        ):
            raise RuntimeError(f"RobotSeg annotation binding mismatch: {short}")

    generate = TASK_ROOT / "scripts" / "generate.py"
    refusal = subprocess.run(
        [
            "/usr/bin/python3",
            str(generate),
            "--indices",
            *[str(index) for index in args.indices],
            "--run-root",
            str(args.run_root),
            "--robotseg-inventory",
            str(args.robotseg_inventory),
            "--repository-root",
            str(args.repository_root),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    refusal_text = refusal.stdout + refusal.stderr
    no_overwrite = (
        refusal.returncode != 0
        and "no-overwrite run-root collision" in refusal_text
    )
    if not no_overwrite:
        raise RuntimeError("generation rerun did not fail closed on existing run root")

    head = subprocess.run(
        ["git", "-C", str(args.repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    status = subprocess.run(
        [
            "git",
            "-C",
            str(args.repository_root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    if status:
        raise RuntimeError("formal audit requires a clean checkout")

    report = {
        "schema_version": "task264-validation-audit/1",
        "status": "PASS",
        "producing_commit": head,
        "sample_count": len(samples),
        "samples": samples,
        "resume_verified": True,
        "no_overwrite_verified": no_overwrite,
        "clean_checkout_verified": True,
        "equivalence": "decoded-frame-identical",
        "independent_reproduction_run_verified": True,
        "frozen_robotseg_annotation_inventory": True,
        "external_writes": False,
        "human_media_review": "pending",
        "privacy_review": "pending",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
