#!/usr/bin/env python3
"""Persistent, artifact-minimal Genesis projection for frozen Method F."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2  # noqa: E402
import genesis as gs  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

GRIPPER_URDF = Path(
    "/data/task264/method-f-assets/"
    "e0a2124b9d52967e760d229f585923b969875b1379443d4d3411160055ad744f/"
    "robotiq-fast-canary.urdf"
)
GRIPPER_SHA256 = "e0a2124b9d52967e760d229f585923b969875b1379443d4d3411160055ad744f"
PANDA_MJCF = Path(
    "/data/task261/third_party/"
    "droid-33ae6a67274f36d2e29525b86f23a56616ef43a7/"
    "droid/robot_ik/franka/panda.xml"
)
RESULT_PREFIX = "TASK264_WORKER_RESULT "


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encoder(path: Path, width: int, height: int, fps: float):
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
            "-s:v",
            f"{width}x{height}",
            "-r",
            f"{fps:.8f}",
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
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def close_writer(process: subprocess.Popen) -> None:
    if process.stdin is None:
        raise RuntimeError("ffmpeg stdin is unavailable")
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg writer failed")


def process_item(item: str, root: Path, output: Path) -> dict[str, Any]:
    started = time.monotonic()
    if output.exists():
        raise RuntimeError(f"exists {output}")
    if sha256(GRIPPER_URDF) != GRIPPER_SHA256:
        raise RuntimeError("frozen Method F gripper URDF identity mismatch")
    output.mkdir(parents=True)

    inventory = json.loads((root / "inventory.json").read_text())
    xyz_rpy = np.asarray(inventory["cam2base_extrinsics_xyz_rpy"], dtype=float)
    camera_rotation = Rotation.from_euler("xyz", xyz_rpy[3:]).as_matrix()
    camera_position = xyz_rpy[:3]
    camera_forward = camera_rotation @ np.array([0.0, 0.0, 1.0])
    camera_up = camera_rotation @ np.array([0.0, -1.0, 0.0])
    fx, cx, fy, cy = inventory["intrinsics"]["cameraMatrix"]
    width = int(inventory["intrinsics"]["width"])
    height = int(inventory["intrinsics"]["height"])
    fov = math.degrees(2 * math.atan(height / (2 * fy)))
    principal_shift = np.float32(
        [[1, 0, float(cx - width / 2)], [0, 1, float(cy - height / 2)]]
    )
    states = [
        index
        for start, stop in inventory["keep_ranges"]
        for index in range(start, stop)
    ]
    with h5py.File(root / "source/trajectory.h5", "r") as trajectory:
        joints = np.asarray(trajectory["observation/robot_state/joint_positions"])[
            states, :7
        ]
        gripper_positions = np.asarray(
            trajectory["observation/robot_state/gripper_position"]
        ).reshape(-1)[states]

    original = cv2.VideoCapture(str(root / "original-video.mp4"))
    robotseg = cv2.VideoCapture(str(root / "robotseg/robot/binary-mask.mp4"))
    frame_count = int(original.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = 15.0
    if frame_count != len(states):
        raise RuntimeError(f"state mismatch {frame_count} {len(states)}")

    paths = {
        "panda_mask": output / "genesis-panda-mask.mp4",
        "gripper_mask": output / "genesis-gripper-mask.mp4",
    }
    writers = {
        name: encoder(path, width, height, fps) for name, path in paths.items()
    }

    scene = gs.Scene(
        show_viewer=False,
        renderer=gs.renderers.Rasterizer(),
        vis_options=gs.options.VisOptions(segmentation_level="entity"),
    )
    panda = scene.add_entity(
        morph=gs.morphs.MJCF(file=str(PANDA_MJCF)),
        surface=gs.surfaces.Default(color=(1, 1, 1, 1), roughness=1),
    )
    gripper = scene.add_entity(
        morph=gs.morphs.URDF(
            file=str(GRIPPER_URDF), fixed=False, merge_fixed_links=False
        ),
        surface=gs.surfaces.Default(color=(1, 1, 1, 1), roughness=1),
    )
    camera = scene.add_camera(
        res=(width, height),
        pos=tuple(camera_position),
        lookat=tuple(camera_position + camera_forward),
        up=tuple(camera_up),
        fov=fov,
        GUI=False,
    )
    scene.build()

    statistics: list[tuple[int, int, int, int, int, int]] = []
    try:
        for index in range(frame_count):
            ok_original, _frame = original.read()
            ok_robotseg, robotseg_frame = robotseg.read()
            if not ok_original or not ok_robotseg:
                raise RuntimeError(f"decode {index}")
            robot_mask = cv2.cvtColor(
                robotseg_frame, cv2.COLOR_BGR2GRAY
            ) >= 128
            panda.set_qpos(joints[index].astype(np.float32))
            link = panda.get_link("panda_link8")
            link_position = link.get_pos().detach().cpu().numpy()
            link_quaternion = link.get_quat().detach().cpu().numpy()
            rotation = Rotation.from_quat(
                [
                    link_quaternion[1],
                    link_quaternion[2],
                    link_quaternion[3],
                    link_quaternion[0],
                ]
            ).as_matrix()
            quaternion_xyzw = Rotation.from_matrix(rotation).as_quat()
            quaternion_wxyz = np.asarray(
                [
                    quaternion_xyzw[3],
                    quaternion_xyzw[0],
                    quaternion_xyzw[1],
                    quaternion_xyzw[2],
                ],
                dtype=np.float32,
            )
            position = 0.8 * (1 - np.clip(gripper_positions[index], 0, 1))
            finger_values = np.asarray(
                [position, -position, position, position, -position, position],
                dtype=np.float32,
            )
            gripper.set_qpos(
                np.concatenate(
                    [link_position, quaternion_wxyz, finger_values]
                ).astype(np.float32)
            )
            _rgb, _depth, segmentation, _normal = camera.render(
                rgb=False,
                depth=False,
                segmentation=True,
                normal=False,
                force_render=True,
            )
            segmentation = np.asarray(segmentation)
            geometry_mask = cv2.warpAffine(
                (segmentation != 0).astype(np.uint8),
                principal_shift,
                (width, height),
                flags=cv2.INTER_NEAREST,
            ) > 0
            panda_mask = cv2.warpAffine(
                (segmentation == (panda.idx + 1)).astype(np.uint8),
                principal_shift,
                (width, height),
                flags=cv2.INTER_NEAREST,
            ) > 0
            gripper_mask = cv2.warpAffine(
                (segmentation == (gripper.idx + 1)).astype(np.uint8),
                principal_shift,
                (width, height),
                flags=cv2.INTER_NEAREST,
            ) > 0
            encoded = {
                "panda_mask": cv2.cvtColor(
                    panda_mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR
                ),
                "gripper_mask": cv2.cvtColor(
                    gripper_mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR
                ),
            }
            for name, image in encoded.items():
                if writers[name].stdin is None:
                    raise RuntimeError("ffmpeg stdin is unavailable")
                writers[name].stdin.write(image.tobytes())
            intersection = int(np.logical_and(robot_mask, geometry_mask).sum())
            statistics.append(
                (
                    int(robot_mask.sum()),
                    int(geometry_mask.sum()),
                    int(panda_mask.sum()),
                    int(gripper_mask.sum()),
                    intersection,
                    int(np.logical_and(geometry_mask, ~robot_mask).sum()),
                )
            )
    finally:
        original.release()
        robotseg.release()
        for writer in writers.values():
            close_writer(writer)

    values = np.asarray(statistics, dtype=np.float64)
    report = {
        "schema_version": "task264-method-f-genesis/2",
        "state": "review_only",
        "item": item,
        "frames": frame_count,
        "fps": fps,
        "execution_profile": "method-f-required-artifacts-only",
        "genesis": {
            "version": "1.3.3",
            "renderer": "Rasterizer",
            "segmentation_level": "entity",
            "panda": "Genesis MJCF entity",
            "robotiq": (
                "Genesis URDF entity with converted OBJ meshes and valid "
                "render-only inertials"
            ),
            "camera": "DROID calibrated intrinsics and cam2base pose",
            "gripper_mount_policy": "fixed global physical adapter transform",
            "gripper_mount_yaw_deg": 0.0,
            "per_video_parameter_tuning": False,
        },
        "metrics": {
            "mean_robotseg_pixels": float(values[:, 0].mean()),
            "mean_genesis_pixels": float(values[:, 1].mean()),
            "mean_panda_pixels": float(values[:, 2].mean()),
            "mean_robotiq_pixels": float(values[:, 3].mean()),
            "mean_genesis_precision_against_robotseg": float(
                np.mean(values[:, 4] / np.maximum(1, values[:, 1]))
            ),
            "mean_genesis_added_pixels": float(values[:, 5].mean()),
        },
        "limitations": [
            "Genesis geometry has no real-scene depth, so it can appear through real occluders.",
            "URDF does not contain cables.",
        ],
        "outputs": {},
        "seconds": time.monotonic() - started,
    }
    for name, path in paths.items():
        report["outputs"][name] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    del camera, gripper, panda, scene
    gc.collect()
    return report


def emit(value: dict[str, Any]) -> None:
    print(RESULT_PREFIX + json.dumps(value, sort_keys=True), flush=True)


def serve() -> None:
    gs.init(backend=gs.gpu, logging_level="warning")
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("command") == "stop":
            emit({"status": "stopped"})
            return
        try:
            report = process_item(
                item=request["item"],
                root=Path(request["root"]),
                output=Path(request["output"]),
            )
            emit({"status": "ok", "report": report})
        except Exception as error:
            emit({"status": "error", "error": repr(error)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("item", nargs="?")
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--serve", action="store_true")
    arguments = parser.parse_args()
    if arguments.serve:
        serve()
        return
    if arguments.item is None or arguments.root is None or arguments.output is None:
        parser.error("item, root, and output are required outside --serve")
    gs.init(backend=gs.gpu, logging_level="warning")
    report = process_item(arguments.item, arguments.root, arguments.output)
    print(json.dumps(report["metrics"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
