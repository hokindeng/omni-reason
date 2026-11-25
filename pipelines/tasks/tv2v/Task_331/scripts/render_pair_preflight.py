#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from isaaclab.app import AppLauncher


ROLE_COLORS_HEX = {
    "neutral": "#F2F2F2",
    "tool": "#E69F00",
    "target": "#56B4E9",
}
SCENE_COLORS_HEX = {
    "background": "#181818",
    "unlabelled": "#8A8A8A",
    "robot": "#B8B8B8",
    "ground": "#2B2B2B",
}
SEMANTIC_CLASSES = ("background", "unlabelled", "robot", "ground", "tool", "target")
SEMANTIC_CLASS_INDEX = {label: index for index, label in enumerate(SEMANTIC_CLASSES)}
APP_RENDERER = "RaytracedLighting"
RENDERER_MODE = "semantic_segmentation"
SEGMENTATION_ANNOTATOR = "semantic_segmentation"
SEMANTIC_LABEL_TYPE = "class"
CAMERA_VECTOR = (-1.0, 1.0, 0.70)
CAMERA_DISTANCE_FACTOR = 1.40
CAMERA_PADDING_M = 0.18
CAMERA_MIN_DISTANCE_M = 0.55
MIN_ROLE_PIXELS = 500
MIN_VISIBLE_FRAME_FRACTION = 0.80
DUAL_HAND_ROBOT_NAME = "sharpa_wave"


def normalized(values: Sequence[float], *, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must be a finite XYZ vector")
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError(f"{label} must be non-zero")
    return vector / norm


def fixed_camera(points: np.ndarray) -> dict[str, Any]:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("camera points must be a finite Nx3 array")
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    center = 0.5 * (lo + hi)
    extent = max(float(np.linalg.norm(hi - lo)), 0.20)
    distance = max(
        CAMERA_MIN_DISTANCE_M,
        CAMERA_DISTANCE_FACTOR * extent + CAMERA_PADDING_M,
    )
    eye = center + distance * normalized(CAMERA_VECTOR, label="camera vector")
    return {
        "eye": eye,
        "lookat": center,
        "distance_m": distance,
        "extent_m": extent,
        "bounds_min": lo,
        "bounds_max": hi,
    }


def rgb8(color: str) -> np.ndarray:
    return np.asarray(
        [int(color[index : index + 2], 16) for index in (1, 3, 5)],
        dtype=np.uint8,
    )


def visibility_summary(counts: list[int]) -> dict[str, float | int]:
    values = np.asarray(counts, dtype=np.int64)
    visible = values >= MIN_ROLE_PIXELS
    return {
        "minimum_pixels": int(values.min()),
        "median_pixels": int(np.median(values)),
        "maximum_pixels": int(values.max()),
        "visible_frame_count": int(visible.sum()),
        "visible_frame_fraction": float(visible.mean()),
    }


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser()
parser.add_argument("--motion-file", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--mode", choices=("neutral", "semantic"), required=True)
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.rendering_mode = "performance"

app_launcher = AppLauncher(args, renderer=APP_RENDERER)
simulation_app = app_launcher.app
print("TASK331_CHECKPOINT app_launcher_ready", flush=True)

import imageio.v3 as iio
import imageio_ffmpeg
import carb
import isaaclab.sim as sim_utils
import omni.usd
import pyarrow.parquet as pq
import torch
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils import configclass
from isaacsim.core.utils.semantics import add_labels
from robotic_grounding.tasks.scene_utils import SceneConfig, apply_scene_robot
from robotic_grounding.tasks.scene_utils.replay_data import (
    DualHandTrajectory,
    load_replay_trajectory,
)
from robotic_grounding.tasks.scene_utils.scene_viewer_env_cfg import SceneViewerEnvCfg


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def disable_gravity(cfg: Any) -> Any:
    spawn = getattr(cfg, "spawn", None)
    rigid_props = getattr(spawn, "rigid_props", None)
    if spawn is None or rigid_props is None:
        return cfg
    return cfg.replace(
        spawn=spawn.replace(rigid_props=rigid_props.replace(disable_gravity=True))
    )


def with_semantic_label(cfg: Any, label: str) -> Any:
    spawn = getattr(cfg, "spawn", None)
    if spawn is None:
        raise RuntimeError(f"cannot label asset config without spawn settings: {label}")
    return cfg.replace(
        spawn=spawn.replace(semantic_tags=[(SEMANTIC_LABEL_TYPE, label)])
    )


@configclass
class PairReplayEnvCfg(SceneViewerEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.motion_file is None:
            raise RuntimeError("Task_331 replay requires a motion file")
        # SceneViewerEnvCfg only infers a robot from partition paths such as
        # ``robot_name=...``.  Immutable TACO motions are standalone parquet
        # objects, while their replay columns still describe the registered
        # Sharpa Wave dual hands.  Add that exact registry model explicitly.
        scene_config = SceneConfig.from_motion_file(self.motion_file)
        if scene_config.robot_name not in (None, DUAL_HAND_ROBOT_NAME):
            raise RuntimeError(f"unexpected dual-hand robot: {scene_config.robot_name}")
        scene_config.robot_name = DUAL_HAND_ROBOT_NAME
        apply_scene_robot(self, scene_config, static=True)
        self.events.setup_collision_groups.params[
            "disable_robot_to_object_collisions"
        ] = True
        self.events.setup_collision_groups.params[
            "disable_robot_to_fixed_object_collisions"
        ] = True
        object_names = self.events.setup_collision_groups.params.get("object_names", [])
        for name in object_names:
            obj_cfg = getattr(self.scene, name, None)
            if obj_cfg is None:
                continue
            spawn = getattr(obj_cfg, "spawn", None)
            rigid_props = getattr(spawn, "rigid_props", None)
            collision_props = getattr(spawn, "collision_props", None)
            if spawn is None or rigid_props is None:
                continue
            if isinstance(obj_cfg, ArticulationCfg):
                setattr(
                    self.scene,
                    name,
                    with_semantic_label(
                        obj_cfg.replace(
                            spawn=spawn.replace(
                                rigid_props=rigid_props.replace(disable_gravity=True)
                            )
                        ),
                        name,
                    ),
                )
                continue
            new_rigid_props = rigid_props.replace(
                disable_gravity=True,
                kinematic_enabled=True,
            )
            if collision_props is not None:
                spawn = spawn.replace(
                    rigid_props=new_rigid_props,
                    collision_props=collision_props.replace(collision_enabled=False),
                )
            else:
                spawn = spawn.replace(rigid_props=new_rigid_props)
            setattr(
                self.scene,
                name,
                with_semantic_label(obj_cfg.replace(spawn=spawn), name),
            )
        if hasattr(self.scene, "right_robot"):
            self.scene.right_robot = with_semantic_label(
                disable_gravity(self.scene.right_robot), "robot"
            )
        if hasattr(self.scene, "left_robot"):
            self.scene.left_robot = with_semantic_label(
                disable_gravity(self.scene.left_robot), "robot"
            )


def joint_reorder(
    source_names: list[str], sim_names: list[str], device: torch.device
) -> torch.Tensor | None:
    if source_names == sim_names:
        return None
    lookup = {name: index for index, name in enumerate(sim_names)}
    missing = [name for name in source_names if name not in lookup]
    if missing:
        raise RuntimeError(f"missing simulation joints: {missing}")
    return torch.tensor(
        [lookup[name] for name in source_names], dtype=torch.long, device=device
    )


def write_hand(
    robot: Any,
    position: torch.Tensor,
    orientation: torch.Tensor,
    joints: torch.Tensor,
    env_origins: torch.Tensor,
    sim_names: list[str],
    reorder: torch.Tensor | None,
    device: torch.device,
) -> None:
    root_pose = torch.cat(
        [(position.unsqueeze(0) + env_origins), orientation.unsqueeze(0)], dim=-1
    )
    robot.write_root_pose_to_sim(root_pose)
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=device))
    source = joints.unsqueeze(0)
    if reorder is None:
        sim_joints = source
    else:
        sim_joints = torch.zeros(1, len(sim_names), device=device)
        sim_joints[:, reorder] = source
    robot.write_joint_state_to_sim(sim_joints, torch.zeros_like(sim_joints))


def unique_env_prim(name: str) -> Any:
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("USD stage is unavailable")
    matches = [
        prim
        for prim in stage.Traverse()
        if prim.GetName() == name
        and str(prim.GetPath()).startswith("/World/envs/env_0/")
    ]
    if len(matches) != 1:
        paths = [str(prim.GetPath()) for prim in matches]
        raise RuntimeError(f"expected one {name} prim, found {paths}")
    return matches[0]


def apply_semantic_labels(object_names: list[str]) -> dict[str, str]:
    """Label scene roots so the integer ID buffer carries stable semantic roles."""

    if object_names != ["tool", "target"]:
        raise RuntimeError(f"unexpected semantic object order: {object_names}")
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("USD stage is unavailable")
    bindings: dict[str, str] = {}
    for binding_name, prim_name, label in (
        ("tool", "tool", "tool"),
        ("target", "target", "target"),
        ("right_robot", "RightRobot", "robot"),
        ("left_robot", "LeftRobot", "robot"),
    ):
        prim = unique_env_prim(prim_name)
        add_labels(prim, labels=[label], instance_name=SEMANTIC_LABEL_TYPE)
        bindings[binding_name] = str(prim.GetPath())
    ground = stage.GetPrimAtPath("/World/ground")
    if not ground.IsValid():
        raise RuntimeError("ground prim is unavailable")
    add_labels(ground, labels=["ground"], instance_name=SEMANTIC_LABEL_TYPE)
    bindings["ground"] = str(ground.GetPath())
    return bindings


def semantic_class_for_labels(labels: Any) -> str:
    if isinstance(labels, dict):
        value = labels.get(SEMANTIC_LABEL_TYPE, "UNLABELLED")
    else:
        value = labels
    if not isinstance(value, str):
        return "unlabelled"
    tokens = {token.strip().lower() for token in value.split(",") if token.strip()}
    for label in ("tool", "target", "robot", "ground"):
        if label in tokens:
            return label
    if "background" in tokens:
        return "background"
    return "unlabelled"


def class_index_frame(annotation: dict[str, Any]) -> tuple[np.ndarray, dict[str, int]]:
    ids = np.asarray(annotation.get("data"))
    if ids.ndim == 3 and ids.shape[2] == 1:
        ids = ids[:, :, 0]
    if ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer):
        raise RuntimeError(f"unexpected semantic ID buffer: {ids.shape} {ids.dtype}")
    info = annotation.get("info")
    labels_by_id = info.get("idToLabels") if isinstance(info, dict) else None
    if not isinstance(labels_by_id, dict):
        raise RuntimeError("semantic annotator returned no idToLabels mapping")
    class_frame = np.full(ids.shape, SEMANTIC_CLASS_INDEX["unlabelled"], dtype=np.uint8)
    class_frame[ids == 0] = SEMANTIC_CLASS_INDEX["background"]
    for raw_id, labels in labels_by_id.items():
        try:
            semantic_id = int(raw_id)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"invalid semantic ID: {raw_id!r}") from error
        label = semantic_class_for_labels(labels)
        class_frame[ids == semantic_id] = SEMANTIC_CLASS_INDEX[label]
    counts = {
        role: int((class_frame == SEMANTIC_CLASS_INDEX[role]).sum())
        for role in ("tool", "target")
    }
    return class_frame, counts


def colorize_class_frame(class_frame: np.ndarray, mode: str) -> np.ndarray:
    palette = {
        "background": SCENE_COLORS_HEX["background"],
        "unlabelled": SCENE_COLORS_HEX["unlabelled"],
        "robot": SCENE_COLORS_HEX["robot"],
        "ground": SCENE_COLORS_HEX["ground"],
        "tool": ROLE_COLORS_HEX["neutral" if mode == "neutral" else "tool"],
        "target": ROLE_COLORS_HEX["neutral" if mode == "neutral" else "target"],
    }
    frame = np.empty(class_frame.shape + (3,), dtype=np.uint8)
    for label, index in SEMANTIC_CLASS_INDEX.items():
        frame[class_frame == index] = rgb8(palette[label])
    return frame


def main() -> None:
    print("TASK331_CHECKPOINT main_enter", flush=True)
    motion_path = Path(args.motion_file)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise RuntimeError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    frame_dir = output_dir / "frames"
    frame_dir.mkdir()
    print("TASK331_CHECKPOINT output_ready", flush=True)

    row = pq.read_table(motion_path).to_pylist()[0]
    print("TASK331_CHECKPOINT parquet_loaded", flush=True)
    object_names = list(row["object_body_names"])
    object_mesh_paths = list(row["object_mesh_paths"])
    object_asset_ids = []
    for mesh_path in object_mesh_paths:
        match = re.fullmatch(r"([0-9]{3})_cm\.obj", Path(mesh_path).name)
        if match is None:
            raise RuntimeError(f"unresolved object mesh asset: {mesh_path}")
        object_asset_ids.append(match.group(1))
    object_position_np = np.asarray(row["object_body_position"], dtype=np.float32)
    object_wxyz_np = np.asarray(row["object_body_wxyz"], dtype=np.float32)
    if object_position_np.ndim != 3 or object_position_np.shape[2] != 3:
        raise RuntimeError(f"bad object positions: {object_position_np.shape}")
    if object_wxyz_np.shape != object_position_np.shape[:2] + (4,):
        raise RuntimeError(f"bad object orientations: {object_wxyz_np.shape}")
    frame_count, object_count, _ = object_position_np.shape
    if len(object_names) != object_count:
        raise RuntimeError("object name count mismatch")
    fps = float(row["fps"])
    if fps <= 0 or not math.isfinite(fps):
        raise RuntimeError("invalid fps")

    replay = load_replay_trajectory(str(motion_path))
    print("TASK331_CHECKPOINT replay_loaded", flush=True)
    if not isinstance(replay, DualHandTrajectory):
        raise RuntimeError(
            f"expected dual-hand trajectory, got {type(replay).__name__}"
        )
    if replay.num_frames != frame_count or abs(float(replay.fps) - fps) > 1e-6:
        raise RuntimeError("robot/object timeline mismatch")

    points = [
        object_position_np.reshape(-1, 3),
        np.asarray(replay.right_wrist_position, dtype=np.float32).reshape(-1, 3),
        np.asarray(replay.left_wrist_position, dtype=np.float32).reshape(-1, 3),
    ]
    all_points = np.concatenate(points, axis=0).astype(np.float64)
    camera = fixed_camera(all_points)
    eye = np.asarray(camera["eye"], dtype=np.float64)
    center = np.asarray(camera["lookat"], dtype=np.float64)

    cfg = PairReplayEnvCfg(motion_file=str(motion_path))
    cfg.seed = 0
    print("TASK331_CHECKPOINT config_built", flush=True)
    cfg.scene.terrain = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.CuboidCfg(
            size=(6.0, 6.0, 0.05),
            semantic_tags=[(SEMANTIC_LABEL_TYPE, "ground")],
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.18, 0.18, 0.18),
                roughness=0.85,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.025)),
    )
    print("TASK331_CHECKPOINT local_ground_configured", flush=True)
    cfg.scene.num_envs = 1
    cfg.sim.dt = 1.0 / fps
    cfg.sim.render_interval = 1
    cfg.viewer.eye = tuple(float(value) for value in eye)
    cfg.viewer.lookat = tuple(float(value) for value in center)
    cfg.viewer.env_index = 0
    if hasattr(cfg.viewer, "resolution"):
        cfg.viewer.resolution = (args.width, args.height)
    cfg.scene.semantic_camera = CameraCfg(
        prim_path="/World/envs/env_.*/Task331SemanticCamera",
        update_period=0.0,
        height=args.height,
        width=args.width,
        data_types=[SEGMENTATION_ANNOTATOR],
        colorize_semantic_segmentation=False,
        semantic_filter=[SEMANTIC_LABEL_TYPE],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=1.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 10.0),
        ),
    )

    renderer_settings = carb.settings.get_settings()
    renderer_settings.set("/omni/replicator/captureOnPlay", False)
    print(
        "TASK331_CHECKPOINT renderer_settings "
        f"app_renderer={APP_RENDERER} mode={RENDERER_MODE} "
        f"annotator={SEGMENTATION_ANNOTATOR} colorize=false",
        flush=True,
    )

    print("TASK331_CHECKPOINT env_create_begin", flush=True)
    gym_env = ManagerBasedRLEnv(cfg=cfg, render_mode="rgb_array")
    print("TASK331_CHECKPOINT env_created", flush=True)
    gym_env.reset()
    print("TASK331_CHECKPOINT env_reset", flush=True)
    semantic_label_bindings = apply_semantic_labels(object_names)
    role_materials = {
        "tool": ROLE_COLORS_HEX["neutral" if args.mode == "neutral" else "tool"],
        "target": ROLE_COLORS_HEX["neutral" if args.mode == "neutral" else "target"],
    }
    print(
        "TASK331_CHECKPOINT semantic_labels "
        f"{json.dumps(semantic_label_bindings, sort_keys=True)}",
        flush=True,
    )
    env: ManagerBasedRLEnv = gym_env
    device = env.device
    env_origins = env.scene.env_origins
    scene_object_names = cfg.events.setup_collision_groups.params.get(
        "object_names", []
    )
    if list(scene_object_names) != object_names:
        raise RuntimeError(
            f"scene/parquet object order mismatch: {scene_object_names} != {object_names}"
        )
    objects = [env.scene[name] for name in scene_object_names]
    semantic_camera = env.scene["semantic_camera"]
    semantic_camera.set_world_poses_from_view(
        torch.tensor([eye], dtype=torch.float32, device=device),
        torch.tensor([center], dtype=torch.float32, device=device),
    )
    print("TASK331_CHECKPOINT semantic_camera_ready", flush=True)
    print("TASK331_CHECKPOINT scene_resolved", flush=True)

    right_robot = env.scene["right_robot"]
    left_robot = env.scene["left_robot"]
    right_sim_names = list(right_robot.joint_names)
    left_sim_names = list(left_robot.joint_names)
    right_reorder = joint_reorder(
        list(replay.right_joint_names), right_sim_names, device
    )
    left_reorder = joint_reorder(list(replay.left_joint_names), left_sim_names, device)

    right_position = torch.tensor(
        replay.right_wrist_position, dtype=torch.float32, device=device
    )
    left_position = torch.tensor(
        replay.left_wrist_position, dtype=torch.float32, device=device
    )
    right_wxyz = torch.tensor(
        replay.right_wrist_orientation, dtype=torch.float32, device=device
    )
    left_wxyz = torch.tensor(
        replay.left_wrist_orientation, dtype=torch.float32, device=device
    )
    right_joints = torch.tensor(
        replay.right_finger_joints, dtype=torch.float32, device=device
    )
    left_joints = torch.tensor(
        replay.left_finger_joints, dtype=torch.float32, device=device
    )
    object_position = torch.tensor(
        object_position_np, dtype=torch.float32, device=device
    )
    object_wxyz = torch.tensor(object_wxyz_np, dtype=torch.float32, device=device)

    def write_frame(frame_index: int) -> None:
        write_hand(
            right_robot,
            right_position[frame_index],
            right_wxyz[frame_index],
            right_joints[frame_index],
            env_origins,
            right_sim_names,
            right_reorder,
            device,
        )
        write_hand(
            left_robot,
            left_position[frame_index],
            left_wxyz[frame_index],
            left_joints[frame_index],
            env_origins,
            left_sim_names,
            left_reorder,
            device,
        )
        for object_index, obj in enumerate(objects):
            pose = torch.cat(
                [
                    object_position[frame_index, object_index].unsqueeze(0)
                    + env_origins,
                    object_wxyz[frame_index, object_index].unsqueeze(0),
                ],
                dim=-1,
            )
            obj.write_root_pose_to_sim(pose)
            obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=device))

    def camera_annotation() -> dict[str, Any]:
        semantic_output = semantic_camera.data.output.get(SEGMENTATION_ANNOTATOR)
        if semantic_output is None or semantic_output.shape[0] != 1:
            raise RuntimeError("semantic camera returned no single-camera output")
        info = semantic_camera.data.info
        if not isinstance(info, list) or len(info) != 1:
            raise RuntimeError(f"unexpected semantic camera info: {type(info).__name__}")
        segmentation_info = info[0].get(SEGMENTATION_ANNOTATOR)
        if not isinstance(segmentation_info, dict):
            raise RuntimeError("semantic camera returned no segmentation info")
        return {
            "data": semantic_output[0].detach().cpu().numpy(),
            "info": segmentation_info,
        }

    write_frame(0)
    for _ in range(8):
        env.sim.forward()
        env.sim.render()
        env.scene.update(dt=env.physics_dt)
    print("TASK331_CHECKPOINT semantic_camera_primed", flush=True)
    primed_annotation = camera_annotation()
    print(
        "TASK331_CHECKPOINT semantic_buffer_info "
        f"{json.dumps(primed_annotation['info'].get('idToLabels'), sort_keys=True)}",
        flush=True,
    )
    primed_class_frame, _ = class_index_frame(primed_annotation)
    if primed_class_frame.shape != (args.height, args.width):
        raise RuntimeError(
            "unexpected primed semantic resolution: "
            f"{primed_class_frame.shape} != {(args.height, args.width)}"
        )
    print("TASK331_CHECKPOINT semantic_buffer_ready", flush=True)

    frame_hashes: list[str] = []
    semantic_class_hashes: list[str] = []
    role_pixel_counts = {"tool": [], "target": []}
    for frame_index in range(frame_count):
        write_frame(frame_index)
        env.sim.forward()
        env.sim.render()
        env.scene.update(dt=env.physics_dt)
        class_frame, counts = class_index_frame(camera_annotation())
        frame_rgb = np.ascontiguousarray(
            colorize_class_frame(class_frame, args.mode),
            dtype=np.uint8,
        )
        if frame_rgb.shape[:2] != (args.height, args.width):
            raise RuntimeError(
                f"unexpected rendered resolution: {frame_rgb.shape[:2]} != {(args.height, args.width)}"
            )
        frame_hashes.append(hashlib.sha256(frame_rgb.tobytes()).hexdigest())
        semantic_class_hashes.append(hashlib.sha256(class_frame.tobytes()).hexdigest())
        for role in ("tool", "target"):
            role_pixel_counts[role].append(counts[role])
        iio.imwrite(frame_dir / f"frame-{frame_index:06d}.png", frame_rgb)
        if frame_index == 0:
            print("TASK331_CHECKPOINT first_frame", flush=True)
        if (frame_index + 1) % 25 == 0:
            print(f"RENDER_PROGRESS {frame_index + 1}/{frame_count}", flush=True)

    gym_env.close()
    output_video = output_dir / f"{args.mode}.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-framerate",
            f"{fps:.12g}",
            "-i",
            str(frame_dir / "frame-%06d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-movflags",
            "+faststart",
            str(output_video),
        ],
        check=True,
    )
    robot_digest = hashlib.sha256()
    for values in (
        replay.right_wrist_position,
        replay.right_wrist_orientation,
        replay.right_finger_joints,
        replay.left_wrist_position,
        replay.left_wrist_orientation,
        replay.left_finger_joints,
    ):
        robot_digest.update(np.ascontiguousarray(values, dtype=np.float32).tobytes())
    object_digest = hashlib.sha256()
    object_digest.update(np.ascontiguousarray(object_position_np).tobytes())
    object_digest.update(np.ascontiguousarray(object_wxyz_np).tobytes())
    visibility = None
    if args.mode == "semantic":
        visibility = {
            role: {
                "per_frame_pixels": role_pixel_counts[role],
                **visibility_summary(role_pixel_counts[role]),
            }
            for role in ("tool", "target")
        }
    report = {
        "schema": "task331-semantic-role-render/2",
        "mode": args.mode,
        "motion_file": str(motion_path),
        "frame_count": frame_count,
        "fps": fps,
        "width": args.width,
        "height": args.height,
        "seed": cfg.seed,
        "kit_args": getattr(args, "kit_args", ""),
        "app_renderer": APP_RENDERER,
        "renderer_mode": RENDERER_MODE,
        "segmentation_annotator": SEGMENTATION_ANNOTATOR,
        "segmentation_colorize": False,
        "semantic_capture_driver": "isaaclab_camera_sensor",
        "semantic_label_type": SEMANTIC_LABEL_TYPE,
        "scene_palette": SCENE_COLORS_HEX,
        "semantic_label_bindings": semantic_label_bindings,
        "robot_name": DUAL_HAND_ROBOT_NAME,
        "object_names": object_names,
        "object_asset_ids": object_asset_ids,
        "robot_trajectory_sha256": robot_digest.hexdigest(),
        "object_trajectory_sha256": object_digest.hexdigest(),
        "camera_eye": [float(value) for value in eye],
        "camera_lookat": [float(value) for value in center],
        "camera_distance_m": float(camera["distance_m"]),
        "camera_extent_m": float(camera["extent_m"]),
        "camera_bounds_min": [float(value) for value in camera["bounds_min"]],
        "camera_bounds_max": [float(value) for value in camera["bounds_max"]],
        "role_materials": role_materials,
        "visibility_thresholds": {
            "minimum_role_pixels": MIN_ROLE_PIXELS,
            "minimum_visible_frame_fraction": MIN_VISIBLE_FRAME_FRACTION,
        },
        "semantic_visibility": visibility,
        "semantic_class_frame_sha256": semantic_class_hashes,
        "raw_frame_sha256": frame_hashes,
        "video_bytes": output_video.stat().st_size,
        "video_sha256": sha256_file(output_video),
    }
    report_path = output_dir / "render_report.json"
    report_path.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print(
            f"TASK331_UNHANDLED {type(exc).__name__}: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
