#!/usr/bin/env python3
"""Render deterministic 512px Task 314 Input/Target frame pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mimicgen  # noqa: F401 - registers PickPlace_D0
import robosuite
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix,
    project_points_from_world_to_camera,
)


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))
from src import config  # noqa: E402


IDENTITY_COLORS = {
    name: np.asarray(color, dtype=np.uint8)
    for name, color in config.IDENTITY_COLORS.items()
}
CYAN = np.asarray(config.HELD_CYAN_RGB, dtype=np.uint8)
GOLD = np.asarray(config.CORRECT_BIN_GOLD_RGB, dtype=np.uint8)


def alpha_fill(image: np.ndarray, mask: np.ndarray, color: np.ndarray) -> None:
    image[mask] = np.rint(
        (1.0 - config.VISIBLE_FILL_ALPHA) * image[mask].astype(np.float64)
        + config.VISIBLE_FILL_ALPHA * color.astype(np.float64)
    ).astype(np.uint8)


def cell_corners(env: Any, object_id: int) -> np.ndarray:
    x_low = float(env.bin2_pos[0])
    y_low = float(env.bin2_pos[1])
    if object_id in {0, 2}:
        x_low -= float(env.bin_size[0]) / 2.0
    if object_id < 2:
        y_low -= float(env.bin_size[1]) / 2.0
    x_high = x_low + float(env.bin_size[0]) / 2.0
    y_high = y_low + float(env.bin_size[1]) / 2.0
    z_rim = float(env.bin2_pos[2]) + 0.1
    return np.asarray(
        [
            [x_low, y_low, z_rim],
            [x_high, y_low, z_rim],
            [x_high, y_high, z_rim],
            [x_low, y_high, z_rim],
        ]
    )


def morphology(mask: np.ndarray, radius: int, *, operation: str) -> np.ndarray:
    result = mask.copy()
    for _ in range(radius):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        neighborhoods = [
            padded[row : row + result.shape[0], col : col + result.shape[1]]
            for row in range(3)
            for col in range(3)
        ]
        if operation == "dilate":
            result = np.logical_or.reduce(neighborhoods)
        elif operation == "erode":
            result = np.logical_and.reduce(neighborhoods)
        else:
            raise ValueError(operation)
    return result


def boundary(mask: np.ndarray, width: int) -> np.ndarray:
    return mask & ~morphology(mask, width, operation="erode")


def dashed(mask: np.ndarray, scale: int) -> np.ndarray:
    rows, cols = np.indices(mask.shape)
    period = 6 * scale
    return mask & (((rows + 2 * cols) % period) < 3 * scale)


def draw_line(
    image: np.ndarray,
    support: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    color: np.ndarray,
    width: int,
) -> None:
    row0, col0 = (int(value) for value in start)
    row1, col1 = (int(value) for value in end)
    steps = max(abs(row1 - row0), abs(col1 - col0), 1)
    rows = np.rint(np.linspace(row0, row1, steps + 1)).astype(int)
    cols = np.rint(np.linspace(col0, col1, steps + 1)).astype(int)
    half = width // 2
    for row, col in zip(rows, cols):
        r0, r1 = max(0, row - half), min(image.shape[0], row + half + 1)
        c0, c1 = max(0, col - half), min(image.shape[1], col + half + 1)
        if r0 < r1 and c0 < c1:
            image[r0:r1, c0:c1] = color
            support[r0:r1, c0:c1] = True


def write_ppm(path: Path, image: np.ndarray) -> None:
    height, width, _ = image.shape
    with path.open("wb") as handle:
        handle.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        handle.write(np.ascontiguousarray(image).tobytes())


def active_object_for_frame(
    states: dict[str, str], last_active: str | None
) -> str | None:
    held = [name for name in config.OBJECT_NAMES if states[name] == "HELD"]
    if held:
        return held[0]
    if last_active is not None:
        return last_active
    correct = [name for name in config.OBJECT_NAMES if states[name] == "CORRECT_BIN"]
    return correct[-1] if correct else None


def draw_status_band(
    target: np.ndarray,
    support: np.ndarray,
    *,
    frame_position: int,
    active_object: str | None,
    active_phase: str,
    phase_history: list[str],
) -> np.ndarray:
    image = Image.fromarray(target, mode="RGB").convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rectangle(
        (0, config.STATUS_BAND_TOP, config.WIDTH, config.HEIGHT),
        fill=(7, 12, 20, 218),
    )
    draw.line(
        (0, config.STATUS_BAND_TOP, config.WIDTH, config.STATUS_BAND_TOP),
        fill=(255, 255, 255, 54),
        width=1,
    )
    font = ImageFont.load_default(size=18)
    name = active_object.upper() if active_object is not None else "NONE"
    label = config.PHASE_LABELS[active_phase] if active_object is not None else "TABLE / FREE"
    draw.text(
        (20, config.STATUS_TEXT_Y),
        f"ACTIVE OBJECT: {name}   PHASE: {label}",
        font=font,
        fill=(245, 248, 252, 255),
        stroke_width=1,
        stroke_fill=(0, 0, 0, 230),
    )
    span = config.TIMELINE_RIGHT - config.TIMELINE_LEFT
    for position in range(config.WINDOW_FRAMES):
        x0 = config.TIMELINE_LEFT + round(position * span / config.WINDOW_FRAMES)
        x1 = config.TIMELINE_LEFT + round((position + 1) * span / config.WINDOW_FRAMES)
        color = config.PHASE_COLORS[phase_history[position]] if position <= frame_position else (43, 50, 61)
        draw.rectangle((x0, config.TIMELINE_TOP, x1, config.TIMELINE_BOTTOM), fill=(*color, 255))
    draw.rectangle(
        (config.TIMELINE_LEFT, config.TIMELINE_TOP, config.TIMELINE_RIGHT, config.TIMELINE_BOTTOM),
        outline=(255, 255, 255, 120),
        width=1,
    )
    marker_x = config.TIMELINE_LEFT + round(
        frame_position * span / max(1, config.WINDOW_FRAMES - 1)
    )
    draw.rectangle(
        (marker_x - 2, config.TIMELINE_TOP - 4, marker_x + 2, config.TIMELINE_BOTTOM + 4),
        fill=(255, 255, 255, 255),
    )
    support[config.STATUS_BAND_TOP :, :] = True
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--demo", default="demo_0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=80)
    parser.add_argument("--resolution", type=int, default=config.WIDTH)
    args = parser.parse_args()

    if args.resolution != config.WIDTH:
        raise SystemExit(f"formal Task 314 resolution must be {config.WIDTH}")
    indices = list(range(args.start, args.end + 1))
    if len(indices) != config.WINDOW_FRAMES:
        raise SystemExit(f"formal Task 314 windows must contain {config.WINDOW_FRAMES} frames")

    with h5py.File(args.hdf5, "r", swmr=True) as handle:
        data = handle["data"]
        env_args = json.loads(data.attrs["env_args"])
        demo = data[args.demo]
        states = {index: demo["states"][index] for index in indices}
        model_file = demo.attrs["model_file"]
        if isinstance(model_file, bytes):
            model_file = model_file.decode("utf-8")

    size = args.resolution
    style_scale = max(1, round(size / 84))
    contour_width = style_scale
    kwargs = dict(env_args["env_kwargs"])
    kwargs.update(
        {
            "camera_names": ["agentview"],
            "camera_heights": [size],
            "camera_widths": [size],
            "camera_depths": [False],
            "camera_segmentations": "element",
            "has_renderer": False,
            "has_offscreen_renderer": True,
            "render_gpu_device_id": -1,
            "use_camera_obs": True,
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = robosuite.make(env_args["env_name"], **kwargs)
    try:
        env.reset()
        env.reset_from_xml_string(env.edit_model_xml(model_file))
        env.sim.reset()
        env.sim.forward()
        context = env.sim._render_context_offscreen
        original_groups = np.copy(env.sim.model.geom_group)
        original_visibility = np.copy(context.vopt.geomgroup)
        camera_transform = get_camera_transform_matrix(env.sim, "agentview", size, size)
        target_geom_ids = {
            name: env.sim.model.geom_name2id(f"{name.capitalize()}_g0_visual")
            for name in config.OBJECT_NAMES
        }
        records = []
        last_active: str | None = None
        phase_history = ["TABLE_OR_FREE"] * config.WINDOW_FRAMES

        for frame_position, index in enumerate(indices):
            env.sim.set_state_from_flattened(states[index])
            env.sim.forward()
            source = env.sim.render(width=size, height=size, camera_name="agentview")[::-1]
            target = np.copy(source)
            support = np.zeros(source.shape[:2], dtype=bool)
            normal_seg = env.sim.render(
                width=size, height=size, camera_name="agentview", segmentation=True
            )[::-1, :, 1]
            env._check_success()

            masks = {}
            states_by_object = {}
            contacts_by_object = {}
            for name in config.OBJECT_NAMES:
                object_id = env.object_to_id[name]
                obj = env.objects[object_id]
                geom_id = target_geom_ids[name]
                visible = normal_seg == geom_id

                env.sim.model.geom_group[:] = 5
                env.sim.model.geom_group[geom_id] = 1
                context.vopt.geomgroup[:] = 0
                context.vopt.geomgroup[1] = 1
                isolated_seg = env.sim.render(
                    width=size, height=size, camera_name="agentview", segmentation=True
                )[::-1, :, 1]
                env.sim.model.geom_group[:] = original_groups
                context.vopt.geomgroup[:] = original_visibility
                masks[name] = {"visible": visible, "amodal": isolated_seg == geom_id}

                held = bool(
                    env._check_grasp(
                        gripper=env.robots[0].gripper,
                        object_geoms=list(obj.contact_geoms),
                    )
                )
                correct = bool(env.objects_in_bins[object_id])
                states_by_object[name] = (
                    "HELD" if held else "CORRECT_BIN" if correct else "TABLE_OR_FREE"
                )

                object_contact_ids = {
                    env.sim.model.geom_name2id(geom_name) for geom_name in obj.contact_geoms
                }
                contact_world = []
                for contact_index in range(env.sim.data.ncon):
                    contact = env.sim.data.contact[contact_index]
                    pair = {int(contact.geom1), int(contact.geom2)}
                    if not (pair & object_contact_ids):
                        continue
                    other_names = [
                        env.sim.model.geom_id2name(geom_id) or ""
                        for geom_id in pair - object_contact_ids
                    ]
                    if any("fingerpad" in geom_name for geom_name in other_names):
                        contact_world.append(np.copy(contact.pos))
                contacts_by_object[name] = (
                    project_points_from_world_to_camera(
                        np.asarray(contact_world), camera_transform, size, size
                    ).tolist()
                    if contact_world
                    else []
                )

            for name in config.OBJECT_NAMES:
                visible = masks[name]["visible"]
                amodal = masks[name]["amodal"]
                color = IDENTITY_COLORS[name]
                alpha_fill(target, visible, color)
                support |= visible

                visible_near = morphology(visible, contour_width, operation="dilate")
                hidden = dashed(
                    boundary(amodal, contour_width) & ~visible_near,
                    style_scale,
                )
                target[hidden] = color
                support |= hidden

                visible_boundary = boundary(visible, contour_width)
                target[visible_boundary] = color
                support |= visible_boundary

                if states_by_object[name] == "HELD":
                    cyan_outer = (
                        morphology(visible, contour_width, operation="dilate") & ~visible
                    )
                    target[cyan_outer] = CYAN
                    support |= cyan_outer
                    radius = style_scale
                    for row, col in contacts_by_object[name]:
                        r0, r1 = max(0, row - radius), min(size, row + radius + 1)
                        c0, c1 = max(0, col - radius), min(size, col + radius + 1)
                        target[r0:r1, c0:c1] = CYAN
                        support[r0:r1, c0:c1] = True
                elif states_by_object[name] == "CORRECT_BIN":
                    target[visible_boundary] = GOLD
                    corners = project_points_from_world_to_camera(
                        cell_corners(env, env.object_to_id[name]),
                        camera_transform,
                        size,
                        size,
                    )
                    for edge in range(4):
                        draw_line(
                            target,
                            support,
                            corners[edge],
                            corners[(edge + 1) % 4],
                            GOLD,
                            contour_width,
                        )

            last_active = active_object_for_frame(states_by_object, last_active)
            active_phase = (
                states_by_object[last_active] if last_active is not None else "TABLE_OR_FREE"
            )
            phase_history[frame_position] = active_phase
            target = draw_status_band(
                target,
                support,
                frame_position=frame_position,
                active_object=last_active,
                active_phase=active_phase,
                phase_history=phase_history,
            )

            write_ppm(args.output_dir / f"source_{index:04d}.ppm", source)
            write_ppm(args.output_dir / f"target_{index:04d}.ppm", target)
            records.append(
                {
                    "source_index": index,
                    "states": states_by_object,
                    "active_object": last_active,
                    "active_phase": active_phase,
                    "annotation_support_pixels": int(np.count_nonzero(support)),
                    "outside_annotation_support_rgb_exact": bool(
                        np.array_equal(source[~support], target[~support])
                    ),
                }
            )

        report = {
            "schema_version": "task314-formal-frame-render/1",
            "canonical": True,
            "source_rgb": "same-state pinned simulator rerender, not HDF5 obs RGB",
            "demo": args.demo,
            "indices": indices,
            "resolution": [size, size],
            "fps": 20,
            "style_scale": style_scale,
            "contour_width_pixels": contour_width,
            "status_band_y": [config.STATUS_BAND_TOP, config.HEIGHT - 1],
            "active_object_policy": "causal held, else retained active, else already-correct, else NONE",
            "future_timeline_unfilled": True,
            "action_playback_used": False,
            "records": records,
            "all_outside_annotation_support_rgb_exact": all(
                record["outside_annotation_support_rgb_exact"] for record in records
            ),
        }
        report_path = args.output_dir / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps({"report": str(report_path), "records": len(records)}))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
