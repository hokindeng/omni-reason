"""Task_374 deterministic temporal visibility geometry and demo renderer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


WIDTH = 640
HEIGHT = 640
FX = FY = 320.0
CX = CY = 319.5
DEPTH_VALID_MIN_M = 0.1
DEPTH_VALID_MAX_M = 100.0
ABS_DEPTH_TOLERANCE_M = 0.1
REL_DEPTH_TOLERANCE = 0.01
DEPTH_TEMPERATURE_M = 0.1
ROUND_TRIP_TOLERANCE_PX = 1.0
FPS = 10
CLIP_FRAMES = 40
HEADER_HEIGHT = 32
BORDER = 1
PANEL_SIZE = WIDTH + 2 * BORDER
OUTPUT_WIDTH = 2 * PANEL_SIZE
OUTPUT_HEIGHT = HEADER_HEIGHT + HEIGHT + 2 * BORDER
PROMPT = (
    "Visualize how scene visibility changes over time. For each consecutive frame pair, "
    "use the left panel for source pixels: color pixels that remain visible green "
    "(RGB 64, 200, 64), pixels that become occluded or move out of view red "
    "(RGB 220, 64, 64), and invalid-depth pixels gray (RGB 96, 96, 96). Use the "
    "right panel for destination pixels: color pixels that remain visible green "
    "(RGB 64, 200, 64), newly visible pixels revealed by disocclusion blue "
    "(RGB 64, 160, 240), and invalid-depth pixels gray (RGB 96, 96, 96). Render "
    "both panels of the first target frame in dark gray (RGB 24, 24, 24) to indicate "
    "NO_PREDECESSOR. Preserve the original timeline."
)

# RGB task palette. Header text is presentation-only and not a class.
PALETTE = {
    "STABLE_VISIBLE": (64, 200, 64),
    "OCCLUDED_OR_OUT_OF_VIEW": (220, 64, 64),
    "NEWLY_VISIBLE": (64, 160, 240),
    "INVALID_DEPTH": (96, 96, 96),
    "NO_PREDECESSOR": (24, 24, 24),
}

NED_R_OPENCV = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class View:
    depth: np.ndarray
    pose_world_from_camera: np.ndarray


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_depth(path: Path) -> np.ndarray:
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.shape != (HEIGHT, WIDTH, 4) or rgba.dtype != np.uint8:
        raise RuntimeError(f"invalid depth PNG: {path}")
    depth = rgba.view("<f4").squeeze(axis=-1).astype(np.float64)
    return depth


def pose_matrix(pose: np.ndarray, *, official_convention: bool = True) -> np.ndarray:
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise RuntimeError("invalid pose")
    transform = np.eye(4, dtype=np.float64)
    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    if official_convention:
        rotation = rotation @ NED_R_OPENCV
    transform[:3, :3] = rotation
    transform[:3, 3] = pose[:3]
    return transform


def pixel_grid() -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    return u, v


U_GRID, V_GRID = pixel_grid()
RAY_NORM = np.sqrt(((U_GRID - CX) / FX) ** 2 + ((V_GRID - CY) / FY) ** 2 + 1.0)


def valid_depth(depth: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(depth)
        & (depth >= DEPTH_VALID_MIN_M)
        & (depth <= DEPTH_VALID_MAX_M)
    )


def bilinear_sample_zero(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Match torch grid_sample bilinear, zeros, align_corners=False at pixel centers."""
    safe_image = np.where(np.isfinite(image), image, 0.0)
    safe_u = np.where(np.isfinite(u), u, 0.0)
    safe_v = np.where(np.isfinite(v), v, 0.0)
    x0 = np.floor(safe_u).astype(np.int64)
    y0 = np.floor(safe_v).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = u - x0
    wy = v - y0
    output = np.zeros_like(u, dtype=np.float64)
    for x, y, weight in (
        (x0, y0, (1.0 - wx) * (1.0 - wy)),
        (x1, y0, wx * (1.0 - wy)),
        (x0, y1, (1.0 - wx) * wy),
        (x1, y1, wx * wy),
    ):
        inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        output[inside] += safe_image[y[inside], x[inside]] * weight[inside]
    return output


def nearest_sample_zero(mask: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    safe_u = np.where(np.isfinite(u), u, 0.0)
    safe_v = np.where(np.isfinite(v), v, 0.0)
    x = np.floor(safe_u + 0.5).astype(np.int64)
    y = np.floor(safe_v + 0.5).astype(np.int64)
    inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    output = np.zeros_like(u, dtype=bool)
    output[inside] = mask[y[inside], x[inside]]
    return output


def project(source: View, destination: View) -> dict[str, np.ndarray]:
    source_valid = valid_depth(source.depth)
    # Invalid depth remains an isolated output class. A harmless finite value
    # keeps intermediate linear algebra warning-free; source_valid still masks
    # every such pixel out of geometry-derived classes.
    z = np.where(source_valid, source.depth, 1.0)
    points_source = np.stack(
        ((U_GRID - CX) * z / FX, (V_GRID - CY) * z / FY, z), axis=-1
    )
    r_world_source = source.pose_world_from_camera[:3, :3]
    t_world_source = source.pose_world_from_camera[:3, 3]
    r_world_destination = destination.pose_world_from_camera[:3, :3]
    t_world_destination = destination.pose_world_from_camera[:3, 3]
    points_world = points_source @ r_world_source.T + t_world_source
    points_destination = (points_world - t_world_destination) @ r_world_destination

    z_destination = points_destination[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u_destination = FX * points_destination[..., 0] / z_destination + CX
        v_destination = FY * points_destination[..., 1] / z_destination + CY
    positive_z = np.isfinite(z_destination) & (z_destination > 0.0)
    fov = (
        positive_z
        & np.isfinite(u_destination)
        & np.isfinite(v_destination)
        & (u_destination >= -0.5)
        & (u_destination < WIDTH - 0.5)
        & (v_destination >= -0.5)
        & (v_destination < HEIGHT - 0.5)
    )

    expected_norm_depth = np.linalg.norm(points_destination, axis=-1)
    destination_valid = valid_depth(destination.depth)
    sampled_destination_valid = nearest_sample_zero(
        destination_valid, u_destination, v_destination
    )
    destination_norm_depth = destination.depth * RAY_NORM
    sampled_norm_depth = bilinear_sample_zero(
        destination_norm_depth, u_destination, v_destination
    )
    tolerance = (
        ABS_DEPTH_TOLERANCE_M
        + REL_DEPTH_TOLERANCE * expected_norm_depth
        - math.log(0.5) * DEPTH_TEMPERATURE_M
    )
    depth_error = np.abs(sampled_norm_depth - expected_norm_depth)
    depth_consistent = depth_error < tolerance

    # Reconstruct the destination point from sampled radial depth, then project
    # it back. This is deterministic and makes the forward/back requirement
    # explicit rather than thresholding optical-flow magnitude.
    sampled_ray_norm = np.sqrt(
        ((u_destination - CX) / FX) ** 2
        + ((v_destination - CY) / FY) ** 2
        + 1.0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        sampled_z = sampled_norm_depth / sampled_ray_norm
    safe_sampled_z = np.where(np.isfinite(sampled_z), sampled_z, 0.0)
    safe_u_destination = np.where(np.isfinite(u_destination), u_destination, 0.0)
    safe_v_destination = np.where(np.isfinite(v_destination), v_destination, 0.0)
    sampled_destination_point = np.stack(
        (
            (safe_u_destination - CX) * safe_sampled_z / FX,
            (safe_v_destination - CY) * safe_sampled_z / FY,
            safe_sampled_z,
        ),
        axis=-1,
    )
    reconstructed_world = sampled_destination_point @ r_world_destination.T + t_world_destination
    reconstructed_source = (reconstructed_world - t_world_source) @ r_world_source
    with np.errstate(divide="ignore", invalid="ignore"):
        round_u = FX * reconstructed_source[..., 0] / reconstructed_source[..., 2] + CX
        round_v = FY * reconstructed_source[..., 1] / reconstructed_source[..., 2] + CY
    round_trip_error = np.sqrt((round_u - U_GRID) ** 2 + (round_v - V_GRID) ** 2)
    round_trip_consistent = np.isfinite(round_trip_error) & (
        round_trip_error <= ROUND_TRIP_TOLERANCE_PX
    )

    stable = (
        source_valid
        & fov
        & sampled_destination_valid
        & depth_consistent
        & round_trip_consistent
    )
    return {
        "source_valid": source_valid,
        "positive_z": positive_z,
        "fov": fov,
        "sampled_destination_valid": sampled_destination_valid,
        "depth_error": depth_error,
        "depth_tolerance": tolerance,
        "round_trip_error": round_trip_error,
        "stable": stable,
        "u": u_destination,
        "v": v_destination,
    }


def target_masks(previous: View, current: View) -> tuple[np.ndarray, np.ndarray, dict]:
    forward = project(previous, current)
    backward = project(current, previous)
    source = np.full((HEIGHT, WIDTH), "INVALID_DEPTH", dtype=object)
    destination = np.full((HEIGHT, WIDTH), "INVALID_DEPTH", dtype=object)
    source[forward["source_valid"]] = "OCCLUDED_OR_OUT_OF_VIEW"
    source[forward["stable"]] = "STABLE_VISIBLE"
    destination[backward["source_valid"]] = "NEWLY_VISIBLE"
    destination[backward["stable"]] = "STABLE_VISIBLE"
    valid_forward_rt = forward["round_trip_error"][forward["stable"]]
    valid_backward_rt = backward["round_trip_error"][backward["stable"]]
    metrics = {
        "source_valid_fraction": float(forward["source_valid"].mean()),
        "source_stable_fraction_of_valid": float(
            forward["stable"].sum() / max(1, forward["source_valid"].sum())
        ),
        "source_occluded_or_out_fraction_of_valid": float(
            (forward["source_valid"] & ~forward["stable"]).sum()
            / max(1, forward["source_valid"].sum())
        ),
        "destination_valid_fraction": float(backward["source_valid"].mean()),
        "destination_stable_fraction_of_valid": float(
            backward["stable"].sum() / max(1, backward["source_valid"].sum())
        ),
        "destination_newly_visible_fraction_of_valid": float(
            (backward["source_valid"] & ~backward["stable"]).sum()
            / max(1, backward["source_valid"].sum())
        ),
        "forward_round_trip_mean_px": float(valid_forward_rt.mean()) if len(valid_forward_rt) else None,
        "forward_round_trip_p95_px": float(np.quantile(valid_forward_rt, 0.95)) if len(valid_forward_rt) else None,
        "backward_round_trip_mean_px": float(valid_backward_rt.mean()) if len(valid_backward_rt) else None,
        "backward_round_trip_p95_px": float(np.quantile(valid_backward_rt, 0.95)) if len(valid_backward_rt) else None,
    }
    return source, destination, metrics


def colorize(labels: np.ndarray) -> np.ndarray:
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for label, color in PALETTE.items():
        rgb[labels == label] = color
    return rgb


def render_target_frame(source: np.ndarray | None, destination: np.ndarray | None) -> np.ndarray:
    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    canvas[:] = (16, 16, 16)
    panels = (
        (0, "SOURCE GRID: STABLE / OCCLUDED-OUT", source),
        (PANEL_SIZE, "DESTINATION GRID: STABLE / NEWLY VISIBLE", destination),
    )
    for x0, label, labels in panels:
        cv2.rectangle(
            canvas,
            (x0, HEADER_HEIGHT),
            (x0 + PANEL_SIZE - 1, OUTPUT_HEIGHT - 1),
            (240, 240, 240),
            BORDER,
        )
        if labels is None:
            grid = np.empty((HEIGHT, WIDTH), dtype=object)
            grid[:] = "NO_PREDECESSOR"
        else:
            grid = labels
        rgb = colorize(grid)
        canvas[
            HEADER_HEIGHT + BORDER : HEADER_HEIGHT + BORDER + HEIGHT,
            x0 + BORDER : x0 + BORDER + WIDTH,
        ] = rgb
        cv2.putText(
            canvas,
            label,
            (x0 + 10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return canvas


def encode_png_sequence(frame_dir: Path, output: Path, *, width: int, height: int) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-fflags",
        "+bitexact",
        "-framerate",
        str(FPS),
        "-start_number",
        "0",
        "-i",
        str(frame_dir / "%06d.png"),
        "-frames:v",
        str(CLIP_FRAMES),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "0",
        "-pix_fmt",
        "yuv444p",
        "-threads",
        "1",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(output),
    ]
    subprocess.run(command, check=True)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames,pix_fmt",
            "-of",
            "json",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    expected = {
        "width": width,
        "height": height,
        "avg_frame_rate": f"{FPS}/1",
        "nb_frames": str(CLIP_FRAMES),
        "pix_fmt": "yuv444p",
    }
    for key, value in expected.items():
        if stream.get(key) != value:
            raise RuntimeError(f"encoded {key} mismatch: {stream.get(key)!r} != {value!r}")


def build_demo(plan_path: Path, probe_root: Path, output_root: Path) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    reports = []
    for ordinal, row in enumerate(plan["rows"]):
        key = f"{row['environment']}_{row['platform']}_{row['trajectory']}"
        poses = np.loadtxt(probe_root / key / "pose_lcam_front.txt", dtype=np.float64)
        sample_id = f"Task_374_temporal_disocclusion_region_visualization_{ordinal:09d}"
        sample_dir = output_root / sample_id
        input_frames = sample_dir / "_input_frames"
        target_frames = sample_dir / "_target_frames"
        input_frames.mkdir(parents=True, exist_ok=True)
        target_frames.mkdir(parents=True, exist_ok=True)
        pair_metrics = []
        previous: View | None = None
        for local_index, source_index in enumerate(
            range(row["start_frame"], row["end_frame"] + 1)
        ):
            source_rgb = probe_root / key / "image_lcam_front" / f"{source_index:06d}_lcam_front.png"
            source_depth = probe_root / key / "depth_lcam_front" / f"{source_index:06d}_lcam_front_depth.png"
            shutil.copyfile(source_rgb, input_frames / f"{local_index:06d}.png")
            current = View(
                depth=read_depth(source_depth),
                pose_world_from_camera=pose_matrix(poses[source_index]),
            )
            if previous is None:
                target = render_target_frame(None, None)
            else:
                source_labels, destination_labels, metrics = target_masks(previous, current)
                metrics["target_frame"] = local_index
                metrics["source_frame"] = source_index - 1
                metrics["destination_frame"] = source_index
                pair_metrics.append(metrics)
                target = render_target_frame(source_labels, destination_labels)
            cv2.imwrite(str(target_frames / f"{local_index:06d}.png"), cv2.cvtColor(target, cv2.COLOR_RGB2BGR))
            previous = current

        input_video = sample_dir / "input_video.mp4"
        target_video = sample_dir / "target_video.mp4"
        encode_png_sequence(input_frames, input_video, width=WIDTH, height=HEIGHT)
        encode_png_sequence(target_frames, target_video, width=OUTPUT_WIDTH, height=OUTPUT_HEIGHT)
        (sample_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        summary = {
            "sample_id": sample_id,
            "source": row,
            "pair_count": len(pair_metrics),
            "source_valid_fraction_min": min(m["source_valid_fraction"] for m in pair_metrics),
            "source_stable_fraction_of_valid_mean": float(np.mean([m["source_stable_fraction_of_valid"] for m in pair_metrics])),
            "source_occluded_or_out_fraction_of_valid_mean": float(np.mean([m["source_occluded_or_out_fraction_of_valid"] for m in pair_metrics])),
            "destination_valid_fraction_min": min(m["destination_valid_fraction"] for m in pair_metrics),
            "destination_stable_fraction_of_valid_mean": float(np.mean([m["destination_stable_fraction_of_valid"] for m in pair_metrics])),
            "destination_newly_visible_fraction_of_valid_mean": float(np.mean([m["destination_newly_visible_fraction_of_valid"] for m in pair_metrics])),
            "round_trip_p95_max_px": max(
                value
                for m in pair_metrics
                for value in (m["forward_round_trip_p95_px"], m["backward_round_trip_p95_px"])
                if value is not None
            ),
            "input_sha256": sha256_file(input_video),
            "target_sha256": sha256_file(target_video),
            "pair_metrics": pair_metrics,
        }
        (sample_dir / "engineering_demo.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        reports.append(summary)
        shutil.rmtree(input_frames)
        shutil.rmtree(target_frames)
        print(f"Rendered {sample_id}", flush=True)
    report = {
        "schema_version": "task374-engineering-demo/1",
        "status": "engineering-demo-only-not-formal-validation",
        "sample_count": len(reports),
        "geometry_policy": {
            "intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
            "depth_valid_min_m": DEPTH_VALID_MIN_M,
            "depth_valid_max_m": DEPTH_VALID_MAX_M,
            "absolute_depth_tolerance_m": ABS_DEPTH_TOLERANCE_M,
            "relative_depth_tolerance": REL_DEPTH_TOLERANCE,
            "depth_temperature_m": DEPTH_TEMPERATURE_M,
            "round_trip_tolerance_px": ROUND_TRIP_TOLERANCE_PX,
            "fov": "z>0 and -0.5<=u<639.5 and -0.5<=v<639.5",
            "depth_sampling": "bilinear-zero-align_corners_false",
            "validity_sampling": "nearest-zero-align_corners_false",
        },
        "target": {
            "width": OUTPUT_WIDTH,
            "height": OUTPUT_HEIGHT,
            "fps": FPS,
            "frames": CLIP_FRAMES,
            "palette_rgb": PALETTE,
            "codec": "H.264 lossless CRF 0, yuv444p, single-thread bitexact flags",
        },
        "samples": reports,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "ENGINEERING_DEMO_REPORT.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def compare_pose_conventions(plan_path: Path, probe_root: Path) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    rows = []
    for row in plan["rows"]:
        key = f"{row['environment']}_{row['platform']}_{row['trajectory']}"
        poses = np.loadtxt(probe_root / key / "pose_lcam_front.txt", dtype=np.float64)
        start = row["start_frame"]
        for local_offset in (1, CLIP_FRAMES // 2, CLIP_FRAMES - 1):
            current_index = start + local_offset
            previous_index = current_index - 1
            previous_depth = read_depth(
                probe_root / key / "depth_lcam_front" / f"{previous_index:06d}_lcam_front_depth.png"
            )
            current_depth = read_depth(
                probe_root / key / "depth_lcam_front" / f"{current_index:06d}_lcam_front_depth.png"
            )
            convention_metrics = {}
            for name, official in (("official_ned_to_opencv", True), ("raw_quaternion_as_opencv", False)):
                forward = project(
                    View(previous_depth, pose_matrix(poses[previous_index], official_convention=official)),
                    View(current_depth, pose_matrix(poses[current_index], official_convention=official)),
                )
                convention_metrics[name] = {
                    "stable_fraction_of_valid": float(
                        forward["stable"].sum() / max(1, forward["source_valid"].sum())
                    ),
                    "in_fov_fraction_of_valid": float(
                        (forward["source_valid"] & forward["fov"]).sum()
                        / max(1, forward["source_valid"].sum())
                    ),
                }
            rows.append(
                {
                    "probe_id": row["probe_id"],
                    "previous_frame": previous_index,
                    "current_frame": current_index,
                    "metrics": convention_metrics,
                }
            )
    official = [row["metrics"]["official_ned_to_opencv"]["stable_fraction_of_valid"] for row in rows]
    wrong = [row["metrics"]["raw_quaternion_as_opencv"]["stable_fraction_of_valid"] for row in rows]
    return {
        "schema_version": "task374-pose-convention-probe/1",
        "pair_count": len(rows),
        "official_mean_stable_fraction": float(np.mean(official)),
        "wrong_mean_stable_fraction": float(np.mean(wrong)),
        "official_better_pair_count": int(sum(a > b for a, b in zip(official, wrong))),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("work/geometry-probe-plan.json"))
    parser.add_argument("--probe-root", type=Path, default=Path("work/probes"))
    parser.add_argument("--output-root", type=Path, default=Path("work/engineering-demo"))
    parser.add_argument("--compare-conventions", action="store_true")
    parser.add_argument("--render-demo", action="store_true")
    args = parser.parse_args()
    if args.compare_conventions:
        result = compare_pose_conventions(args.plan, args.probe_root)
        output = Path("work/pose-convention-probe.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({key: result[key] for key in ("pair_count", "official_mean_stable_fraction", "wrong_mean_stable_fraction", "official_better_pair_count")}, indent=2))
    if args.render_demo:
        report = build_demo(args.plan, args.probe_root, args.output_root)
        print(json.dumps({"sample_count": report["sample_count"], "status": report["status"]}, indent=2))


if __name__ == "__main__":
    main()
