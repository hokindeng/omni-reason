from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

import cv2

from .config import PipelineConfig
from .video import run

REQUIRED_MEMBERS = {
    "meshes/model.obj",
    "meshes/model.mtl",
    "materials/textures/texture.png",
}


def plans(config: PipelineConfig, n_views: int) -> tuple[list[dict], dict[str, list[str]], list[float]]:
    config.validate_n_views(n_views)
    centers = [round((45 + index * 360 / n_views) % 360, 3) for index in range(n_views)]
    unique: dict[str, str] = {}

    def key(azimuth: float) -> str:
        normalized = round(azimuth % 360, 3)
        az_key = f"az{normalized:.3f}"
        unique.setdefault(az_key, f"frame_{len(unique):04d}")
        return unique[az_key]

    streams = {"target": [], "small_arc": []}
    for index in range(config.target_frames):
        streams["target"].append(key(config.gso_target_start_degrees + index * config.gso_target_step_degrees))
    for center in centers:
        for delta in (-config.gso_arc_half_degrees, 0.0, config.gso_arc_half_degrees):
            streams["small_arc"].extend([key(center + delta)] * config.repeat)
    frames = [{"name": name, "azimuth_degrees": float(az_key[2:])}
              for az_key, name in unique.items()]
    return frames, streams, centers


def safe_extract(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as handle:
        infos = handle.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("gso_duplicate_archive_member")
        if any(info.flag_bits & 0x1 for info in infos):
            raise ValueError("gso_encrypted_archive")
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("gso_unsafe_archive_path")
        missing = REQUIRED_MEMBERS - set(names)
        if missing:
            raise ValueError(f"gso_missing_required_member:{sorted(missing)[0]}")
        handle.extractall(destination)
    # GSO's MTL declares `map_Kd texture.png` relative to `meshes/model.mtl`,
    # while the publisher archive stores those exact bytes in
    # `materials/textures/texture.png`. Normalize that publisher-native layout
    # for Blender's relative-path resolver without inventing a fallback texture.
    shutil.copyfile(
        destination / "materials" / "textures" / "texture.png",
        destination / "meshes" / "texture.png",
    )


def blender_version(blender: str) -> str:
    result = run([blender, "--version"])
    match = re.search(r"Blender\s+(\d+\.\d+\.\d+)", result.stdout)
    if not match:
        raise ValueError("gso_blender_version_unreadable")
    return match.group(1)


def render(
    object_dir: Path,
    frame_plan: list[dict],
    output_dir: Path,
    config: PipelineConfig,
    blender_script: Path,
    blender: str,
    *,
    transparent: bool = False,
) -> None:
    config.validate_gso_camera_contract()
    if blender_version(blender) != config.gso_blender_version:
        raise ValueError(f"gso_blender_version_mismatch:required={config.gso_blender_version}")
    output_dir.mkdir(parents=True, exist_ok=False)
    job = {
        "object_dir": str(Path(object_dir).resolve()),
        "output_dir": str(output_dir.resolve()),
        "resolution": config.resolution,
        "samples": config.gso_cycles_samples,
        "normalized_extent": config.gso_normalized_extent,
        "camera_radius": config.gso_camera_radius,
        "camera_z": config.gso_camera_z,
        "camera_lens_mm": config.gso_camera_lens_mm,
        "camera_sensor_width_mm": config.gso_camera_sensor_width_mm,
        "clip_start": config.gso_clip_start,
        "clip_end": config.gso_clip_end,
        "frame_margin": config.gso_frame_margin,
        "frames": frame_plan,
    }
    if transparent:
        job["film_transparent"] = True
    job_path = output_dir.parent / "blender_job.json"
    job_path.write_text(json.dumps(job, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    try:
        result = run([blender, "-b", "-P", str(blender_script), "--", str(job_path)])
    except subprocess.CalledProcessError as error:
        combined = (error.stdout or "") + "\n" + (error.stderr or "")
        marker = next((line for line in combined.splitlines() if line.startswith("T13_EXCLUSION ")), "")
        raise ValueError(marker.removeprefix("T13_EXCLUSION ") or "gso_blender_render_failed") from error
    if "T13_BLENDER_DONE" not in result.stdout:
        marker = next((line for line in result.stdout.splitlines() if line.startswith("T13_EXCLUSION ")), "")
        raise ValueError(marker.removeprefix("T13_EXCLUSION ") or "gso_blender_render_failed")
    for frame in frame_plan:
        image_path = output_dir / f"{frame['name']}.png"
        mode = cv2.IMREAD_UNCHANGED if transparent else cv2.IMREAD_COLOR
        image = cv2.imread(str(image_path), mode)
        expected_channels = 4 if transparent else 3
        if (image is None or image.shape[:2] != (config.resolution, config.resolution)
                or image.ndim != 3 or image.shape[2] != expected_channels):
            raise ValueError("gso_unreadable_or_wrong_size_render")
        foreground = image[:, :, 3] >= 128 if transparent else (image < 250).any(axis=2)
        if int(foreground.sum()) < config.resolution * config.resolution * 0.001:
            raise ValueError("gso_empty_or_fully_white_render")
