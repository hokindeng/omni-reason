#!/usr/bin/env python3
"""Re-render complete >200-frame material timelines with the pinned UniMate code."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.config import (
    ASSET_REVISION,
    LONG_CLIP_THRESHOLD,
    MOTION_DEPENDENCY_REVISION,
    UNIMATE_RENDERER_REVISION,
)
from src.pipeline import probe_video


VIEWS = ("v000", "v001", "v002", "v003")


def decoded_prefix_sha256(path: Path, frames: int) -> str:
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-map", "0:v:0", "-frames:v", str(frames), "-f", "framemd5", "-",
    ]
    return hashlib.sha256(subprocess.check_output(command)).hexdigest()


def verify_checkout(checkout: Path) -> None:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=checkout, text=True
    ).splitlines()
    unexpected = [line for line in status if "__pycache__/" not in line]
    if head != UNIMATE_RENDERER_REVISION or unexpected:
        raise ValueError("UniMate renderer checkout is not the pinned clean revision")


def verify_extended(source: Path, source_frames: int) -> dict:
    extended = source / "extended"
    provenance = json.loads((extended / "provenance.json").read_text())
    if (
        provenance.get("renderer_revision") != UNIMATE_RENDERER_REVISION
        or provenance.get("motion_dependency_revision") != MOTION_DEPENDENCY_REVISION
        or provenance.get("asset_revision") != ASSET_REVISION
        or provenance.get("source_frames") != source_frames
        or not provenance.get("publisher_prefix_comparison_complete")
    ):
        raise ValueError("Extended material-render provenance drift")
    for view in VIEWS:
        if probe_video(extended / f"{view}.mp4")["num_frames"] != source_frames:
            raise ValueError(f"Extended material render has wrong frame count: {view}")
    return provenance


def render_one(record: dict, source_root: Path, checkout: Path, python: str) -> dict:
    source = source_root / record["clip"]
    source_frames = int(record["source_frames"])
    if source_frames <= LONG_CLIP_THRESHOLD:
        raise ValueError("Extended rendering is only valid for sources above 200 frames")
    if (source / "extended").is_dir():
        verify_extended(source, source_frames)
        return {"clip": record["clip"], "status": "verified-existing"}
    glb = source / "source.glb"
    if not glb.is_file() or glb.stat().st_size == 0:
        raise ValueError(f"Missing pinned source GLB: {glb}")
    work = source / ".extended-render-work"
    assets = work / "assets"
    renders = work / "renders"
    rendered = renders / record["clip"]
    expected_outputs = [
        rendered / f"{view}.{suffix}"
        for view in VIEWS
        for suffix in ("mp4", "json")
    ]
    if not all(path.is_file() and path.stat().st_size > 0 for path in expected_outputs):
        if work.exists():
            raise ValueError(
                f"Incomplete preserved render workspace requires inspection: {work}"
            )
        assets.mkdir(parents=True)
        local_glb = assets / f"{record['asset_id']}.glb"
        try:
            os.link(glb, local_glb)
        except OSError:
            shutil.copyfile(glb, local_glb)
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [
                python, "-m", "data_process.motion_rendering.render_objaverse",
                "--data_dir", str(assets),
                "--obj_name", record["asset_id"],
                "--output_dir", str(renders),
                "--max_render_frames", str(source_frames),
                "--resolution", "512", "--samples", "64",
                "--camera_dist", "1.5", "--fps", str(int(float(record["fps"]))),
                "--video",
            ],
            cwd=checkout,
            env=environment,
            check=True,
        )
        if not rendered.is_dir():
            raise ValueError(f"Pinned renderer did not produce expected clip: {record['clip']}")
    comparisons = {}
    for view in VIEWS:
        published_video = source / f"{view}.mp4"
        extended_video = rendered / f"{view}.mp4"
        published = probe_video(published_video)
        extended = probe_video(extended_video)
        if extended["num_frames"] != source_frames or extended["fps"] != float(record["fps"]):
            raise ValueError(f"Extended material timeline mismatch: {view}")
        published_meta = json.loads((source / f"{view}.json").read_text())
        extended_meta = json.loads((rendered / f"{view}.json").read_text())
        for key in (
            "view", "azimuth", "elevation", "resolution", "camera_angle_x",
            "frame_start", "fps",
        ):
            if published_meta[key] != extended_meta[key]:
                raise ValueError(f"Extended camera/render contract differs for {view}: {key}")
        prefix_frames = published["num_frames"]
        published_hash = decoded_prefix_sha256(published_video, prefix_frames)
        extended_hash = decoded_prefix_sha256(extended_video, prefix_frames)
        comparisons[view] = {
            "published_frames": prefix_frames,
            "published_decoded_prefix_sha256": published_hash,
            "extended_decoded_prefix_sha256": extended_hash,
            "decoded_prefix_exact_match": published_hash == extended_hash,
            "publisher_scene_scale": published_meta["scene_scale"],
            "extended_scene_scale": extended_meta["scene_scale"],
            "publisher_scene_offset": published_meta["scene_offset"],
            "extended_scene_offset": extended_meta["scene_offset"],
            "publisher_transform_matrix": published_meta["transform_matrix"],
            "extended_transform_matrix": extended_meta["transform_matrix"],
        }
    staging = source / f".extended.pending.{os.getpid()}"
    staging.mkdir()
    for view in VIEWS:
        shutil.copy2(rendered / f"{view}.mp4", staging / f"{view}.mp4")
        shutil.copy2(rendered / f"{view}.json", staging / f"{view}.json")
    provenance = {
        "schema": "task497-extended-material-render/1",
        "clip": record["clip"],
        "source_frames": source_frames,
        "asset_revision": ASSET_REVISION,
        "renderer_revision": UNIMATE_RENDERER_REVISION,
        "motion_dependency_revision": MOTION_DEPENDENCY_REVISION,
        "publisher_prefix_comparison_complete": True,
        "normalization_policy": "The pinned renderer normalizes and fits camera distance over the complete source timeline. Therefore scene scale/offset, camera transform/distance, and decoded pixels may differ from the publisher's first-200-frame render. View identity, azimuth, elevation, resolution, intrinsics, FPS, materials, animation source, renderer, and motion dependency remain pinned.",
        "comparisons": comparisons,
    }
    (staging / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    os.rename(staging, source / "extended")
    shutil.rmtree(work)
    verify_extended(source, source_frames)
    return {"clip": record["clip"], "status": "created", "frames": source_frames}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--unimate-checkout", type=Path, required=True)
    parser.add_argument("--python", required=True, help="Python executable with pinned bpy dependencies")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.unimate_checkout = args.unimate_checkout.resolve()
    args.source_root = args.source_root.resolve()
    # Preserve a virtualenv interpreter symlink; resolve() would collapse it
    # to the base interpreter and lose that environment's installed bpy.
    args.python = os.path.abspath(args.python)
    verify_checkout(args.unimate_checkout)
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    unique = {}
    for record in records:
        if int(record["source_frames"]) > LONG_CLIP_THRESHOLD:
            unique.setdefault(record["clip"], record)
    results = [
        render_one(record, args.source_root, args.unimate_checkout, args.python)
        for record in unique.values()
    ]
    report = {
        "schema": "task497-extended-material-render-report/1",
        "renderer_revision": UNIMATE_RENDERER_REVISION,
        "motion_dependency_revision": MOTION_DEPENDENCY_REVISION,
        "asset_revision": ASSET_REVISION,
        "clips": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
