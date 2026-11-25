#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
from src.pipeline import generate
from src.pipeline.config import (
    EXPECTED_SAMPLE_COUNT,
    FRAME_COUNT,
    INPUT_CAMERA,
    TARGET_CAMERA,
    TASK_ID,
    TASK_NAME,
    UPSTREAM_PINHOLE_CAMERAS,
)
from src.pipeline.inventory import sha256_file, write_inventory


def _fixture_image(camera_index: int, frame_id: int, size: int) -> np.ndarray:
    x = np.arange(size, dtype=np.uint16)[None, :]
    y = np.arange(size, dtype=np.uint16)[:, None]
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:, :, 0] = (x + camera_index * 31 + frame_id * 3) % 256
    image[:, :, 1] = (y + camera_index * 47 + frame_id * 5) % 256
    image[:, :, 2] = ((x // 2 + y // 2) + camera_index * 61 + frame_id * 7) % 256
    return image


def _write_archives(root: Path) -> tuple[dict[str, str], list[dict]]:
    cameras = (*UPSTREAM_PINHOLE_CAMERAS, TARGET_CAMERA)
    names = {camera: f"image_lcam_{camera}.zip" for camera in cameras}
    records: list[dict] = [{"frame_id": frame_id, "sources": {}} for frame_id in range(FRAME_COUNT)]
    for camera_index, camera in enumerate(cameras):
        archive_path = root / names[camera]
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for frame_id in range(FRAME_COUNT):
                size = 1000 if camera == TARGET_CAMERA else 640
                ok, encoded = cv2.imencode(
                    ".png", _fixture_image(camera_index, frame_id, size)
                )
                if not ok:
                    raise RuntimeError("fixture PNG encoding failed")
                payload = encoded.tobytes()
                member = f"fixture/{camera}/{frame_id:06d}.png"
                archive.writestr(member, payload)
                info = archive.getinfo(member)
                records[frame_id]["sources"][camera] = {
                    "archive": names[camera],
                    "member": member,
                    "bytes": len(payload),
                    "crc32": f"{info.CRC:08x}",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
    return names, records


def _hash_sample(directory: Path) -> dict[str, str]:
    return {
        path.name: sha256_file(path)
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def main() -> None:
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    with tempfile.TemporaryDirectory(prefix="task373-self-check-") as tmp_name:
        tmp = Path(tmp_name)
        archives_root = tmp / "archives"
        archives_root.mkdir()
        names, frame_records = _write_archives(archives_root)
        samples = []
        for ordinal in range(EXPECTED_SAMPLE_COUNT):
            samples.append(
                {
                    "ordinal": ordinal,
                    "trajectory": f"P{ordinal // 2:03d}",
                    "window_index": ordinal % 2,
                    "start_frame": 0,
                    "end_frame": FRAME_COUNT - 1,
                    "frames": frame_records,
                }
            )
        inventory = {
            "schema": "task373-source-inventory/1",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "upstream": {
                "repository": "fixture",
                "revision": "0" * 40,
                "environment": "fixture",
                "difficulty": "fixture",
            },
            "raw_manifest_sha256": "1" * 64,
            "archives": {
                camera: {
                    "filename": names[camera],
                    "size": (archives_root / names[camera]).stat().st_size,
                    "sha256": sha256_file(archives_root / names[camera]),
                    "version_id": f"fixture-{camera}",
                }
                for camera in sorted(names)
            },
            "samples": samples,
        }
        inventory_path = tmp / "inventory.json.gz"
        inventory_sha256 = write_inventory(inventory_path, inventory)
        for camera in UPSTREAM_PINHOLE_CAMERAS:
            if camera != INPUT_CAMERA:
                (archives_root / names[camera]).unlink()
        output_a = tmp / "output-a"
        output_b = tmp / "output-b"
        first = generate(
            inventory_path,
            inventory_sha256,
            archives_root,
            output_a,
            commit,
            ordinals=[0],
        )
        resume = generate(
            inventory_path,
            inventory_sha256,
            archives_root,
            output_a,
            commit,
            ordinals=[0],
        )
        reproduction = generate(
            inventory_path,
            inventory_sha256,
            archives_root,
            output_b,
            commit,
            ordinals=[0],
        )
        sample_name = f"{TASK_ID}_{TASK_NAME}_{0:09d}"
        hashes_a = _hash_sample(output_a / sample_name)
        hashes_b = _hash_sample(output_b / sample_name)
        metadata = json.loads(
            (output_a / sample_name / "metadata.json").read_text(encoding="utf-8")
        )
        if first["written"] != 1 or resume["skipped"] != 1 or reproduction["written"] != 1:
            raise RuntimeError("write/resume/reproduction counters failed")
        if hashes_a != hashes_b:
            raise RuntimeError("independent reproduction is not byte-identical")
        if metadata["optional"].get("input_camera") != "lcam_front":
            raise RuntimeError("metadata does not identify the front-only input")
        if set(metadata["optional"].get("raw_archive_versions", {})) != {
            INPUT_CAMERA,
            TARGET_CAMERA,
        }:
            raise RuntimeError("metadata binds Raw archives not used by the sample")
        if "camera_order" in metadata["optional"] or "input_layout" in metadata["optional"]:
            raise RuntimeError("superseded multiview Input metadata is still present")
        print(
            json.dumps(
                {
                    "schema": "task373-self-check/1",
                    "status": "PASS",
                    "first": first,
                    "resume": resume,
                    "reproduction": reproduction,
                    "sample_hashes": hashes_a,
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
