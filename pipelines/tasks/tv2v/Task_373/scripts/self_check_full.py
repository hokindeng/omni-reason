#!/usr/bin/env python3
from __future__ import annotations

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

from src.pipeline import generate  # noqa: E402
from src.pipeline.config import FRAME_COUNT, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.inventory import sha256_file, write_inventory  # noqa: E402


def _image(size: int, frame_id: int) -> np.ndarray:
    x = np.arange(size, dtype=np.uint16)[None, :]
    y = np.arange(size, dtype=np.uint16)[:, None]
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:, :, 0] = (x + frame_id * 3) % 256
    image[:, :, 1] = (y + frame_id * 5) % 256
    image[:, :, 2] = (x // 2 + y // 2 + frame_id * 7) % 256
    return image


def _archive(root: Path, camera: str, size: int) -> dict:
    relative = Path("FixtureEnv/Data_easy") / f"image_lcam_{camera}.zip"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = "_lcam_fish_image.png" if camera == "fish" else "_lcam_front.png"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for frame_id in range(FRAME_COUNT):
            ok, encoded = cv2.imencode(".png", _image(size, frame_id))
            if not ok:
                raise RuntimeError("fixture PNG encoding failed")
            member = (
                f"FixtureEnv/Data_easy/P000/image_lcam_{camera}/"
                f"{frame_id:06d}{suffix}"
            )
            zipped.writestr(member, encoded.tobytes())
    return {
        "path": relative.as_posix(),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> None:
    commit = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    with tempfile.TemporaryDirectory(prefix="task373-full-self-check-") as tmp_name:
        tmp = Path(tmp_name)
        source = tmp / "source"
        front = _archive(source, "front", 640)
        fish = _archive(source, "fish", 1000)
        inventory = {
            "schema": "task373-source-inventory/2",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "upstream": {
                "repository": "theairlabcmu/tartanair2",
                "revision": "0d2d145e973832742a2aaa04b7d2ebffc8d82817",
            },
            "window": {"frame_count": FRAME_COUNT, "stride": 1},
            "archive_pair_count": 1,
            "candidate_count": 1,
            "archive_pairs": [
                {
                    "environment": "FixtureEnv",
                    "difficulty": "Data_easy",
                    "front": front,
                    "fish": fish,
                    "trajectories": [
                        {
                            "trajectory": "P000",
                            "frame_count": FRAME_COUNT,
                            "sample_count": 1,
                            "ordinal_start": 0,
                        }
                    ],
                    "pair_index": 0,
                    "ordinal_start": 0,
                }
            ],
        }
        inventory_path = tmp / "inventory.json.gz"
        digest = write_inventory(inventory_path, inventory)
        bindings_path = tmp / "bindings.json"
        bindings_path.write_text(
            json.dumps(
                {
                    "schema": "task373-raw-bindings/1",
                    "objects": {
                        front["path"]: {
                            "key": f"archives/{front['path']}",
                            "version_id": "fixture-front-version",
                        },
                        fish["path"]: {
                            "key": f"archives/{fish['path']}",
                            "version_id": "fixture-fish-version",
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        callbacks = []
        result = generate(
            inventory_path,
            digest,
            source,
            tmp / "output",
            commit,
            ordinals=[0],
            raw_bindings_path=bindings_path,
            sample_callback=lambda path: callbacks.append(path.name),
        )
        if result["written"] != 1 or callbacks != [f"{TASK_ID}_{TASK_NAME}_000000000"]:
            raise RuntimeError("full inventory generation/callback regression")
        print(json.dumps({"schema": "task373-full-self-check/1", "status": "PASS", **result}, sort_keys=True))


if __name__ == "__main__":
    main()
