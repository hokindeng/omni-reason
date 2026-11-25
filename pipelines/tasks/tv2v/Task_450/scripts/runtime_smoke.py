#!/usr/bin/env python3
"""Exercise the exact textured pyrender/OpenGL path without external assets."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import trimesh
from PIL import Image

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import pyrender


def main() -> int:
    mesh = trimesh.creation.box()
    uv = np.zeros((len(mesh.vertices), 2), dtype=np.float64)
    texture = Image.new("RGB", (2, 2), (180, 90, 45))
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=texture)
    scene = pyrender.Scene(
        bg_color=[0.04, 0.05, 0.07, 1.0],
        ambient_light=[0.3, 0.3, 0.3],
    )
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
    camera = pyrender.PerspectiveCamera(yfov=math.radians(50.0))
    pose = np.eye(4)
    pose[2, 3] = 3.0
    scene.add(camera, pose=pose)
    scene.add(
        pyrender.DirectionalLight(color=np.ones(3), intensity=3.0),
        pose=pose,
    )
    renderer = pyrender.OffscreenRenderer(64, 64)
    try:
        color, depth = renderer.render(scene)
    finally:
        renderer.delete()
    if color.shape != (64, 64, 3) or int(np.count_nonzero(depth > 0.0)) == 0:
        raise RuntimeError("textured offscreen renderer smoke test failed")
    print(
        "PASS "
        f"pyrender={pyrender.__version__} "
        f"pixels={int(np.count_nonzero(depth > 0.0))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
