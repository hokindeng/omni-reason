from __future__ import annotations

import hashlib

PROMPT = (
    "Highlight pylons in yellow, road barriers in red, cones in pink, construction signs in cyan, "
    "and temporary construction barriers in purple. Add a translucent mask over each highlighted "
    "facility and place its readable class name beside the mask. Apply these edits in every frame "
    "while preserving the original scene, timing, geometry, and camera motion. Do not highlight "
    "ordinary permanent signs or any other objects."
)


def prompt_sha256() -> str:
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
