"""Preparation-only scene/prompt contract; no video generation or media PASS.

Render witnesses must be produced by a future cloud renderer/auditor. Passing
these structural checks alone is not evidence that an object is really visible.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

FRAMES = 81
FPS = 15
ALLOWED_LAYERS = {"background", "static_scenery", "static_surface"}
SCENE_DEPTH = {"sky": 0, "distance": 1, "midground": 2, "foreground": 3, "details": 4}


def _text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required")
    if not value.isascii() or any(c in value for c in "\r\n\t"):
        raise ValueError(f"{field} must be one line of English")
    return value.strip().rstrip(".")


@dataclass(frozen=True)
class Replacement:
    feature_id: str
    layer: str
    source_object: str
    location: str
    target_object: str
    shape: str
    material: str
    color: str
    target_asset_sha256: str
    source_visible_frames: tuple[int, ...]
    target_visible_frames: tuple[int, ...]

    def validate(self) -> None:
        if self.layer not in ALLOWED_LAYERS:
            raise ValueError("A background-edit prompt cannot redesign an interactive entity")
        for name in ("feature_id", "source_object", "location", "target_object", "shape", "material", "color"):
            _text(getattr(self, name), name)
        if not re.fullmatch(r"[0-9a-f]{64}", self.target_asset_sha256):
            raise ValueError("The target object must bind a versioned renderer asset")
        for frames in (self.source_visible_frames, self.target_visible_frames):
            if not frames or any(type(i) is not int or not 0 <= i < FRAMES for i in frames):
                raise ValueError("Every described object needs an in-window visibility witness")
            if tuple(sorted(set(frames))) != frames:
                raise ValueError("Visibility witness frames must be sorted and unique")

    def sentence(self) -> str:
        self.validate()
        return (
            f"Replace {_text(self.source_object, 'source_object')} "
            f"{_text(self.location, 'location')} with {_text(self.target_object, 'target_object')}, "
            f"{_text(self.shape, 'shape')}, made of {_text(self.material, 'material')} "
            f"in {_text(self.color, 'color')}."
        )


@dataclass(frozen=True)
class SceneLayer:
    """A human-facing scene instruction tied to actual replacement witnesses.

    Text and visibility still need a media audit. The link prevents an unrelated
    theme template from being silently substituted for the sample annotation.
    Indoor/top-down views may omit sky and distance; never invent a horizon.
    """
    depth: str
    instruction: str
    feature_ids: tuple[str, ...]


@dataclass(frozen=True)
class BackgroundDescription:
    source_environment: str
    layers: tuple[SceneLayer, ...]
    removal_instruction: str

    def validate(self, replacements: tuple[Replacement, ...]) -> None:
        _text(self.source_environment, "source_environment")
        _text(self.removal_instruction, "removal_instruction")
        if len(self.layers) < 2:
            raise ValueError("Describe the visible scene in depth order, not just a theme")
        known = {item.feature_id for item in replacements}
        covered = set()
        depths = []
        for layer in self.layers:
            if layer.depth not in SCENE_DEPTH:
                raise ValueError("Unknown scene depth")
            _text(layer.instruction, "scene instruction")
            if not layer.feature_ids or not set(layer.feature_ids) <= known:
                raise ValueError("Every scene layer must bind actual replacement witnesses")
            covered.update(layer.feature_ids)
            depths.append(SCENE_DEPTH[layer.depth])
        if depths != sorted(set(depths)):
            raise ValueError("Describe the scene from the far background to foreground details")
        if covered != known:
            raise ValueError("The scene description omits an annotated replacement")

    @classmethod
    def from_dict(cls, value: dict) -> BackgroundDescription:
        return cls(value["source_environment"], tuple(
            SceneLayer(item["depth"], item["instruction"], tuple(item["feature_ids"]))
            for item in value["layers"]
        ), value["removal_instruction"])

    def paragraph(self, target_scene: str, replacements: tuple[Replacement, ...]) -> str:
        self.validate(replacements)
        return (
            " ".join(_text(layer.instruction, "scene instruction") + "." for layer in self.layers)
            + " " + _text(self.removal_instruction, "removal_instruction") + "."
        )


@dataclass(frozen=True)
class ScenePlan:
    trajectory_id: str
    window_start_frame: int
    source_frame_ids: tuple[int, ...]
    target_frame_ids: tuple[int, ...]
    target_scene: str
    replacements: tuple[Replacement, ...]
    renderer_design_sha256: str
    fps: int = FPS
    background: BackgroundDescription | None = None

    def validate(self) -> None:
        _text(self.trajectory_id, "trajectory_id")
        _text(self.target_scene, "target_scene")
        if type(self.window_start_frame) is not int or self.window_start_frame < 0:
            raise ValueError("The source window start must be a nonnegative integer")
        expected = tuple(range(self.window_start_frame, self.window_start_frame + FRAMES))
        if self.source_frame_ids != expected or self.target_frame_ids != expected:
            raise ValueError("Input and Target must represent the same 81 consecutive source frames")
        if self.fps != FPS:
            raise ValueError("Playback must remain 15 FPS; do not stretch a short clip")
        if not re.fullmatch(r"[0-9a-f]{64}", self.renderer_design_sha256):
            raise ValueError("A deterministic renderer design identity is required")
        if not self.replacements or not any(r.layer == "background" for r in self.replacements):
            raise ValueError("A named target environment alone is not a detailed scene plan")
        if not any(r.layer in {"static_scenery", "static_surface"} for r in self.replacements):
            raise ValueError("This task must change scenery/material design as well as the backdrop")
        ids = [r.feature_id for r in self.replacements]
        if len(set(ids)) != len(ids):
            raise ValueError("One source feature cannot silently receive conflicting replacements")
        for replacement in self.replacements:
            replacement.validate()
        if self.background is None:
            raise ValueError("A sample-specific scene-level Background instruction is required")
        self.background.validate(self.replacements)

    def prompt(self) -> str:
        self.validate()
        target_scene = _text(self.target_scene, "target_scene")
        target_scene = re.sub(r"^(?:a|an|the)\s+", "", target_scene, flags=re.IGNORECASE)
        return (
            "Edit only the background and static scenery. Replace "
            + _text(self.background.source_environment, "source_environment")
            + " with a stylized 2D cartoon "
            + target_scene
            + ", matching the original video's simple animated aesthetic. "
            + self.background.paragraph(self.target_scene, self.replacements)
            + " Keep all characters and interactive objects unchanged; preserve their positions, "
            "motion, layout, camera timing, and all 81 moments at 15 FPS (5.4 seconds)."
        )

    def split_group(self) -> str:
        """All eligible windows of a trajectory belong to the same split."""
        return self.trajectory_id

    def candidate_key(self) -> str:
        self.validate()
        logical = [self.trajectory_id, self.window_start_frame, FRAMES, self.renderer_design_sha256]
        return hashlib.sha256(json.dumps(logical, separators=(",", ":")).encode()).hexdigest()


def nonoverlapping_windows(source_num_frames: int) -> tuple[tuple[int, int], ...]:
    """Never pad short footage. Selection/diversity audits are separate."""
    if type(source_num_frames) is not int or source_num_frames < 0:
        raise ValueError("source_num_frames must be a nonnegative integer")
    return tuple((start, FRAMES) for start in range(0, source_num_frames - FRAMES + 1, FRAMES))
