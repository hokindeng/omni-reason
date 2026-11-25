"""Frozen Task_399 taxonomy, media contract, and candidate mapping."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

TASK_ID = "Task_399"
TASK_NAME = "shot_transition_boundary_annotation_video_generation"
PIPELINE_VERSION = "0.2.0"
TAXONOMY_VERSION = "task399-transition-taxonomy/1"
ANNOTATION_LAYOUT_VERSION = "task399-annotation-layout/1"

WIDTH = 512
HEIGHT = 288
FPS = 16
NUM_FRAMES = 128
MAX_CANDIDATES = 10_000
BASE_SEED = 399_000_000

TRANSITION_TYPES = (
    "hard_cut",
    "cross_dissolve",
    "fade_in_from_black",
    "fade_out_to_black",
    "dip_to_black",
    "dip_to_white",
    "wipe_left",
    "wipe_right",
    "wipe_up",
    "wipe_down",
    "slide_left",
    "slide_right",
    "push_left",
    "push_right",
    "iris_open",
    "iris_close",
    "zoom_in_transition",
    "zoom_out_transition",
)

TYPE_LABELS = {
    "hard_cut": "HARD CUT",
    "cross_dissolve": "CROSS DISSOLVE",
    "fade_in_from_black": "FADE IN FROM BLACK",
    "fade_out_to_black": "FADE OUT TO BLACK",
    "dip_to_black": "DIP TO BLACK",
    "dip_to_white": "DIP TO WHITE",
    "wipe_left": "WIPE LEFT",
    "wipe_right": "WIPE RIGHT",
    "wipe_up": "WIPE UP",
    "wipe_down": "WIPE DOWN",
    "slide_left": "SLIDE LEFT",
    "slide_right": "SLIDE RIGHT",
    "push_left": "PUSH LEFT",
    "push_right": "PUSH RIGHT",
    "iris_open": "IRIS OPEN",
    "iris_close": "IRIS CLOSE",
    "zoom_in_transition": "ZOOM IN TRANSITION",
    "zoom_out_transition": "ZOOM OUT TRANSITION",
}

TYPE_COLORS_RGB = {
    "hard_cut": (255, 70, 70),
    "cross_dissolve": (255, 80, 220),
    "fade_in_from_black": (255, 210, 55),
    "fade_out_to_black": (255, 170, 45),
    "dip_to_black": (255, 210, 55),
    "dip_to_white": (255, 235, 120),
    "wipe_left": (50, 225, 240),
    "wipe_right": (50, 225, 240),
    "wipe_up": (50, 225, 240),
    "wipe_down": (50, 225, 240),
    "slide_left": (80, 245, 130),
    "slide_right": (80, 245, 130),
    "push_left": (80, 150, 255),
    "push_right": (80, 150, 255),
    "iris_open": (185, 100, 255),
    "iris_close": (185, 100, 255),
    "zoom_in_transition": (245, 245, 245),
    "zoom_out_transition": (245, 245, 245),
}

_PROMPT_COLOR_MAP = "; ".join(
    f"{TYPE_LABELS[transition_type]}={','.join(map(str, TYPE_COLORS_RGB[transition_type]))}"
    for transition_type in TRANSITION_TYPES
)
PROMPT = (
    "Identify every shot transition in the input video and preserve the complete video, frame "
    "order, and timing. Use this exact annotation format during each event's context window: "
    "a dark translucent top band with line 1 'TRANSITION i/3 | TYPE', line 2 'START xxx END xxx "
    "DURATION xx FRAME(S)', and line 3 'CURRENT FRAME xxx | ACTIVE TRANSITION' during the "
    "inclusive transition interval or 'CONTEXT' outside it; and a dark translucent bottom band "
    "with a full-video timeline, a cue-colored inclusive START-to-END interval, white START and "
    "END ticks, and a white current-frame marker. Only during the inclusive transition interval, "
    "draw a 4-pixel cue-colored border around the full frame; do not draw that border on "
    "context-only frames. Use this fixed cue-color map in RGB: "
    + _PROMPT_COLOR_MAP
    + ". Color is only a secondary cue: the readable TYPE, START, END, DURATION, event index, "
    "current frame, and ACTIVE/CONTEXT status text are mandatory.\n"
)


@dataclass(frozen=True)
class SceneConfig:
    scene_id: str
    seed: int
    background_start_rgb: tuple[int, int, int]
    background_end_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    secondary_rgb: tuple[int, int, int]
    grid_spacing: int
    shape_phase: int
    motion_dx: int
    motion_dy: int


@dataclass(frozen=True)
class TransitionEvent:
    event_index: int
    transition_type: str
    type_label: str
    start_frame: int
    end_frame: int
    duration_frames: int
    display_start_frame: int
    display_end_frame: int
    from_state: str
    to_state: str
    cue_color_rgb: tuple[int, int, int]


@dataclass(frozen=True)
class CandidateConfig:
    candidate_index: int
    candidate_id: str
    seed: int
    sample_id: str
    scenes: tuple[SceneConfig, ...]
    transitions: tuple[TransitionEvent, ...]

    def as_optional(self, *, encoder_identity: str) -> dict[str, Any]:
        payload = {
            "candidate_index": self.candidate_index,
            "candidate_id": self.candidate_id,
            "seed": self.seed,
            "taxonomy_version": TAXONOMY_VERSION,
            "annotation_layout_version": ANNOTATION_LAYOUT_VERSION,
            "render": {
                "width": WIDTH,
                "height": HEIGHT,
                "fps": FPS,
                "num_frames": NUM_FRAMES,
                "pixel_format": "rgb24",
                "output_pixel_format": "yuv420p",
                "audio": False,
            },
            "encoder_identity": encoder_identity,
            "scenes": [asdict(scene) for scene in self.scenes],
            "transitions": [asdict(event) for event in self.transitions],
        }
        return json.loads(json.dumps(payload, sort_keys=True))


def _stable_int(seed: int, namespace: str, upper_bound: int) -> int:
    if upper_bound <= 0:
        raise ValueError("upper_bound must be positive")
    payload = f"{seed}:{namespace}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % upper_bound


def _stable_choice(seed: int, namespace: str, values: tuple[int, ...]) -> int:
    return values[_stable_int(seed, namespace, len(values))]


def _scene_config(seed: int, scene_index: int) -> SceneConfig:

    def vivid_color(offset: int) -> tuple[int, int, int]:
        return tuple(
            45 + _stable_int(seed, f"scene:{scene_index}:color:{offset}:channel:{channel}", 176)
            for channel in range(3)
        )

    return SceneConfig(
        scene_id=f"scene-{scene_index}",
        seed=seed + scene_index,
        background_start_rgb=vivid_color(11),
        background_end_rgb=vivid_color(23),
        accent_rgb=vivid_color(37),
        secondary_rgb=vivid_color(53),
        grid_spacing=_stable_choice(seed, f"scene:{scene_index}:grid", (24, 28, 32, 36, 40)),
        shape_phase=_stable_int(seed, f"scene:{scene_index}:phase", NUM_FRAMES),
        motion_dx=_stable_choice(seed, f"scene:{scene_index}:motion-dx", (-3, -2, 2, 3)),
        motion_dy=_stable_choice(seed, f"scene:{scene_index}:motion-dy", (-2, -1, 1, 2)),
    )


def _ordered_transition_types(seed: int) -> list[str]:
    selected = sorted(
        TRANSITION_TYPES,
        key=lambda item: hashlib.sha256(f"{seed}:transition:{item}".encode()).digest(),
    )[:3]
    ordered: list[str] = []
    if "fade_in_from_black" in selected:
        ordered.append("fade_in_from_black")
    ordered.extend(
        item
        for item in selected
        if item not in {"fade_in_from_black", "fade_out_to_black"}
    )
    if "fade_out_to_black" in selected:
        ordered.append("fade_out_to_black")
    if len(ordered) != 3 or len(set(ordered)) != 3:
        raise AssertionError("candidate transition selection must contain three unique types")
    return ordered


def _duration(transition_type: str, seed: int, event_index: int) -> int:
    if transition_type == "hard_cut":
        return 1
    if transition_type in {"dip_to_black", "dip_to_white"}:
        return _stable_choice(seed, f"event:{event_index}:duration", (12, 14, 16))
    return _stable_choice(seed, f"event:{event_index}:duration", (8, 10, 12))


def candidate_config(candidate_index: int) -> CandidateConfig:
    if isinstance(candidate_index, bool) or not isinstance(candidate_index, int):
        raise TypeError("candidate_index must be an integer")
    if not 0 <= candidate_index < MAX_CANDIDATES:
        raise ValueError(f"candidate_index must be in 0..{MAX_CANDIDATES - 1}")

    seed = BASE_SEED + candidate_index
    ordered_types = _ordered_transition_types(seed)
    anchors = [
        base + _stable_int(seed, f"event:{index}:anchor-jitter", 7) - 3
        for index, base in enumerate((28, 62, 96))
    ]

    scene_index = 0
    initial_state = "black" if ordered_types[0] == "fade_in_from_black" else "scene-0"
    current_state = initial_state
    max_scene_index = 0 if current_state.startswith("scene-") else -1
    events: list[TransitionEvent] = []

    for event_index, transition_type in enumerate(ordered_types):
        duration = _duration(transition_type, seed, event_index)
        if transition_type == "fade_in_from_black":
            if event_index != 0 or current_state != "black":
                raise AssertionError("fade_in_from_black must be the first event")
            start_frame = 0
            to_state = "scene-0"
            max_scene_index = max(max_scene_index, 0)
        elif transition_type == "fade_out_to_black":
            if event_index != 2 or not current_state.startswith("scene-"):
                raise AssertionError("fade_out_to_black must be the final event")
            start_frame = NUM_FRAMES - duration
            to_state = "black"
        else:
            start_frame = anchors[event_index]
            if not current_state.startswith("scene-"):
                raise AssertionError("internal transition requires an outgoing scene")
            scene_index += 1
            to_state = f"scene-{scene_index}"
            max_scene_index = max(max_scene_index, scene_index)

        end_frame = start_frame + duration - 1
        if not 0 <= start_frame <= end_frame < NUM_FRAMES:
            raise AssertionError("transition interval exceeds media timeline")
        events.append(
            TransitionEvent(
                event_index=event_index,
                transition_type=transition_type,
                type_label=TYPE_LABELS[transition_type],
                start_frame=start_frame,
                end_frame=end_frame,
                duration_frames=duration,
                display_start_frame=max(0, start_frame - 6),
                display_end_frame=min(NUM_FRAMES - 1, end_frame + 8),
                from_state=current_state,
                to_state=to_state,
                cue_color_rgb=TYPE_COLORS_RGB[transition_type],
            )
        )
        current_state = to_state

    for left, right in zip(events, events[1:]):
        if left.end_frame >= right.start_frame:
            raise AssertionError("transition intervals must not overlap")
        if left.to_state != right.from_state:
            raise AssertionError("transition state continuity is invalid")

    scenes = tuple(_scene_config(seed, index) for index in range(max_scene_index + 1))
    candidate_id = f"candidate-{candidate_index:09d}"
    sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
    return CandidateConfig(
        candidate_index=candidate_index,
        candidate_id=candidate_id,
        seed=seed,
        sample_id=sample_id,
        scenes=scenes,
        transitions=tuple(events),
    )


def canonical_config_digest(config: CandidateConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
