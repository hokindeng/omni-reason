"""Portable seeded tracking-error episode construction."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Sequence

from .config import DEFAULT_CONFIG, PipelineConfig


ERROR_TYPES = (
    "drift",
    "wrong_target_jump",
    "lag_or_freeze",
    "scale_distortion",
    "premature_disappearance",
)


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2.0

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    def validate(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("box contains non-finite geometry")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("box width and height must be positive")

    def translate(self, dx: float, dy: float) -> "Box":
        return Box(self.x + dx, self.y + dy, self.width, self.height)

    def scale_about_center(self, factor: float) -> "Box":
        width = self.width * factor
        height = self.height * factor
        return Box(
            self.center_x - width / 2.0, self.center_y - height / 2.0, width, height
        )

    def to_list(self) -> list[float]:
        return [self.x, self.y, self.width, self.height]


@dataclass(frozen=True)
class Episode:
    type: str
    frame_start: int
    frame_end: int
    params: dict[str, Any]

    @property
    def length(self) -> int:
        return self.frame_end - self.frame_start

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "params": self.params,
        }


@dataclass(frozen=True)
class CorruptionPlan:
    seed: str
    version: str
    episodes: tuple[Episode, ...]
    corrupted_frame_ratio: float
    input_boxes: tuple[Box | None, ...]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "version": self.version,
            "episodes": [episode.to_metadata() for episode in self.episodes],
            "corrupted_frame_ratio": self.corrupted_frame_ratio,
        }


class HashStream:
    """Language-runtime-independent SHA-256 counter stream."""

    def __init__(self, seed_digest: bytes):
        if len(seed_digest) != 32:
            raise ValueError("seed digest must be 32 bytes")
        self._seed_digest = seed_digest
        self._counter = 0
        self._words: list[int] = []

    def _refill(self) -> None:
        block = hashlib.sha256(
            self._seed_digest + struct.pack(">Q", self._counter)
        ).digest()
        self._counter += 1
        self._words.extend(struct.unpack(">QQQQ", block))

    def word(self) -> int:
        if not self._words:
            self._refill()
        return self._words.pop(0)

    def randbelow(self, upper: int) -> int:
        if upper <= 0:
            raise ValueError("upper must be positive")
        modulus = 1 << 64
        limit = modulus - (modulus % upper)
        while True:
            value = self.word()
            if value < limit:
                return value % upper

    def randint(self, lower: int, upper: int) -> int:
        if upper < lower:
            raise ValueError("invalid integer range")
        return lower + self.randbelow(upper - lower + 1)

    def uniform_half_open(self, lower: float, upper: float) -> float:
        if not upper > lower:
            raise ValueError("invalid float range")
        fraction = self.word() / float(1 << 64)
        return lower + (upper - lower) * fraction

    def choice(self, values: Sequence[Any]) -> Any:
        if not values:
            raise ValueError("cannot choose from an empty sequence")
        return values[self.randbelow(len(values))]


def canonical_seed_preimage(
    sequence_id: str, window_start: int, corruption_version: str
) -> bytes:
    if not sequence_id or "\n" in sequence_id:
        raise ValueError("sequence_id must be non-empty and contain no newline")
    if window_start < 0:
        raise ValueError("window_start must be non-negative")
    return f"{sequence_id}\n{window_start}\n{corruption_version}".encode("utf-8")


def compute_seed(sequence_id: str, window_start: int, corruption_version: str) -> bytes:
    return hashlib.sha256(
        canonical_seed_preimage(sequence_id, window_start, corruption_version)
    ).digest()


def _schedule_episodes(
    stream: HashStream, error_types: list[str], config: PipelineConfig
) -> list[tuple[int, int]]:
    minimum_lengths = [
        10 if value == "premature_disappearance" else 1 for value in error_types
    ]
    total_minimum = max(config.min_corrupted_frames, sum(minimum_lengths))
    total_corrupted = stream.randint(total_minimum, config.max_corrupted_frames)
    if len(error_types) == 1:
        lengths = [total_corrupted]
    else:
        first_minimum, second_minimum = minimum_lengths
        first_length = stream.randint(first_minimum, total_corrupted - second_minimum)
        lengths = [first_length, total_corrupted - first_length]
    schedules: list[tuple[tuple[int, int], ...]] = []
    if len(lengths) == 1:
        length = lengths[0]
        for start in range(config.anchor_frames, config.output_frames - length + 1):
            schedules.append(((start, start + length),))
    else:
        first_length, second_length = lengths
        for first_start in range(
            config.anchor_frames, config.output_frames - first_length + 1
        ):
            first_end = first_start + first_length
            for second_start in range(
                first_end + 1, config.output_frames - second_length + 1
            ):
                schedules.append(
                    (
                        (first_start, first_end),
                        (second_start, second_start + second_length),
                    )
                )
    if not schedules:
        raise ValueError("no episode schedule satisfies the frozen constraints")
    return list(schedules[stream.randbelow(len(schedules))])


def _box_intersects_frame(box: Box, frame_width: int, frame_height: int) -> bool:
    return (
        box.x + box.width > 0
        and box.y + box.height > 0
        and box.x < frame_width
        and box.y < frame_height
    )


def _build_episode(
    *,
    error_type: str,
    frame_start: int,
    frame_end: int,
    stream: HashStream,
    gt_boxes: Sequence[Box],
    frame_width: int,
    frame_height: int,
) -> Episode:
    length = frame_end - frame_start
    if error_type == "drift":
        angle = stream.uniform_half_open(0.0, 2.0 * math.pi)
        params = {
            "angle_radians": angle,
            "final_offset_diagonal_ratio": 1.0,
            "progression": "linear-cumulative",
        }
    elif error_type == "wrong_target_jump":
        initial_angle = stream.uniform_half_open(0.0, 2.0 * math.pi)
        distance = 1.5 * max(box.diagonal for box in gt_boxes[frame_start:frame_end])
        selected: tuple[int, float] | None = None
        for candidate_index in range(64):
            angle = (initial_angle + candidate_index * (2.0 * math.pi / 64.0)) % (
                2.0 * math.pi
            )
            dx = distance * math.cos(angle)
            dy = distance * math.sin(angle)
            if any(
                _box_intersects_frame(
                    gt_boxes[t].translate(dx, dy), frame_width, frame_height
                )
                for t in range(frame_start, frame_end)
            ):
                selected = (candidate_index, angle)
                break
        if selected is None:
            raise ValueError("wrong_target_jump_no_visible_offset")
        candidate_index, angle = selected
        params = {
            "angle_radians": angle,
            "direction_candidate_index": candidate_index,
            "offset_pixels": distance,
            "minimum_gt_diagonal_ratio": 1.5,
            "trajectory": "constant-translation-from-gt",
        }
    elif error_type == "lag_or_freeze":
        submode = stream.choice(("fixed_lag", "freeze"))
        if submode == "fixed_lag":
            lag = stream.randint(8, frame_start)
            params = {"submode": submode, "lag_frames": lag}
        else:
            params = {
                "submode": submode,
                "history_frame": frame_start - 8,
                "initial_lag_frames": 8,
                "final_lag_frames": 8 + length - 1,
            }
    elif error_type == "scale_distortion":
        branch = stream.choice(("shrink", "enlarge"))
        bounds = (0.4, 0.7) if branch == "shrink" else (1.5, 2.5)
        factor = stream.uniform_half_open(*bounds)
        params = {
            "branch": branch,
            "scale_factor": factor,
            "range_lower_inclusive": bounds[0],
            "range_upper_inclusive": bounds[1],
            "preserve_center": True,
            "preserve_aspect_ratio": True,
        }
    elif error_type == "premature_disappearance":
        if length < 10:
            raise ValueError("premature_disappearance must last at least 10 frames")
        visible = sum(
            _box_intersects_frame(gt_boxes[t], frame_width, frame_height)
            for t in range(frame_start, frame_end)
        )
        if visible < 10:
            raise ValueError("disappearance_insufficient_visible_gt")
        params = {"no_box": True, "visible_gt_frames": visible}
    else:
        raise ValueError(f"unknown error type: {error_type}")
    return Episode(error_type, frame_start, frame_end, params)


def _apply_episode(
    output: list[Box | None], episode: Episode, gt_boxes: Sequence[Box]
) -> None:
    if episode.type == "drift":
        angle = float(episode.params["angle_radians"])
        for offset, frame_index in enumerate(
            range(episode.frame_start, episode.frame_end), start=1
        ):
            gt = gt_boxes[frame_index]
            distance = gt.diagonal * (offset / episode.length)
            output[frame_index] = gt.translate(
                distance * math.cos(angle), distance * math.sin(angle)
            )
    elif episode.type == "wrong_target_jump":
        angle = float(episode.params["angle_radians"])
        distance = float(episode.params["offset_pixels"])
        dx = distance * math.cos(angle)
        dy = distance * math.sin(angle)
        for frame_index in range(episode.frame_start, episode.frame_end):
            output[frame_index] = gt_boxes[frame_index].translate(dx, dy)
    elif episode.type == "lag_or_freeze":
        if episode.params["submode"] == "fixed_lag":
            lag = int(episode.params["lag_frames"])
            for frame_index in range(episode.frame_start, episode.frame_end):
                output[frame_index] = gt_boxes[frame_index - lag]
        else:
            frozen = gt_boxes[int(episode.params["history_frame"])]
            for frame_index in range(episode.frame_start, episode.frame_end):
                output[frame_index] = frozen
    elif episode.type == "scale_distortion":
        factor = float(episode.params["scale_factor"])
        for frame_index in range(episode.frame_start, episode.frame_end):
            output[frame_index] = gt_boxes[frame_index].scale_about_center(factor)
    elif episode.type == "premature_disappearance":
        for frame_index in range(episode.frame_start, episode.frame_end):
            output[frame_index] = None
    else:
        raise ValueError(f"unknown episode type: {episode.type}")


def build_corruption_plan(
    sequence_id: str,
    window_start: int,
    gt_boxes: Sequence[Box],
    frame_width: int,
    frame_height: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> CorruptionPlan:
    config.validate()
    if len(gt_boxes) != config.output_frames:
        raise ValueError(
            f"expected {config.output_frames} GT boxes, got {len(gt_boxes)}"
        )
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    for box in gt_boxes:
        box.validate()
    seed_digest = compute_seed(sequence_id, window_start, config.corruption_version)
    stream = HashStream(seed_digest)
    episode_count = stream.randint(1, 2)
    error_types = [stream.choice(ERROR_TYPES) for _ in range(episode_count)]
    schedule = _schedule_episodes(stream, error_types, config)
    episodes = tuple(
        _build_episode(
            error_type=error_type,
            frame_start=frame_start,
            frame_end=frame_end,
            stream=stream,
            gt_boxes=gt_boxes,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        for error_type, (frame_start, frame_end) in zip(
            error_types, schedule, strict=True
        )
    )
    input_boxes: list[Box | None] = list(gt_boxes)
    for episode in episodes:
        _apply_episode(input_boxes, episode, gt_boxes)
    corrupted_frames = sum(episode.length for episode in episodes)
    ratio = corrupted_frames / config.output_frames
    if not 0.30 <= ratio <= 0.70:
        raise AssertionError("constructed corruption ratio violates frozen bounds")
    if any(
        input_boxes[index] != gt_boxes[index] for index in range(config.anchor_frames)
    ):
        raise AssertionError("constructed corruption altered the identity anchor")
    return CorruptionPlan(
        seed=seed_digest.hex(),
        version=config.corruption_version,
        episodes=episodes,
        corrupted_frame_ratio=ratio,
        input_boxes=tuple(input_boxes),
    )
