"""Full-window visual measurements and calibrated screening for Task 278."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import av
import numpy as np

from . import config


POLICY_SCHEMA = "task278-training-screening-policy/1"
FEATURE_ROW_SCHEMA = "task278-training-feature-row/1"
METRIC_ROW_SCHEMA = "task278-training-metric-row/1"
THUMBNAIL_WIDTH = 64
THUMBNAIL_HEIGHT = 36
VISUAL_SAMPLE_OFFSETS = (8, 40, 72)
_TEMPORAL_REGIONS = ("early", "middle", "late")
_POLICY_FIELDS = (
    "staging_min_interval_mean_mad",
    "staging_motion_reference",
    "staging_max_dark_frame_fraction",
    "staging_max_flat_frame_fraction",
    "staging_max_histogram_jump",
    "composition_min_mean_luma",
    "composition_max_mean_luma",
    "composition_min_mean_luma_std",
    "composition_contrast_reference",
    "composition_min_edge_energy",
    "composition_edge_reference",
    "scene_distance_threshold",
    "visual_distance_threshold",
    "motion_bin_boundaries",
)


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def freeze_screening_policy(values: dict[str, Any]) -> dict[str, Any]:
    """Validate and content-address one empirically calibrated threshold policy."""

    if values.get("schema") != POLICY_SCHEMA:
        raise ValueError("unexpected training screening policy schema")
    if any(key not in values for key in _POLICY_FIELDS):
        raise ValueError("training screening policy is incomplete")
    if "policy_id" in values:
        raise ValueError("unfrozen policy input must not contain policy_id")
    if any(
        isinstance(values[key], bool) or not isinstance(values[key], (int, float))
        for key in _POLICY_FIELDS
        if key != "motion_bin_boundaries"
    ):
        raise ValueError("screening thresholds must be numeric")
    numeric = {
        key: float(values[key])
        for key in _POLICY_FIELDS
        if key != "motion_bin_boundaries"
    }
    fractions = (
        "staging_max_dark_frame_fraction",
        "staging_max_flat_frame_fraction",
        "staging_max_histogram_jump",
        "scene_distance_threshold",
        "visual_distance_threshold",
    )
    if any(not 0.0 <= numeric[key] <= 1.0 for key in fractions):
        raise ValueError("screening fraction/distance threshold is outside [0, 1]")
    positive = (
        "staging_motion_reference",
        "composition_contrast_reference",
        "composition_edge_reference",
        "scene_distance_threshold",
        "visual_distance_threshold",
    )
    if any(numeric[key] <= 0.0 for key in positive):
        raise ValueError("screening reference/distance must be positive")
    if not (
        0.0
        <= numeric["composition_min_mean_luma"]
        < numeric["composition_max_mean_luma"]
        <= 255.0
    ):
        raise ValueError("composition luma interval is invalid")
    if (
        numeric["composition_min_mean_luma_std"] < 0.0
        or numeric["composition_min_edge_energy"] < 0.0
        or numeric["staging_min_interval_mean_mad"] < 0.0
        or numeric["staging_motion_reference"]
        < numeric["staging_min_interval_mean_mad"]
        or numeric["composition_contrast_reference"]
        < numeric["composition_min_mean_luma_std"]
        or numeric["composition_edge_reference"]
        < numeric["composition_min_edge_energy"]
    ):
        raise ValueError("screening minimum/reference ordering is invalid")
    boundaries = values["motion_bin_boundaries"]
    if (
        not isinstance(boundaries, list)
        or len(boundaries) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in boundaries
        )
        or not 0.0 < float(boundaries[0]) < float(boundaries[1])
    ):
        raise ValueError("motion_bin_boundaries must contain two increasing values")
    identity = {
        **values,
        **numeric,
        "motion_bin_boundaries": [float(value) for value in boundaries],
    }
    return {
        **identity,
        "policy_id": hashlib.sha256(_canonical_json_bytes(identity)).hexdigest(),
    }


def validate_screening_policy(policy: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(policy, dict):
        raise ValueError("training screening policy must be an object")
    policy_id = policy.get("policy_id")
    if (
        not isinstance(policy_id, str)
        or len(policy_id) != 64
        or any(character not in "0123456789abcdef" for character in policy_id)
    ):
        raise ValueError("training screening policy has no valid policy_id")
    identity = {key: value for key, value in policy.items() if key != "policy_id"}
    expected = freeze_screening_policy(identity)
    if expected != policy:
        raise ValueError("training screening policy identity drifted")
    return policy


def load_screening_policy(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_screening_policy(value)


def _packed_gray(frame: av.VideoFrame) -> np.ndarray:
    gray = frame.reformat(
        width=THUMBNAIL_WIDTH,
        height=THUMBNAIL_HEIGHT,
        format="gray",
    )
    plane = gray.planes[0]
    raw = np.frombuffer(bytes(plane), dtype=np.uint8).reshape(
        THUMBNAIL_HEIGHT, plane.line_size
    )
    return raw[:, :THUMBNAIL_WIDTH].copy()


def _histogram(thumbnail: np.ndarray) -> np.ndarray:
    values, _edges = np.histogram(thumbnail, bins=16, range=(0, 256))
    return values.astype(np.float64) / float(thumbnail.size)


def _spatial_descriptor(thumbnail: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            block.mean() / 255.0
            for block in (
                thumbnail[y : y + 9, x : x + 16]
                for y in range(0, THUMBNAIL_HEIGHT, 9)
                for x in range(0, THUMBNAIL_WIDTH, 16)
            )
        ],
        dtype=np.float64,
    )


def _visual_snapshot(thumbnail: np.ndarray) -> np.ndarray:
    rows = np.linspace(0, THUMBNAIL_HEIGHT - 1, 4, dtype=np.int64)
    columns = np.linspace(0, THUMBNAIL_WIDTH - 1, 8, dtype=np.int64)
    return thumbnail[np.ix_(rows, columns)].astype(np.float64).reshape(-1) / 255.0


@dataclass
class _Accumulator:
    candidate: dict[str, Any]
    frame_count: int = 0
    luma_sum: float = 0.0
    luma_std_sum: float = 0.0
    edge_sum: float = 0.0
    dark_frames: int = 0
    flat_frames: int = 0
    histogram_sum: np.ndarray = field(
        default_factory=lambda: np.zeros(16, dtype=np.float64)
    )
    spatial_sum: np.ndarray = field(
        default_factory=lambda: np.zeros(16, dtype=np.float64)
    )
    previous_histogram: np.ndarray | None = None
    maximum_histogram_jump: float = 0.0
    visual_snapshots: dict[int, np.ndarray] = field(default_factory=dict)

    def add(self, thumbnail: np.ndarray, offset: int) -> None:
        mean = float(thumbnail.mean())
        std = float(thumbnail.std())
        horizontal = np.abs(np.diff(thumbnail.astype(np.int16), axis=1)).mean()
        vertical = np.abs(np.diff(thumbnail.astype(np.int16), axis=0)).mean()
        histogram = _histogram(thumbnail)
        if self.previous_histogram is not None:
            jump = float(np.abs(histogram - self.previous_histogram).sum() / 2.0)
            self.maximum_histogram_jump = max(self.maximum_histogram_jump, jump)
        self.previous_histogram = histogram
        self.frame_count += 1
        self.luma_sum += mean
        self.luma_std_sum += std
        self.edge_sum += float((horizontal + vertical) / 2.0)
        self.dark_frames += int(mean < 12.0)
        self.flat_frames += int(std < 8.0)
        self.histogram_sum += histogram
        self.spatial_sum += _spatial_descriptor(thumbnail)
        if offset in VISUAL_SAMPLE_OFFSETS:
            self.visual_snapshots[offset] = _visual_snapshot(thumbnail)

    def finish(self, *, total_video_frames: int) -> dict[str, Any]:
        if self.frame_count != config.WINDOW_FRAMES:
            raise ValueError(
                "feature census did not decode a complete candidate window"
            )
        if set(self.visual_snapshots) != set(VISUAL_SAMPLE_OFFSETS):
            raise ValueError("feature census missed a visual sample offset")
        center = int(self.candidate["window_start_frame"]) + config.WINDOW_FRAMES / 2
        temporal_index = min(2, int(center * 3 / total_video_frames))
        scene = np.concatenate(
            (
                self.histogram_sum / self.frame_count,
                self.spatial_sum / self.frame_count,
            )
        )
        visual = np.concatenate(
            tuple(self.visual_snapshots[offset] for offset in VISUAL_SAMPLE_OFFSETS)
        )
        identity = {
            key: self.candidate[key]
            for key in ("candidate_index", "sample_id", "episode_id", "source_ordinal")
        }
        return {
            "schema": METRIC_ROW_SCHEMA,
            **identity,
            "window_start_frame": int(self.candidate["window_start_frame"]),
            "window_end_frame_exclusive": int(
                self.candidate["window_end_frame_exclusive"]
            ),
            "decoded_frame_count": self.frame_count,
            "mean_luma": round(self.luma_sum / self.frame_count, 9),
            "mean_luma_std": round(self.luma_std_sum / self.frame_count, 9),
            "mean_edge_energy": round(self.edge_sum / self.frame_count, 9),
            "dark_frame_fraction": round(self.dark_frames / self.frame_count, 9),
            "flat_frame_fraction": round(self.flat_frames / self.frame_count, 9),
            "maximum_histogram_jump": round(self.maximum_histogram_jump, 9),
            "interval_mean_mad": float(self.candidate["interval_mean_mad"]),
            "scene_descriptor": [round(float(value), 9) for value in scene],
            "visual_descriptor": [round(float(value), 9) for value in visual],
            "temporal_region": _TEMPORAL_REGIONS[temporal_index],
        }


def extract_candidate_metrics(
    video_path: Path, candidate_rows: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Decode one complete episode once and measure every eligible candidate window."""

    candidates = sorted(candidate_rows, key=lambda row: int(row["candidate_index"]))
    if not candidates:
        return []
    episode_ids = {str(row["episode_id"]) for row in candidates}
    source_ordinals = {int(row["source_ordinal"]) for row in candidates}
    if len(episode_ids) != 1 or len(source_ordinals) != 1:
        raise ValueError("feature extraction accepts exactly one source episode")
    by_start: dict[int, _Accumulator] = {}
    for row in candidates:
        start = int(row["window_start_frame"])
        end = int(row["window_end_frame_exclusive"])
        if end - start != config.WINDOW_FRAMES or start in by_start:
            raise ValueError("candidate feature window is invalid or duplicated")
        by_start[start] = _Accumulator(row)
    decoded_frames = 0
    with av.open(str(video_path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("feature source must contain exactly one video stream")
        stream = streams[0]
        if (
            int(stream.codec_context.width) != config.WIDTH
            or int(stream.codec_context.height) != config.HEIGHT
            or stream.average_rate is None
            or Fraction(stream.average_rate) != Fraction(config.FPS, 1)
        ):
            raise ValueError("feature source media is outside the frozen Task scope")
        for frame_index, frame in enumerate(container.decode(stream)):
            decoded_frames += 1
            window_start = frame_index // config.WINDOW_STRIDE * config.WINDOW_STRIDE
            accumulator = by_start.get(window_start)
            if accumulator is not None:
                accumulator.add(_packed_gray(frame), frame_index - window_start)
    if decoded_frames < config.WINDOW_FRAMES:
        raise ValueError("feature source video is too short")
    return [
        by_start[start].finish(total_video_frames=decoded_frames)
        for start in sorted(by_start)
    ]


def _descriptor_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("feature descriptor shape drifted")
    return float(np.abs(np.asarray(left) - np.asarray(right)).mean())


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _motion_bin(value: float, boundaries: list[float]) -> str:
    if value < boundaries[0]:
        return "low"
    if value < boundaries[1]:
        return "medium"
    return "high"


def _screening_outcome(
    metric: dict[str, Any], policy: dict[str, Any]
) -> dict[str, Any]:
    motion = float(metric["interval_mean_mad"])
    dark = float(metric["dark_frame_fraction"])
    flat = float(metric["flat_frame_fraction"])
    jump = float(metric["maximum_histogram_jump"])
    luma = float(metric["mean_luma"])
    contrast = float(metric["mean_luma_std"])
    edge = float(metric["mean_edge_energy"])
    staging_pass = (
        motion >= policy["staging_min_interval_mean_mad"]
        and dark <= policy["staging_max_dark_frame_fraction"]
        and flat <= policy["staging_max_flat_frame_fraction"]
        and jump <= policy["staging_max_histogram_jump"]
    )
    composition_pass = (
        policy["composition_min_mean_luma"]
        <= luma
        <= policy["composition_max_mean_luma"]
        and contrast >= policy["composition_min_mean_luma_std"]
        and edge >= policy["composition_min_edge_energy"]
    )
    staging_score = (
        sum(
            (
                _clip01(motion / policy["staging_motion_reference"]),
                _clip01(1.0 - dark),
                _clip01(1.0 - flat),
                _clip01(1.0 - jump),
            )
        )
        / 4.0
    )
    luma_midpoint = (
        policy["composition_min_mean_luma"] + policy["composition_max_mean_luma"]
    ) / 2.0
    luma_half_range = (
        policy["composition_max_mean_luma"] - policy["composition_min_mean_luma"]
    ) / 2.0
    composition_score = (
        sum(
            (
                _clip01(1.0 - abs(luma - luma_midpoint) / luma_half_range),
                _clip01(contrast / policy["composition_contrast_reference"]),
                _clip01(edge / policy["composition_edge_reference"]),
            )
        )
        / 3.0
    )
    return {
        "staging_pass": staging_pass,
        "composition_pass": composition_pass,
        "staging_score": round(staging_score, 9),
        "composition_score": round(composition_score, 9),
    }


def apply_screening_policy(
    metric_rows: Iterable[dict[str, Any]], policy: dict[str, Any]
) -> list[dict[str, Any]]:
    """Cluster and screen one episode without using a requested output count."""

    policy = validate_screening_policy(policy)
    metrics = sorted(metric_rows, key=lambda row: int(row["candidate_index"]))
    if not metrics:
        return []
    if any(row.get("schema") != METRIC_ROW_SCHEMA for row in metrics):
        raise ValueError("unexpected training metric row schema")
    if len({str(row["episode_id"]) for row in metrics}) != 1:
        raise ValueError("screening accepts exactly one source episode")

    scene_numbers: list[int] = []
    scene_number = 0
    previous: dict[str, Any] | None = None
    for metric in metrics:
        if previous is not None and _descriptor_distance(
            previous["scene_descriptor"], metric["scene_descriptor"]
        ) > float(policy["scene_distance_threshold"]):
            scene_number += 1
        scene_numbers.append(scene_number)
        previous = metric

    visual_representatives: dict[int, list[list[float]]] = {}
    visual_numbers: list[int] = []
    for metric, current_scene in zip(metrics, scene_numbers, strict=True):
        representatives = visual_representatives.setdefault(current_scene, [])
        matching = next(
            (
                index
                for index, descriptor in enumerate(representatives)
                if _descriptor_distance(descriptor, metric["visual_descriptor"])
                <= float(policy["visual_distance_threshold"])
            ),
            None,
        )
        if matching is None:
            matching = len(representatives)
            representatives.append(metric["visual_descriptor"])
        visual_numbers.append(matching)

    boundaries = [float(value) for value in policy["motion_bin_boundaries"]]
    features: list[dict[str, Any]] = []
    for metric, current_scene, visual_number in zip(
        metrics, scene_numbers, visual_numbers, strict=True
    ):
        identity = {
            key: metric[key]
            for key in ("candidate_index", "sample_id", "episode_id", "source_ordinal")
        }
        features.append(
            {
                "schema": FEATURE_ROW_SCHEMA,
                **identity,
                "screening_policy_id": policy["policy_id"],
                "scene_cluster_id": f"scene-{current_scene:03d}",
                "visual_similarity_cluster_id": (
                    f"scene-{current_scene:03d}-visual-{visual_number:03d}"
                ),
                "motion_difficulty_bin": _motion_bin(
                    float(metric["interval_mean_mad"]), boundaries
                ),
                "temporal_region": metric["temporal_region"],
                **_screening_outcome(metric, policy),
                "measurements": {
                    key: metric[key]
                    for key in (
                        "decoded_frame_count",
                        "mean_luma",
                        "mean_luma_std",
                        "mean_edge_energy",
                        "dark_frame_fraction",
                        "flat_frame_fraction",
                        "maximum_histogram_jump",
                        "interval_mean_mad",
                    )
                },
            }
        )
    return features
