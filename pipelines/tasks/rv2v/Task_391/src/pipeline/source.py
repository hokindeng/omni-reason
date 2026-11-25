"""Deterministic DexYCB sequence, event, and complementary-camera pairing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from . import config


class CandidateExclusion(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    subject: str
    sequence: str
    sequence_index: int
    camera_serial: str
    camera_index: int
    sequence_root: Path

    @property
    def source_id(self) -> str:
        return f"{self.subject}/{self.sequence}/{self.camera_serial}"

    @property
    def raw_uri(self) -> str:
        uri = f"{config.RAW_PREFIX}/payloads/archives/{self.subject}.tar.gz"
        if self.subject == config.GATE_B_RAW_SUBJECT:
            return f"{uri}?versionId={config.GATE_B_RAW_VERSION_ID}"
        return uri


@dataclass(frozen=True)
class SequencePlan:
    ycb_ids: tuple[int, ...]
    grasp_index: int
    target_ycb_id: int
    target_name: str
    input_frame_ids: tuple[int, ...]
    target_frame_ids: tuple[int, ...]
    lift_motion_onset_frame: int
    baseline_translation_m: tuple[float, float, float]
    onset_displacement_m: float
    max_target_displacement_m: float
    num_source_frames: int


@dataclass(frozen=True)
class Visibility:
    probe_frames: tuple[int, ...]
    target_pixels: tuple[int, ...]
    visible_distractor_ids: tuple[int, ...]
    visible_distractor_min_pixels: tuple[int, ...]
    object_centroids: tuple[tuple[int, float, float], ...]
    hand_visible: tuple[bool, ...]
    hand_selection_area_gap_pixels: tuple[float | None, ...]
    hand_target_gap_pixels: tuple[float | None, ...]
    final_target_gap_pixels: float | None
    nearest_distractor_gap_pixels: float | None
    contact_proxy_frame: int
    target_visual_description: str
    rgb_mean_min: float
    rgb_mean_max: float
    rgb_contrast_min: float


@dataclass(frozen=True)
class ReferenceSelection:
    candidate: Candidate
    visibility: Visibility
    shared_distractor_ids: tuple[int, ...]
    complementarity_score: float


def _load_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CandidateExclusion("invalid-sequence-metadata")
    return value


def enumerate_candidates(dataset_root: Path) -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    for subject_index, subject in enumerate(config.SUBJECTS):
        subject_root = dataset_root / subject
        if not subject_root.is_dir():
            continue
        sequences = sorted(
            item
            for item in subject_root.iterdir()
            if item.is_dir() and (item / "meta.yml").is_file()
        )
        if len(sequences) != 100:
            raise ValueError(
                f"{subject} must expose all 100 sequence metadata directories; found {len(sequences)}"
            )
        for sequence_index, sequence_root in enumerate(sequences):
            meta = _load_yaml(sequence_root / "meta.yml")
            serials = tuple(str(item) for item in meta.get("serials", ()))
            if serials != config.SERIALS:
                raise ValueError(
                    f"unexpected camera order for {subject}/{sequence_root.name}"
                )
            for camera_index, serial in enumerate(serials):
                ordinal = subject_index * 800 + sequence_index * 8 + camera_index + 1
                candidates.append(
                    Candidate(
                        ordinal=ordinal,
                        subject=subject,
                        sequence=sequence_root.name,
                        sequence_index=sequence_index,
                        camera_serial=serial,
                        camera_index=camera_index,
                        sequence_root=sequence_root,
                    )
                )
    if not candidates:
        raise ValueError("no complete DexYCB subject directory found")
    return tuple(candidates)


def _normalize_translation(values: np.ndarray) -> np.ndarray:
    finite = values[np.all(np.isfinite(values), axis=1)]
    if not len(finite):
        raise CandidateExclusion("missing-target-object-pose")
    scale = 1000.0 if float(np.median(np.linalg.norm(finite, axis=1))) > 10.0 else 1.0
    return values / scale


def analyze_sequence(sequence_root: Path) -> SequencePlan:
    meta = _load_yaml(sequence_root / "meta.yml")
    ycb_ids = tuple(int(item) for item in meta.get("ycb_ids", ()))
    grasp_index = int(meta.get("ycb_grasp_ind", -1))
    if not ycb_ids or grasp_index < 0 or grasp_index >= len(ycb_ids):
        raise CandidateExclusion("invalid-grasp-object-index")
    target_ycb_id = ycb_ids[grasp_index]
    if target_ycb_id not in config.YCB_NAMES:
        raise CandidateExclusion("unknown-grasp-object-category")

    pose_path = sequence_root / "pose.npz"
    if not pose_path.is_file():
        raise CandidateExclusion("missing-sequence-pose")
    with np.load(pose_path, allow_pickle=False) as pose:
        pose_y = np.asarray(pose["pose_y"], dtype=np.float64)
    if pose_y.ndim != 3 or pose_y.shape[1] <= grasp_index or pose_y.shape[2] < 7:
        raise CandidateExclusion("invalid-sequence-pose-shape")
    translations = _normalize_translation(pose_y[:, grasp_index, -3:])
    valid = np.all(np.isfinite(translations), axis=1) & np.any(
        translations != 0.0, axis=1
    )
    baseline_indices = np.flatnonzero(valid[: max(config.BASELINE_FRAMES, 1)])
    if len(baseline_indices) < 3:
        raise CandidateExclusion("insufficient-initial-target-pose")
    baseline = np.median(translations[baseline_indices], axis=0)
    displacement = np.linalg.norm(translations - baseline, axis=1)
    displacement[~valid] = 0.0

    target_start = config.TARGET_START_FRAME
    target_end = target_start + config.TARGET_FRAMES
    if target_start != config.INPUT_FRAMES or target_end > len(displacement):
        raise CandidateExclusion("sequence-too-short-for-adjacent-windows")
    earliest = max(config.MIN_LIFT_ONSET_FRAME, target_start)
    latest = min(len(displacement), target_end) - config.MOTION_SUSTAIN_FRAMES
    if latest < earliest:
        raise CandidateExclusion("sequence-too-short-for-lift-evidence")
    moving = displacement >= config.MOTION_THRESHOLD_METERS
    onset = None
    for frame in range(earliest, latest + 1):
        end = frame + config.MOTION_SUSTAIN_FRAMES
        if end <= len(moving) and bool(np.all(moving[frame:end])):
            onset = frame
            break
    if onset is None:
        raise CandidateExclusion("no-sustained-target-lift-motion")

    return SequencePlan(
        ycb_ids=ycb_ids,
        grasp_index=grasp_index,
        target_ycb_id=target_ycb_id,
        target_name=config.YCB_NAMES[target_ycb_id],
        input_frame_ids=tuple(range(target_start)),
        target_frame_ids=tuple(range(target_start, target_end)),
        lift_motion_onset_frame=onset,
        baseline_translation_m=tuple(float(item) for item in baseline),
        onset_displacement_m=float(displacement[onset]),
        max_target_displacement_m=float(np.max(displacement[target_start:target_end])),
        num_source_frames=int(pose_y.shape[0]),
    )


def _rgb_quality(camera_root: Path, frame_ids: tuple[int, ...]) -> tuple[float, float, float]:
    means: list[float] = []
    contrasts: list[float] = []
    for frame in frame_ids:
        image = cv2.imread(str(camera_root / f"color_{frame:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise CandidateExclusion("missing-input-rgb")
        means.append(float(np.mean(image)))
        contrasts.append(float(np.std(image)))
    minimum_mean = min(means)
    maximum_mean = max(means)
    minimum_contrast = min(contrasts)
    if (
        minimum_mean < config.MIN_RGB_MEAN
        or maximum_mean > config.MAX_RGB_MEAN
        or minimum_contrast < config.MIN_RGB_CONTRAST
    ):
        raise CandidateExclusion("input-exposure-or-contrast-failed")
    return minimum_mean, maximum_mean, minimum_contrast


def camera_visibility(candidate: Candidate, plan: SequencePlan) -> Visibility:
    probe_frames = plan.input_frame_ids
    target_pixels: list[int] = []
    distractor_pixels: dict[int, list[int]] = {
        item: [] for item in plan.ycb_ids if item != plan.target_ycb_id
    }
    hand_visible: list[bool] = []
    hand_selection_area_gaps: list[float | None] = []
    hand_target_gaps: list[float | None] = []
    final_object_gaps: dict[int, float] = {}
    final_centroids: dict[int, tuple[float, float]] = {}
    camera_root = candidate.sequence_root / candidate.camera_serial
    rgb_mean_min, rgb_mean_max, rgb_contrast_min = _rgb_quality(
        camera_root, probe_frames
    )
    for frame in probe_frames:
        label_path = camera_root / f"labels_{frame:06d}.npz"
        if not label_path.is_file():
            raise CandidateExclusion("missing-visibility-label")
        with np.load(label_path, allow_pickle=False) as label:
            segmentation = np.asarray(label["seg"])
        target_mask = segmentation == plan.target_ycb_id
        hand_mask = segmentation == config.HAND_SEGMENTATION_ID
        selection_area_mask = np.isin(segmentation, plan.ycb_ids)
        hand_visible.append(bool(np.any(hand_mask)))
        hand_selection_area_gaps.append(
            _mask_gap_pixels(selection_area_mask, hand_mask)
            if np.any(hand_mask)
            else None
        )
        target_pixels.append(int(np.count_nonzero(target_mask)))
        hand_target_gaps.append(
            _mask_gap_pixels(target_mask, hand_mask) if np.any(hand_mask) else None
        )
        for object_id in plan.ycb_ids:
            object_mask = segmentation == object_id
            if object_id != plan.target_ycb_id:
                distractor_pixels[object_id].append(int(np.count_nonzero(object_mask)))
            if frame == probe_frames[-1] and np.any(object_mask):
                ys, xs = np.nonzero(object_mask)
                height, width = segmentation.shape[:2]
                final_centroids[object_id] = (
                    float(np.mean(xs)) / float(width),
                    float(np.mean(ys)) / float(height),
                )
                if object_id != plan.target_ycb_id and np.any(hand_mask):
                    final_object_gaps[object_id] = _mask_gap_pixels(
                        object_mask, hand_mask
                    )
    if min(target_pixels) < config.MIN_TARGET_PIXELS:
        raise CandidateExclusion("prompt-target-not-consistently-visible-in-input")
    observed_selection_gaps = [
        item for item in hand_selection_area_gaps if item is not None
    ]
    if (
        observed_selection_gaps
        and min(observed_selection_gaps)
        < config.MIN_HAND_SELECTION_AREA_GAP_PIXELS
    ):
        raise CandidateExclusion("input-hand-in-object-selection-area")
    visible_distractors = tuple(
        sorted(
            object_id
            for object_id, pixels in distractor_pixels.items()
            if pixels and min(pixels) >= config.MIN_DISTRACTOR_PIXELS
        )
    )
    if len(visible_distractors) < config.MIN_DISTRACTORS:
        raise CandidateExclusion("fewer-than-two-visible-distractors")
    target_description = config.YCB_VISUAL_DESCRIPTIONS[plan.target_ycb_id]
    competing_descriptions = [
        config.YCB_VISUAL_DESCRIPTIONS[item] for item in visible_distractors
    ]
    if target_description.casefold() in {
        item.casefold() for item in competing_descriptions
    }:
        raise CandidateExclusion("non-positional-visual-name-not-unique")
    observed_hand_target_gaps = [item for item in hand_target_gaps if item is not None]
    if (
        observed_hand_target_gaps
        and min(observed_hand_target_gaps) < config.MIN_HAND_TARGET_GAP_PIXELS
    ):
        raise CandidateExclusion("input-hand-too-close-to-prompt-target")
    final_target_gap = hand_target_gaps[-1]
    nearest_distractor_gap = (
        min(final_object_gaps[item] for item in visible_distractors)
        if final_target_gap is not None
        else None
    )
    if (
        final_target_gap is not None
        and nearest_distractor_gap is not None
        and final_target_gap + config.MAX_TARGET_PROXIMITY_ADVANTAGE_PIXELS
        < nearest_distractor_gap
    ):
        raise CandidateExclusion("prompt-target-leaked-by-final-hand-proximity")

    contact_proxy_frame = _find_contact_proxy(camera_root, plan)
    if plan.target_ycb_id not in final_centroids:
        raise CandidateExclusion("missing-final-input-target-centroid")
    return Visibility(
        probe_frames=probe_frames,
        target_pixels=tuple(target_pixels),
        visible_distractor_ids=visible_distractors,
        visible_distractor_min_pixels=tuple(
            min(distractor_pixels[item]) for item in visible_distractors
        ),
        object_centroids=tuple(
            (object_id, *final_centroids[object_id])
            for object_id in sorted(final_centroids)
        ),
        hand_visible=tuple(hand_visible),
        hand_selection_area_gap_pixels=tuple(hand_selection_area_gaps),
        hand_target_gap_pixels=tuple(hand_target_gaps),
        final_target_gap_pixels=final_target_gap,
        nearest_distractor_gap_pixels=nearest_distractor_gap,
        contact_proxy_frame=contact_proxy_frame,
        target_visual_description=target_description,
        rgb_mean_min=rgb_mean_min,
        rgb_mean_max=rgb_mean_max,
        rgb_contrast_min=rgb_contrast_min,
    )


def choose_reference(
    candidate: Candidate,
    plan: SequencePlan,
    primary_visibility: Visibility,
    visibility_for: Callable[[Candidate, SequencePlan], Visibility],
) -> ReferenceSelection:
    primary_centroids = {
        object_id: (x, y) for object_id, x, y in primary_visibility.object_centroids
    }
    selections: list[ReferenceSelection] = []
    sequence_first_ordinal = candidate.ordinal - candidate.camera_index
    for camera_index, camera_serial in enumerate(config.SERIALS):
        if camera_index == candidate.camera_index:
            continue
        alternate = Candidate(
            ordinal=sequence_first_ordinal + camera_index,
            subject=candidate.subject,
            sequence=candidate.sequence,
            sequence_index=candidate.sequence_index,
            camera_serial=camera_serial,
            camera_index=camera_index,
            sequence_root=candidate.sequence_root,
        )
        try:
            alternate_visibility = visibility_for(alternate, plan)
        except CandidateExclusion:
            continue
        shared = tuple(
            sorted(
                set(primary_visibility.visible_distractor_ids)
                & set(alternate_visibility.visible_distractor_ids)
            )
        )
        if len(shared) < config.MIN_DISTRACTORS:
            continue
        alternate_centroids = {
            object_id: (x, y)
            for object_id, x, y in alternate_visibility.object_centroids
        }
        compared_ids = (plan.target_ycb_id, *shared)
        if any(
            object_id not in primary_centroids or object_id not in alternate_centroids
            for object_id in compared_ids
        ):
            continue
        score = float(
            np.mean(
                [
                    np.linalg.norm(
                        np.asarray(primary_centroids[object_id])
                        - np.asarray(alternate_centroids[object_id])
                    )
                    for object_id in compared_ids
                ]
            )
        )
        if score < config.MIN_REFERENCE_COMPLEMENTARITY:
            continue
        selections.append(
            ReferenceSelection(
                candidate=alternate,
                visibility=alternate_visibility,
                shared_distractor_ids=shared,
                complementarity_score=score,
            )
        )
    if not selections:
        raise CandidateExclusion("no-qualified-complementary-reference-view")
    return max(
        selections,
        key=lambda item: (
            round(item.complementarity_score, 12),
            -item.candidate.camera_index,
        ),
    )


def _mask_gap_pixels(object_mask: np.ndarray, hand_mask: np.ndarray) -> float:
    if not np.any(object_mask) or not np.any(hand_mask):
        return float("inf")
    distance = cv2.distanceTransform(
        np.asarray(~object_mask, dtype=np.uint8), cv2.DIST_L2, 5
    )
    return float(np.min(distance[hand_mask]))


def _find_contact_proxy(camera_root: Path, plan: SequencePlan) -> int:
    sustained = 0
    for frame in plan.target_frame_ids:
        label_path = camera_root / f"labels_{frame:06d}.npz"
        if not label_path.is_file():
            raise CandidateExclusion("missing-contact-label")
        with np.load(label_path, allow_pickle=False) as label:
            segmentation = np.asarray(label["seg"])
        gap = _mask_gap_pixels(
            segmentation == plan.target_ycb_id,
            segmentation == config.HAND_SEGMENTATION_ID,
        )
        sustained = sustained + 1 if gap <= config.CONTACT_GAP_PIXELS else 0
        if sustained >= config.CONTACT_SUSTAIN_FRAMES:
            onset = frame - config.CONTACT_SUSTAIN_FRAMES + 1
            if onset >= plan.lift_motion_onset_frame:
                raise CandidateExclusion("contact-proxy-does-not-precede-lift")
            return onset
        if frame >= plan.lift_motion_onset_frame:
            break
    raise CandidateExclusion("no-sustained-hand-target-contact-before-lift")


def dataset_split(candidate: Candidate) -> str:
    group = f"{candidate.subject}/{candidate.sequence}"
    bucket = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else "validation" if bucket == 8 else "test"


def prompt_for(visibility: Visibility) -> str:
    return (
        f"Continue the scene by reaching for the "
        f"{visibility.target_visual_description}, grasping it, and lifting it from the table."
    )
