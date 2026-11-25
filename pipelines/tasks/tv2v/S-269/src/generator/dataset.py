"""Deterministic CALVIN annotation, action-primitive, and candidate loading."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .task_graph import TASK_SPECS, classify_pair, classify_task_set, is_reversible


SPLITS = ("training", "validation")
SCENE_RESOURCE_INDICES: dict[str, tuple[int, ...]] = {
    "slider": (0,),
    "drawer": (1,),
    "lightbulb": (3, 4),
    "led": (2, 5),
    "block_red": tuple(range(6, 12)),
    "block_blue": tuple(range(12, 18)),
    "block_pink": tuple(range(18, 24)),
}

# Keep the historical default two-action manifest in 000000000..099999999,
# then give every scaled action count its own 100M-wide sample-ID namespace.
# Candidate.index remains the local deterministic manifest offset used by
# --start-index and sharding; only the canonical external sample ID is offset.
SCALED_SAMPLE_ID_STRIDE = 100_000_000
MIN_ACTIONS_PER_VIDEO = 2
MAX_ACTIONS_PER_VIDEO = 4


@dataclass(frozen=True)
class Segment:
    split: str
    start: int
    end: int
    task: str
    language: str
    episode_start: int
    episode_end: int

    @property
    def segment_id(self) -> str:
        return f"{self.split}:{self.start:07d}-{self.end:07d}:{self.task}"


@dataclass(frozen=True)
class Candidate:
    index: int
    candidate_id: str
    segment_a: Segment
    segment_b: Segment
    relationship: str
    relationship_reason: str
    source_gap_frames: int
    initial_scene_l2: float

    @property
    def sample_id(self) -> str:
        return f"S-269_temporal_rewrite_{self.index:09d}"

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["sample_id"] = self.sample_id
        return value


@dataclass(frozen=True)
class ScaledCandidate:
    """One N-action scene/order variant derived from a chronological source set."""

    index: int
    candidate_id: str
    segments: tuple[Segment, ...]
    input_order: tuple[str, ...]
    target_order: tuple[str, ...]
    source_order: tuple[str, ...]
    scene_context: Segment
    scene_variant_index: int
    input_order_variant_index: int
    target_order_variant_index: int
    scene_variants_requested: int
    input_order_variants_requested: int
    target_order_variants_requested: int
    order_seed: int
    scene_seed: int
    max_source_gap_frames: int
    max_source_span_frames: int | None
    relationship: str
    relationship_reason: str
    source_span_frames: int
    max_adjacent_gap_frames: int
    initial_scene_l2_max: float

    @property
    def sample_id(self) -> str:
        action_count = len(self.segments)
        if not MIN_ACTIONS_PER_VIDEO <= action_count <= MAX_ACTIONS_PER_VIDEO:
            raise ValueError(
                "scaled candidate action count is outside the supported 2..4 range"
            )
        if not 0 <= self.index < SCALED_SAMPLE_ID_STRIDE:
            raise ValueError("scaled candidate index exceeds its 100M ID namespace")
        canonical_index = (action_count - 1) * SCALED_SAMPLE_ID_STRIDE + self.index
        return f"S-269_temporal_rewrite_{canonical_index:09d}"

    @property
    def split(self) -> str:
        return self.segments[0].split

    def segment_for_task(self, task: str) -> Segment:
        matches = [segment for segment in self.segments if segment.task == task]
        if len(matches) != 1:
            raise ValueError(f"scaled candidate task is not unique: {task}")
        return matches[0]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["sample_id"] = self.sample_id
        return value


def _episode_for(start: int, end: int, bounds: np.ndarray) -> tuple[int, int]:
    for episode_start, episode_end in bounds:
        if int(episode_start) <= start and end <= int(episode_end):
            return int(episode_start), int(episode_end)
    raise ValueError(f"annotation [{start}, {end}] is outside episode boundaries")


def load_segments(dataset_root: str | Path) -> list[Segment]:
    root = Path(dataset_root)
    segments: list[Segment] = []
    for split in SPLITS:
        split_root = root / split
        annotation_path = split_root / "lang_annotations" / "auto_lang_ann.npy"
        bounds_path = split_root / "ep_start_end_ids.npy"
        if not annotation_path.exists():
            continue
        if not bounds_path.exists():
            raise FileNotFoundError(f"missing episode boundaries: {bounds_path}")
        annotations = np.load(annotation_path, allow_pickle=True).item()
        bounds = np.load(bounds_path)
        ranges = annotations["info"]["indx"]
        tasks = annotations["language"]["task"]
        languages = annotations["language"]["ann"]
        if not (len(ranges) == len(tasks) == len(languages)):
            raise ValueError(f"annotation columns have different lengths: {annotation_path}")
        for frame_range, task, language in zip(ranges, tasks, languages):
            start, end = (int(frame_range[0]), int(frame_range[1]))
            episode_start, episode_end = _episode_for(start, end, bounds)
            segments.append(
                Segment(
                    split=split,
                    start=start,
                    end=end,
                    task=str(task),
                    language=str(language).strip(),
                    episode_start=episode_start,
                    episode_end=episode_end,
                )
            )
    if not segments:
        raise FileNotFoundError(f"no CALVIN language annotations under {root}")

    # Keep one stable record for near-identical paraphrases of the same action.
    segments.sort(key=lambda item: (SPLITS.index(item.split), item.start, item.end, item.task, item.language))
    deduplicated: list[Segment] = []
    for segment in segments:
        duplicate = False
        for prior in deduplicated[-16:]:
            if prior.split != segment.split or prior.task != segment.task:
                continue
            intersection = max(
                0, min(prior.end, segment.end) - max(prior.start, segment.start) + 1
            )
            shorter = min(prior.end - prior.start + 1, segment.end - segment.start + 1)
            if intersection / shorter >= 0.8:
                duplicate = True
                break
        if not duplicate:
            deduplicated.append(segment)
    return deduplicated


def frame_path(dataset_root: str | Path, split: str, index: int) -> Path:
    return Path(dataset_root) / split / f"episode_{index:07d}.npz"


def load_frame(dataset_root: str | Path, split: str, index: int) -> dict[str, np.ndarray]:
    path = frame_path(dataset_root, split, index)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as payload:
        return {key: payload[key].copy() for key in payload.files}


def load_actions(dataset_root: str | Path, segment: Segment) -> np.ndarray:
    actions = []
    for index in range(segment.start, segment.end + 1):
        frame = load_frame(dataset_root, segment.split, index)
        action = np.asarray(frame["actions"], dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"invalid absolute action in {segment.segment_id} frame {index}")
        actions.append(action)
    if not actions:
        raise ValueError(f"empty action primitive: {segment.segment_id}")
    return np.stack(actions)


def initial_state(dataset_root: str | Path, segment: Segment) -> tuple[np.ndarray, np.ndarray]:
    frame = load_frame(dataset_root, segment.split, segment.start)
    robot_obs = np.asarray(frame["robot_obs"], dtype=np.float64)
    scene_obs = np.asarray(frame["scene_obs"], dtype=np.float64)
    if not np.isfinite(robot_obs).all() or not np.isfinite(scene_obs).all():
        raise ValueError(f"non-finite initial state: {segment.segment_id}")
    return robot_obs, scene_obs


def compose_initial_state(
    dataset_root: str | Path, candidate: Candidate
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Compose a disclosed hybrid scene from disjoint primitive resources.

    The robot and all A resources come from A's first frame.  Only the scene
    coordinates touched by B are copied from B's first frame.  This makes the
    two independently recorded absolute-action primitives jointly executable,
    while Input and Target still reset to the exact same composed state.
    """
    robot_a, scene_a = initial_state(dataset_root, candidate.segment_a)
    _, scene_b = initial_state(dataset_root, candidate.segment_b)
    if scene_a.shape != (24,) or scene_b.shape != (24,):
        raise ValueError("Task 30 currently supports CALVIN D 24-value scene_obs only")
    composed = scene_a.copy()
    copied_resources: dict[str, list[int]] = {}
    for resource in sorted(TASK_SPECS[candidate.segment_b.task].resources):
        indices = SCENE_RESOURCE_INDICES.get(resource)
        if indices is None:
            raise ValueError(f"no CALVIN scene_obs mapping for resource: {resource}")
        composed[list(indices)] = scene_b[list(indices)]
        copied_resources[resource] = list(indices)
    audit = {
        "strategy": "A base state with disjoint B resource coordinates",
        "robot_source": candidate.segment_a.segment_id,
        "scene_base_source": candidate.segment_a.segment_id,
        "scene_overlay_source": candidate.segment_b.segment_id,
        "copied_resources": copied_resources,
        "robot_obs_sha256": hashlib.sha256(robot_a.tobytes()).hexdigest(),
        "scene_obs_sha256": hashlib.sha256(composed.tobytes()).hexdigest(),
    }
    return robot_a, composed, audit


def compose_scaled_initial_state(
    dataset_root: str | Path, candidate: ScaledCandidate
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Compose one N-resource scene with a selected Raw segment as the base."""
    base = candidate.scene_context
    robot_base, scene_base = initial_state(dataset_root, base)
    if scene_base.shape != (24,):
        raise ValueError("Task 30 currently supports CALVIN D 24-value scene_obs only")
    composed = scene_base.copy()
    overlays: list[dict[str, object]] = []
    for segment in candidate.segments:
        _, segment_scene = initial_state(dataset_root, segment)
        copied_resources: dict[str, list[int]] = {}
        for resource in sorted(TASK_SPECS[segment.task].resources):
            indices = SCENE_RESOURCE_INDICES.get(resource)
            if indices is None:
                raise ValueError(f"no CALVIN scene_obs mapping for resource: {resource}")
            composed[list(indices)] = segment_scene[list(indices)]
            copied_resources[resource] = list(indices)
        overlays.append(
            {
                "segment_id": segment.segment_id,
                "task": segment.task,
                "copied_resources": copied_resources,
            }
        )
    audit = {
        "strategy": "selected Raw base state with pairwise-disjoint resource overlays",
        "scene_variant_index": candidate.scene_variant_index,
        "robot_source": base.segment_id,
        "scene_base_source": base.segment_id,
        "scene_overlays": overlays,
        "robot_obs_sha256": hashlib.sha256(robot_base.tobytes()).hexdigest(),
        "scene_obs_sha256": hashlib.sha256(composed.tobytes()).hexdigest(),
    }
    return robot_base, composed, audit


def _candidate_digest(segment_a: Segment, segment_b: Segment) -> str:
    logical = json.dumps(
        {"a": segment_a.segment_id, "b": segment_b.segment_id},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(logical.encode("utf-8")).hexdigest()


def enumerate_candidates(
    dataset_root: str | Path,
    *,
    max_source_gap_frames: int = 1500,
) -> Iterator[Candidate]:
    """Enumerate stable, conservative candidates without assuming continuity.

    Language annotations provide action primitives only.  Candidate branches
    are newly composed in simulation, so unannotated source actions between
    two segments are never replayed or treated as semantic evidence.
    """
    segments = load_segments(dataset_root)
    provisional: list[tuple[float, Segment, Segment]] = []
    scene_cache: dict[str, np.ndarray] = {}

    def cached_scene(segment: Segment) -> np.ndarray:
        if segment.segment_id not in scene_cache:
            _, scene_cache[segment.segment_id] = initial_state(dataset_root, segment)
        return scene_cache[segment.segment_id]

    for left, segment_a in enumerate(segments):
        scene_a = cached_scene(segment_a)
        for segment_b in segments[left + 1 :]:
            if segment_b.split != segment_a.split:
                if SPLITS.index(segment_b.split) > SPLITS.index(segment_a.split):
                    break
                continue
            if segment_b.start <= segment_a.end:
                continue
            if (
                segment_b.episode_start != segment_a.episode_start
                or segment_b.episode_end != segment_a.episode_end
            ):
                # Segments are sorted by frame start and episodes are disjoint,
                # so no later segment can return to A's original episode.
                break
            gap = segment_b.start - segment_a.end - 1
            if gap > max_source_gap_frames:
                break
            if not is_reversible(segment_a.task, segment_b.task):
                continue
            scene_b = cached_scene(segment_b)
            scene_l2 = float(np.linalg.norm(scene_a - scene_b))
            provisional.append((scene_l2, segment_a, segment_b))

    # Compatibility-first order increases accepted yield while remaining fully
    # deterministic and independent of requested output count.
    provisional.sort(
        key=lambda item: (
            item[0],
            SPLITS.index(item[1].split),
            item[1].start,
            item[2].start,
            item[1].task,
            item[2].task,
        )
    )
    for index, (scene_l2, segment_a, segment_b) in enumerate(provisional):
        classification = classify_pair(segment_a.task, segment_b.task)
        yield Candidate(
            index=index,
            candidate_id="candidate-" + _candidate_digest(segment_a, segment_b)[:16],
            segment_a=segment_a,
            segment_b=segment_b,
            relationship=str(classification["relationship"]),
            relationship_reason=str(classification["reason"]),
            source_gap_frames=segment_b.start - segment_a.end - 1,
            initial_scene_l2=scene_l2,
        )


def write_manifest(
    candidates: Iterable[Candidate | ScaledCandidate], path: str | Path
) -> int:
    """Atomically stream one deterministic JSON manifest and return its row count."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite candidate manifest: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    count = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write("[")
            for candidate in candidates:
                encoded = json.dumps(
                    candidate.to_dict(), ensure_ascii=False, indent=2
                )
                stream.write("\n" if count == 0 else ",\n")
                stream.write("\n".join("  " + line for line in encoded.splitlines()))
                count += 1
            stream.write("\n]\n" if count else "]\n")
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists():
            raise FileExistsError(
                f"refusing to overwrite candidate manifest: {destination}"
            )
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return count


def _stable_permutations(tasks: tuple[str, ...], seed: int) -> list[tuple[str, ...]]:
    """Return every permutation in a seed-dependent but deterministic order."""
    values = list(itertools.permutations(tasks))
    values.sort(
        key=lambda order: hashlib.sha256(
            json.dumps(
                {"seed": seed, "order": order},
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    )
    return values


def _stable_scene_contexts(
    episode_segments: list[Segment],
    chosen: tuple[Segment, ...],
    seed: int,
) -> list[Segment]:
    """Return neutral-action episode contexts in deterministic seed order."""
    chosen_ids = {segment.segment_id for segment in chosen}
    values = [
        segment
        for segment in episode_segments
        if (
            segment.segment_id in chosen_ids
            or (
                TASK_SPECS[segment.task].gripper_start == "empty"
                and TASK_SPECS[segment.task].gripper_end == "empty"
            )
        )
    ]
    values.sort(
        key=lambda segment: hashlib.sha256(
            json.dumps(
                {"seed": seed, "context": segment.segment_id},
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    )
    return values


def _scaled_candidate_digest(
    segments: tuple[Segment, ...],
    input_order: tuple[str, ...],
    target_order: tuple[str, ...],
    scene_context: Segment,
) -> str:
    logical = json.dumps(
        {
            "segments": [segment.segment_id for segment in segments],
            "input_order": input_order,
            "target_order": target_order,
            "scene_context": scene_context.segment_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(logical.encode("utf-8")).hexdigest()


def enumerate_scaled_candidates(
    dataset_root: str | Path,
    *,
    actions_per_video: int = 2,
    scene_variants: int = 1,
    input_order_variants: int = 1,
    target_order_variants: int = 1,
    order_seed: int = 0,
    scene_seed: int = 0,
    max_source_gap_frames: int = 1500,
    max_source_span_frames: int | None = None,
    max_candidates: int | None = None,
) -> Iterator[ScaledCandidate]:
    """Enumerate N-action × scene × input/target-order variants.

    Scene variants choose distinct source segments as the robot/base scene and
    overlay every other task's pairwise-disjoint resource coordinates.  Order
    variants are deterministic permutations; identical input/target orders are
    never emitted.
    """
    if not MIN_ACTIONS_PER_VIDEO <= actions_per_video <= MAX_ACTIONS_PER_VIDEO:
        raise ValueError(
            f"actions-per-video must be in "
            f"[{MIN_ACTIONS_PER_VIDEO}, {MAX_ACTIONS_PER_VIDEO}]"
        )
    if min(scene_variants, input_order_variants, target_order_variants) < 1:
        raise ValueError("scene/order variant counts must be positive")
    permutation_count = math.factorial(actions_per_video)
    if input_order_variants > permutation_count:
        raise ValueError(
            f"input-order-variants cannot exceed {permutation_count} for "
            f"{actions_per_video} actions"
        )
    if target_order_variants > permutation_count - 1:
        raise ValueError(
            f"target-order-variants cannot exceed {permutation_count - 1} for "
            f"{actions_per_video} actions"
        )
    if max_source_gap_frames < 0:
        raise ValueError("max-source-gap-frames must be non-negative")
    if max_source_span_frames is not None and max_source_span_frames < 1:
        raise ValueError("max-source-span-frames must be positive")
    if max_candidates is not None and max_candidates < 1:
        raise ValueError("max-candidates must be positive")

    segments = load_segments(dataset_root)
    scene_cache: dict[str, np.ndarray] = {}

    def cached_scene(segment: Segment) -> np.ndarray:
        if segment.segment_id not in scene_cache:
            _, scene_cache[segment.segment_id] = initial_state(dataset_root, segment)
        return scene_cache[segment.segment_id]

    index = 0
    for split in SPLITS:
        split_segments = [segment for segment in segments if segment.split == split]
        episodes: dict[tuple[int, int], list[Segment]] = {}
        for segment in split_segments:
            episodes.setdefault(
                (segment.episode_start, segment.episode_end), []
            ).append(segment)
        for episode_key in sorted(episodes):
            episode_segments = sorted(
                episodes[episode_key], key=lambda item: (item.start, item.end, item.task)
            )

            def visit(chosen: tuple[Segment, ...], next_index: int) -> Iterator[ScaledCandidate]:
                nonlocal index
                if len(chosen) == actions_per_video:
                    tasks = tuple(segment.task for segment in chosen)
                    classification = classify_task_set(tasks)
                    if not classification["reversible"]:
                        return
                    permutations = _stable_permutations(tasks, order_seed)
                    input_orders = permutations[:input_order_variants]
                    possible_contexts = _stable_scene_contexts(
                        episode_segments, chosen, scene_seed
                    )
                    scenes = [cached_scene(segment) for segment in chosen]
                    contexts: list[Segment] = []
                    state_signatures: set[str] = set()
                    for scene_context in possible_contexts:
                        robot_context, scene_context_values = initial_state(
                            dataset_root, scene_context
                        )
                        composed_context = scene_context_values.copy()
                        for segment, segment_scene in zip(chosen, scenes):
                            for resource in TASK_SPECS[segment.task].resources:
                                indices = SCENE_RESOURCE_INDICES[resource]
                                composed_context[list(indices)] = segment_scene[list(indices)]
                        signature = hashlib.sha256(
                            np.ascontiguousarray(robot_context).tobytes()
                            + np.ascontiguousarray(composed_context).tobytes()
                        ).hexdigest()
                        if signature in state_signatures:
                            continue
                        state_signatures.add(signature)
                        contexts.append(scene_context)
                        if len(contexts) == scene_variants:
                            break
                    adjacent_gaps = [
                        right.start - left.end - 1
                        for left, right in zip(chosen, chosen[1:])
                    ]
                    for scene_variant_index, scene_context in enumerate(contexts):
                        context_scene = cached_scene(scene_context)
                        l2_max = max(
                            float(np.linalg.norm(left - right))
                            for left, right in itertools.combinations(
                                [context_scene, *scenes], 2
                            )
                        )
                        for input_variant_index, input_order in enumerate(input_orders):
                            targets = [order for order in permutations if order != input_order]
                            for target_variant_index, target_order in enumerate(
                                targets[:target_order_variants]
                            ):
                                digest = _scaled_candidate_digest(
                                    chosen,
                                    input_order,
                                    target_order,
                                    scene_context,
                                )
                                yield ScaledCandidate(
                                    index=index,
                                    candidate_id="candidate-" + digest[:16],
                                    segments=chosen,
                                    input_order=input_order,
                                    target_order=target_order,
                                    source_order=tasks,
                                    scene_context=scene_context,
                                    scene_variant_index=scene_variant_index,
                                    input_order_variant_index=input_variant_index,
                                    target_order_variant_index=target_variant_index,
                                    scene_variants_requested=scene_variants,
                                    input_order_variants_requested=input_order_variants,
                                    target_order_variants_requested=target_order_variants,
                                    order_seed=order_seed,
                                    scene_seed=scene_seed,
                                    max_source_gap_frames=max_source_gap_frames,
                                    max_source_span_frames=max_source_span_frames,
                                    relationship=str(classification["relationship"]),
                                    relationship_reason=str(classification["reason"]),
                                    source_span_frames=chosen[-1].end - chosen[0].start + 1,
                                    max_adjacent_gap_frames=max(adjacent_gaps),
                                    initial_scene_l2_max=l2_max,
                                )
                                index += 1
                                if max_candidates is not None and index >= max_candidates:
                                    return
                    return

                for position in range(next_index, len(episode_segments)):
                    segment = episode_segments[position]
                    if chosen:
                        prior = chosen[-1]
                        if segment.start <= prior.end:
                            continue
                        if segment.start - prior.end - 1 > max_source_gap_frames:
                            break
                        if (
                            max_source_span_frames is not None
                            and segment.end - chosen[0].start + 1 > max_source_span_frames
                        ):
                            break
                    tasks = tuple(item.task for item in (*chosen, segment))
                    if len(set(tasks)) != len(tasks):
                        continue
                    classification = classify_task_set(tasks) if len(tasks) >= 2 else None
                    if classification is not None and not classification["reversible"]:
                        continue
                    yield from visit((*chosen, segment), position + 1)
                    if max_candidates is not None and index >= max_candidates:
                        return

            yield from visit((), 0)
            if max_candidates is not None and index >= max_candidates:
                return
