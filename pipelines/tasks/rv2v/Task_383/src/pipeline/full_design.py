from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any, Iterable

from .config import PANEL_LABELS


FULL_CENSUS_SCHEMA = "rv2v-task383-full-census/1"
FULL_SOURCE_LOCK_SCHEMA = "rv2v-task383-full-source-lock/1"
MAX_REFERENCE_CHARS = 150


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalized_language(value: str) -> str:
    return " ".join(value.strip().casefold().split()).rstrip(".?!")


def choose_reference_annotation_index(annotations: list[str]) -> int | None:
    eligible = [
        (len(text.split()), len(text), -index, index)
        for index, text in enumerate(annotations)
        if 2 <= len(text.split()) and len(text) <= MAX_REFERENCE_CHARS
    ]
    return max(eligible)[-1] if eligible else None


def validate_full_source_lock(value: dict[str, Any]) -> None:
    if value.get("schema_version") != FULL_SOURCE_LOCK_SCHEMA:
        raise ValueError("unexpected Full source lock schema")
    digest = value.get("source_lock_digest")
    unsigned = dict(value)
    unsigned.pop("source_lock_digest", None)
    if digest != canonical_json_sha256(unsigned):
        raise ValueError("Full source lock digest mismatch")
    objects = value.get("gcs_objects")
    if not isinstance(objects, list) or len(objects) != value.get("gcs_object_count"):
        raise ValueError("Full source lock object count drift")
    shards = [item for item in objects if item["path"].startswith("r2d2_faceblur-train.tfrecord-")]
    if len(shards) != 2048 or value.get("gcs_shard_count") != 2048:
        raise ValueError("Full source lock must contain exactly 2048 RLDS shards")
    if sum(item["bytes"] for item in objects) != value.get("gcs_total_bytes"):
        raise ValueError("Full source lock byte count drift")


def scene_split(scene_id: int) -> str:
    """Keep a scene wholly in one deterministic 90/5/5 split."""
    bucket = int.from_bytes(hashlib.sha256(f"task383-scene:{scene_id}".encode()).digest()[:8], "big") % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "validation"
    return "test"


def _required_episode(record: dict[str, Any]) -> None:
    required = {
        "episode_id",
        "rlds_episode_index",
        "source_file_path",
        "source_shard",
        "source_shard_index",
        "source_shard_local_index",
        "episode_length",
        "window_start",
        "annotations",
        "reference_annotation_index",
        "official_current_task",
        "task_family",
        "scene_id",
        "split",
    }
    if set(record) != required:
        raise ValueError(f"Full episode record must contain exactly {sorted(required)}")
    if not isinstance(record["episode_id"], str) or not record["episode_id"]:
        raise ValueError("episode_id must be non-empty")
    if not isinstance(record["annotations"], list) or len(record["annotations"]) != 3:
        raise ValueError("every Full episode must retain exactly three official annotations")
    if any(not isinstance(text, str) or not text.strip() for text in record["annotations"]):
        raise ValueError("every Full official annotation must be a non-empty string")
    if record["reference_annotation_index"] != choose_reference_annotation_index(record["annotations"]):
        raise ValueError("Full Reference annotation selection drift")
    if not isinstance(record["task_family"], str) or not record["task_family"].strip():
        raise ValueError("semantic task family must be non-empty")
    if not isinstance(record["official_current_task"], str) or not record["official_current_task"].strip():
        raise ValueError("official current_task must be non-empty")
    if record["split"] != scene_split(record["scene_id"]):
        raise ValueError("scene split drift")
    if record["episode_length"] < 120:
        raise ValueError("Full episode is too short for the continuous 120-frame window")
    if record["window_start"] < 0 or record["window_start"] + 120 > record["episode_length"]:
        raise ValueError("Full episode window is out of bounds")


def _candidate_for_family(
    reference: dict[str, Any],
    family: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    reference_texts = {normalized_language(text) for text in reference["annotations"] if text.strip()}
    seed = hashlib.sha256(f"{reference['episode_id']}\0{family}".encode()).digest()
    start = int.from_bytes(seed[:8], "big") % len(records)
    for offset in range(len(records)):
        candidate = records[(start + offset) % len(records)]
        candidate_texts = {normalized_language(text) for text in candidate["annotations"] if text.strip()}
        if not reference_texts.intersection(candidate_texts):
            return candidate
    raise ValueError(f"task family {family!r} has no annotation-distinct negative")


def build_full_samples(episodes: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(episodes, key=lambda item: item["episode_id"])
    if not ordered:
        raise ValueError("Full census cannot be empty")
    if len({item["episode_id"] for item in ordered}) != len(ordered):
        raise ValueError("Full episode IDs must be unique")
    for item in ordered:
        _required_episode(item)

    by_split_family: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for item in ordered:
        by_split_family[item["split"]][item["task_family"]].append(item)
    for families in by_split_family.values():
        for records in families.values():
            records.sort(key=lambda item: item["episode_id"])

    samples = []
    for ordinal, reference in enumerate(ordered):
        families = by_split_family[reference["split"]]
        available = [name for name in families if name != reference["task_family"]]
        if len(available) < 3:
            raise ValueError(f"split {reference['split']} has fewer than four task families")
        ranked = sorted(
            available,
            key=lambda name: hashlib.sha256(f"{reference['episode_id']}\0family\0{name}".encode()).digest(),
        )
        negative_families = ranked[:3]
        negatives = [_candidate_for_family(reference, family, families[family]) for family in negative_families]
        correct_index = ordinal % len(PANEL_LABELS)
        candidate_ids = [item["episode_id"] for item in negatives]
        candidate_ids.insert(correct_index, reference["episode_id"])
        samples.append(
            {
                "ordinal": ordinal,
                "split": reference["split"],
                "reference_episode": reference["episode_id"],
                "candidates": candidate_ids,
                "correct_panel": PANEL_LABELS[correct_index],
            }
        )
    return samples


def validate_full_census(value: dict[str, Any]) -> None:
    if value.get("schema_version") != FULL_CENSUS_SCHEMA:
        raise ValueError("unexpected Full census schema")
    digest = value.get("census_digest")
    unsigned = dict(value)
    unsigned.pop("census_digest", None)
    if digest != canonical_json_sha256(unsigned):
        raise ValueError("Full census digest mismatch")
    episodes = value.get("episodes")
    samples = value.get("samples")
    if not isinstance(episodes, list) or not isinstance(samples, list):
        raise ValueError("Full census episodes and samples must be arrays")
    expected = build_full_samples(episodes)
    if samples != expected:
        raise ValueError("Full sample assignment is not deterministic")
    if value.get("episode_count") != len(episodes) or value.get("sample_count") != len(samples):
        raise ValueError("Full census counts drift")
    episode_map = {item["episode_id"]: item for item in episodes}
    scene_splits: dict[int, set[str]] = defaultdict(set)
    for item in episodes:
        scene_splits[item["scene_id"]].add(item["split"])
    if any(len(splits) != 1 for splits in scene_splits.values()):
        raise ValueError("a scene crosses dataset splits")
    for sample in samples:
        candidates = [episode_map[key] for key in sample["candidates"]]
        if len({item["task_family"] for item in candidates}) != 4:
            raise ValueError("Full candidates do not have pairwise-distinct official task families")
        if any(item["split"] != sample["split"] for item in candidates):
            raise ValueError("Full negative candidate crosses dataset split")
