from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .config import CAMERA_KEY, FRAME_COUNT, INVENTORY_PATH, LANGUAGE_KEYS, SELECTION_PATH


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_design() -> tuple[dict[str, Any], dict[str, Any]]:
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    validate_design(selection, inventory)
    return selection, inventory


def validate_design(selection: dict[str, Any], inventory: dict[str, Any]) -> None:
    if selection.get("schema_version") != "rv2v-task383-gate-b-selection/1":
        raise ValueError("unexpected selection schema")
    if inventory.get("schema_version") != "rv2v-task383-source-inventory/1":
        raise ValueError("unexpected inventory schema")
    samples = selection.get("samples")
    episodes = selection.get("episodes")
    if not isinstance(samples, list) or len(samples) != 8 or not isinstance(episodes, dict):
        raise ValueError("Gate B selection must contain eight samples and an episode catalog")
    expected_ordinals = list(range(8))
    if [sample.get("ordinal") for sample in samples] != expected_ordinals:
        raise ValueError("sample ordering must be deterministic ordinals 0..7")
    if sorted(sample.get("correct_panel") for sample in samples) != list("AABBCCDD"):
        raise ValueError("correct panels must be balanced twice across A-D")
    if {sample.get("reference_episode") for sample in samples} != set(episodes):
        raise ValueError("every selected episode must be the correct episode exactly once")
    for key, episode in episodes.items():
        annotations = episode.get("annotations")
        if not isinstance(annotations, list) or len(annotations) != 3 or not annotations[0]:
            raise ValueError(f"{key} must retain all three official annotation fields")
        task_family = episode.get("task_family")
        if not isinstance(task_family, str) or not task_family:
            raise ValueError(f"{key} must declare a non-empty task family")
        start = episode.get("window_start")
        length = episode.get("episode_length")
        if not isinstance(start, int) or start < 0 or start + FRAME_COUNT > length:
            raise ValueError(f"{key} has an invalid continuous source window")
        shard = episode.get("shard")
        if shard not in inventory.get("shards", {}):
            raise ValueError(f"{key} uses a shard absent from the source inventory")
    for sample in samples:
        candidates = sample.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 4 or len(set(candidates)) != 4:
            raise ValueError("every sample needs four distinct candidate episodes")
        if any(candidate not in episodes for candidate in candidates):
            raise ValueError("candidate absent from episode catalog")
        task_families = [episodes[candidate]["task_family"] for candidate in candidates]
        if len(set(task_families)) != 4:
            raise ValueError("candidate task families must be pairwise distinct")
        correct_index = ord(sample["correct_panel"]) - ord("A")
        if candidates[correct_index] != sample["reference_episode"]:
            raise ValueError("correct panel does not point at the reference episode")
        reference = episodes[sample["reference_episode"]]["annotations"][0].strip().casefold()
        for index, candidate in enumerate(candidates):
            if index == correct_index:
                continue
            negatives = [text.strip().casefold() for text in episodes[candidate]["annotations"] if text.strip()]
            if reference in negatives:
                raise ValueError("negative candidate has an exact matching official annotation")


def verify_raw_root(raw_root: Path, inventory: dict[str, Any]) -> None:
    for name, expected in {**inventory["support_files"], **inventory["shards"]}.items():
        path = raw_root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing inventoried DROID source: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"DROID source digest mismatch: {name}")


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    return str(value)


def load_episode(raw_root: Path, episode_key: str, record: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TFDS_DISABLE_GCS", "1")
    import tensorflow_datasets as tfds

    builder = tfds.builder_from_directory(str(raw_root))
    skip = tfds.decode.SkipDecoding()
    decoders = {
        "steps": {
            "observation": {
                "exterior_image_1_left": skip,
                "exterior_image_2_left": skip,
                "wrist_image_left": skip,
            }
        }
    }
    index = record["episode_index"]
    dataset = builder.as_dataset(split=f"train[{index}:{index + 1}]", decoders=decoders)
    episode = next(iter(tfds.as_numpy(dataset)))
    steps = list(episode["steps"])
    annotations = [decode_text(steps[0][name]) for name in LANGUAGE_KEYS]
    source_path = decode_text(episode["episode_metadata"]["file_path"])
    if len(steps) != record["episode_length"]:
        raise ValueError(f"{episode_key} episode length drift")
    if annotations != record["annotations"]:
        raise ValueError(f"{episode_key} official language annotations drift")
    if source_path != record["source_file_path"]:
        raise ValueError(f"{episode_key} source file identity drift")
    start = record["window_start"]
    frames = [step["observation"][CAMERA_KEY] for step in steps[start : start + FRAME_COUNT]]
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"{episode_key} source window is incomplete")
    return {"frames": frames, "annotations": annotations, "source_file_path": source_path}
