from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from reference.metadata_contract.core.base import validate_sample_directory

from .config import CAMERA_KEY, FRAME_COUNT, PROMPT, TASK_PREFIX
from .full_design import validate_full_census
from .metadata import build_full_metadata
from .render import instruction_card, render_pair
from .source import decode_text, sha256_file


PAYLOADS = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference/instruction.png",
    "reference/instruction.txt",
)


def clip_path(clip_root: Path, episode_id: str) -> Path:
    import hashlib

    digest = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
    return clip_root / digest[:2] / f"{digest}.zip"


def _expected_clip_manifest(episode: dict[str, Any]) -> dict[str, Any]:
    return {
        "episode_id": episode["episode_id"],
        "source_shard": episode["source_shard"],
        "source_shard_local_index": episode["source_shard_local_index"],
        "window_start": episode["window_start"],
        "frame_count": FRAME_COUNT,
    }


def _validate_clip_inventory(archive: zipfile.ZipFile, episode: dict[str, Any]) -> None:
    if json.loads(archive.read("manifest.json")) != _expected_clip_manifest(episode):
        raise ValueError("clip manifest identity drift")
    expected_names = ["manifest.json", *[f"frames/{index:03d}.jpg" for index in range(FRAME_COUNT)]]
    if archive.namelist() != expected_names:
        raise ValueError("clip frame inventory drift")


def validate_clip(path: Path, episode: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            _validate_clip_inventory(archive, episode)
            if archive.testzip() is not None:
                return False
            return True
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return False


def write_clip(path: Path, episode: dict[str, Any], frames: list[bytes]) -> None:
    if len(frames) != FRAME_COUNT or any(not frame for frame in frames):
        raise ValueError("clip requires 120 non-empty encoded source frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        manifest = _expected_clip_manifest(episode)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")
            for index, frame in enumerate(frames):
                archive.writestr(f"frames/{index:03d}.jpg", frame)
        if not validate_clip(temporary, episode):
            raise ValueError("written clip failed validation")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_clip(path: Path, episode: dict[str, Any]) -> list[bytes]:
    if not path.is_file():
        raise ValueError(f"missing cached clip: {episode['episode_id']}")
    try:
        with zipfile.ZipFile(path) as archive:
            _validate_clip_inventory(archive, episode)
            frames = [archive.read(f"frames/{index:03d}.jpg") for index in range(FRAME_COUNT)]
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"invalid cached clip: {episode['episode_id']}") from error
    if any(not frame for frame in frames):
        raise ValueError(f"empty frame in cached clip: {episode['episode_id']}")
    return frames


_EXTRACT_CONTEXT: dict[str, Any] = {}


def _init_extract_worker(raw_root: str, clip_root: str, census_path: str) -> None:
    census = json.loads(Path(census_path).read_text(encoding="utf-8"))
    by_shard: dict[int, list[dict[str, Any]]] = {}
    for item in census["episodes"]:
        by_shard.setdefault(item["source_shard_index"], []).append(item)
    dataset_info = json.loads((Path(raw_root) / "dataset_info.json").read_text(encoding="utf-8"))
    _EXTRACT_CONTEXT.update({
        "raw_root": raw_root,
        "clip_root": Path(clip_root),
        "by_shard": by_shard,
        "shard_lengths": [int(value) for value in dataset_info["splits"][0]["shardLengths"]],
    })


def _extract_shard(shard_index: int) -> dict[str, int]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TFDS_DISABLE_GCS", "1")
    import tensorflow_datasets as tfds

    raw_root = _EXTRACT_CONTEXT["raw_root"]
    clip_root: Path = _EXTRACT_CONTEXT["clip_root"]
    episodes = _EXTRACT_CONTEXT["by_shard"].get(shard_index, [])
    if not episodes:
        return {"shard_index": shard_index, "eligible": 0, "created": 0, "resumed": 0}
    by_local = {item["source_shard_local_index"]: item for item in episodes}
    lengths = _EXTRACT_CONTEXT["shard_lengths"]
    start = sum(lengths[:shard_index])
    end = start + lengths[shard_index]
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
    builder = tfds.builder_from_directory(raw_root)
    read_config = tfds.ReadConfig(interleave_cycle_length=1, interleave_block_length=1)
    dataset = builder.as_dataset(
        split=f"train[{start}:{end}]",
        shuffle_files=False,
        decoders=decoders,
        read_config=read_config,
    )
    created = resumed = 0
    for local_index, value in enumerate(tfds.as_numpy(dataset)):
        episode = by_local.get(local_index)
        if episode is None:
            continue
        destination = clip_path(clip_root, episode["episode_id"])
        if validate_clip(destination, episode):
            resumed += 1
            continue
        if destination.exists():
            raise ValueError(f"invalid pre-existing clip refuses overwrite: {destination}")
        if decode_text(value["episode_metadata"]["file_path"]) != episode["source_file_path"]:
            raise ValueError("clip source episode identity drift")
        steps = list(value["steps"])
        if len(steps) != episode["episode_length"]:
            raise ValueError("clip source episode length drift")
        begin = episode["window_start"]
        frames = [step["observation"][CAMERA_KEY] for step in steps[begin : begin + FRAME_COUNT]]
        write_clip(destination, episode, frames)
        created += 1
    if created + resumed != len(episodes):
        raise ValueError("clip extraction missed eligible episodes")
    return {"shard_index": shard_index, "eligible": len(episodes), "created": created, "resumed": resumed}


def extract_full_clips(raw_root: Path, clip_root: Path, census_path: Path, workers: int) -> dict[str, Any]:
    census = json.loads(census_path.read_text(encoding="utf-8"))
    validate_full_census(census)
    shard_indices = sorted({item["source_shard_index"] for item in census["episodes"]})
    records = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_extract_worker,
        initargs=(str(raw_root), str(clip_root), str(census_path)),
    ) as executor:
        futures = [executor.submit(_extract_shard, index) for index in shard_indices]
        for complete, future in enumerate(concurrent.futures.as_completed(futures), 1):
            records.append(future.result())
            if complete % 25 == 0:
                print(json.dumps({"clip_shards_complete": complete, "clip_shards_total": len(shard_indices)}), flush=True)
    records.sort(key=lambda item: item["shard_index"])
    if sum(item["eligible"] for item in records) != census["episode_count"]:
        raise ValueError("clip extraction census count drift")
    return {
        "schema_version": "rv2v-task383-full-clip-extraction/1",
        "census_digest": census["census_digest"],
        "episode_count": census["episode_count"],
        "shard_count": len(records),
        "created": sum(item["created"] for item in records),
        "resumed": sum(item["resumed"] for item in records),
        "shards": records,
    }


_SAMPLE_CONTEXT: dict[str, Any] = {}


def _init_sample_worker(census_path: str, clip_root: str, output_root: str, pipeline_commit: str) -> None:
    census = json.loads(Path(census_path).read_text(encoding="utf-8"))
    _SAMPLE_CONTEXT.update({
        "episodes": {item["episode_id"]: item for item in census["episodes"]},
        "clip_root": Path(clip_root),
        "output_root": Path(output_root),
        "pipeline_commit": pipeline_commit,
        "census_digest": census["census_digest"],
        "source_lock_digest": census["source_lock_digest"],
    })


def _existing_full_sample(root: Path) -> dict[str, Any]:
    validate_sample_directory(root, expected_commit=_SAMPLE_CONTEXT["pipeline_commit"])
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["optional"].get("full_census_sha256") != _SAMPLE_CONTEXT["census_digest"]:
        raise FileExistsError(f"existing Full sample binds a different census: {root}")
    return {
        "sample_id": root.name,
        "resumed": True,
        "files": {name: {"bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)} for name in PAYLOADS},
    }


def _generate_sample(sample: dict[str, Any]) -> dict[str, Any]:
    output_root: Path = _SAMPLE_CONTEXT["output_root"]
    sample_id = f"{TASK_PREFIX}_{sample['ordinal']:09d}"
    final_root = output_root / sample_id
    if final_root.exists():
        return _existing_full_sample(final_root)
    episodes: dict[str, dict[str, Any]] = _SAMPLE_CONTEXT["episodes"]
    frames = [read_clip(clip_path(_SAMPLE_CONTEXT["clip_root"], episode_id), episodes[episode_id]) for episode_id in sample["candidates"]]
    temporary_parent = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=output_root))
    temporary = temporary_parent / sample_id
    temporary.mkdir()
    try:
        (temporary / "reference").mkdir()
        reference = episodes[sample["reference_episode"]]
        instruction = reference["annotations"][reference["reference_annotation_index"]]
        (temporary / "reference" / "instruction.txt").write_text(instruction + "\n", encoding="utf-8")
        instruction_card(instruction, temporary / "reference" / "instruction.png")
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        render_pair(frames, ord(sample["correct_panel"]) - ord("A"), temporary / "input_video.mp4", temporary / "target_video.mp4")
        build_full_metadata(
            temporary,
            sample,
            episodes,
            _SAMPLE_CONTEXT["pipeline_commit"],
            _SAMPLE_CONTEXT["census_digest"],
            _SAMPLE_CONTEXT["source_lock_digest"],
        )
        validate_sample_directory(temporary, expected_commit=_SAMPLE_CONTEXT["pipeline_commit"])
        os.replace(temporary, final_root)
        temporary_parent.rmdir()
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return {
        "sample_id": sample_id,
        "resumed": False,
        "files": {name: {"bytes": (final_root / name).stat().st_size, "sha256": sha256_file(final_root / name)} for name in PAYLOADS},
    }


def generate_full_samples(census_path: Path, clip_root: Path, output_root: Path, pipeline_commit: str, workers: int) -> dict[str, Any]:
    census = json.loads(census_path.read_text(encoding="utf-8"))
    validate_full_census(census)
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_sample_worker,
        initargs=(str(census_path), str(clip_root), str(output_root), pipeline_commit),
    ) as executor:
        for complete, record in enumerate(executor.map(_generate_sample, census["samples"], chunksize=1), 1):
            records.append(record)
            if complete % 100 == 0:
                print(json.dumps({"samples_complete": complete, "samples_total": census["sample_count"]}), flush=True)
    return {
        "schema_version": "rv2v-task383-full-local-generation/1",
        "task": TASK_PREFIX,
        "pipeline_commit": pipeline_commit,
        "census_digest": census["census_digest"],
        "source_lock_digest": census["source_lock_digest"],
        "sample_count": len(records),
        "output_order": [record["sample_id"] for record in records],
        "samples": records,
    }
