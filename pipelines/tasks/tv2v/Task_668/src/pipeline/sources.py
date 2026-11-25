"""Source-inventory validation and deterministic candidate construction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import config


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    scene_id: str
    camera: str
    archive_path: str
    archive_size_bytes: int
    stratum: str
    fps: float
    width: int
    height: int
    num_frames: int
    scene_root: Path
    rgb_records: tuple[dict[str, object], ...]
    seg_records: tuple[dict[str, object], ...]
    caption_record: dict[str, object]
    camera_record: dict[str, object]
    inventory_digest: str
    inventory_file_sha256: str
    scene_record_sha256: str


def select_gate_b(candidates: tuple[Candidate, ...]) -> tuple[Candidate, ...]:
    by_scene = {candidate.scene_id: candidate for candidate in candidates}
    ordered_ids = tuple(str(item["scene_id"]) for item in config.GATE_B_SCENES)
    missing = set(ordered_ids) - set(by_scene)
    if missing:
        raise ValueError(f"source inventory lacks frozen Gate B scenes: {sorted(missing)}")
    return tuple(by_scene[scene_id] for scene_id in ordered_ids)


def _verify_record(root: Path, record: dict[str, object]) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("source file record schema differs")
    relative = str(record["path"])
    if relative.startswith(("/", "~")) or ".." in Path(relative).parts:
        raise ValueError("unsafe source inventory path")
    path = root / relative
    if not path.is_file() or path.stat().st_size != int(record["bytes"]):
        raise ValueError(f"source file size differs: {relative}")
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"source file digest differs: {relative}")
    return path


def load_candidates(raw_root: Path) -> tuple[Candidate, ...]:
    inventory_path = raw_root / "source_inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version", "dataset", "main_revision", "shard_revision", "scenes", "inventory_digest"
    }
    if set(inventory) != expected_keys or inventory["schema_version"] != "task668-physinone-source-inventory/1":
        raise ValueError("source inventory schema differs")
    if inventory["dataset"] != config.SOURCE_DATASET:
        raise ValueError("source dataset differs")
    if inventory["main_revision"] != config.SOURCE_MAIN_REVISION or inventory["shard_revision"] != config.SOURCE_SHARD_REVISION:
        raise ValueError("source revision differs")
    unsigned = {key: value for key, value in inventory.items() if key != "inventory_digest"}
    if hashlib.sha256(canonical_json(unsigned)).hexdigest() != inventory["inventory_digest"]:
        raise ValueError("source inventory digest differs")
    frozen = {item["scene_id"]: item for item in config.GATE_B_SCENES}
    records = sorted(inventory["scenes"], key=lambda item: item["archive_path"])
    candidates = []
    for ordinal, record in enumerate(records):
        expected_record_keys = {
            "scene_id", "camera", "archive_path", "archive_size_bytes", "stratum",
            "fps", "width", "height", "num_frames", "camera_metadata", "caption",
            "rgb", "seg",
        }
        if set(record) != expected_record_keys:
            raise ValueError("source scene record schema differs")
        scene_id = str(record["scene_id"])
        if scene_id in frozen:
            expected = frozen[scene_id]
            for key in ("camera", "archive_path", "archive_size_bytes", "stratum"):
                if record[key] != expected[key]:
                    raise ValueError(f"frozen source fact differs for {scene_id}: {key}")
        if not scene_id or "/" in scene_id or ".." in Path(scene_id).parts:
            raise ValueError("unsafe source scene ID")
        archive_path = str(record["archive_path"])
        if not archive_path.endswith(".zip") or archive_path.startswith(("/", "~")) or ".." in Path(archive_path).parts:
            raise ValueError(f"unsafe source archive path: {archive_path}")
        if int(record["archive_size_bytes"]) <= 0 or not str(record["camera"]):
            raise ValueError(f"invalid source facts for {scene_id}")
        camera_record = record["camera_metadata"]
        caption_record = record["caption"]
        _verify_record(raw_root, camera_record)
        _verify_record(raw_root, caption_record)
        rgb_records = tuple(record["rgb"])
        seg_records = tuple(record["seg"])
        if len(rgb_records) != len(seg_records) or len(rgb_records) != int(record["num_frames"]):
            raise ValueError(f"frame counts differ for {scene_id}")
        for source_record in (*rgb_records, *seg_records):
            _verify_record(raw_root, source_record)
        candidates.append(Candidate(
            ordinal=ordinal,
            sample_id=f"{config.TASK_ID}_{config.TASK_NAME}_{ordinal:09d}",
            scene_id=scene_id,
            camera=str(record["camera"]),
            archive_path=str(record["archive_path"]),
            archive_size_bytes=int(record["archive_size_bytes"]),
            stratum=str(record["stratum"]),
            fps=float(record["fps"]),
            width=int(record["width"]),
            height=int(record["height"]),
            num_frames=int(record["num_frames"]),
            scene_root=raw_root / "scenes" / scene_id,
            rgb_records=rgb_records,
            seg_records=seg_records,
            caption_record=caption_record,
            camera_record=camera_record,
            inventory_digest=str(inventory["inventory_digest"]),
            inventory_file_sha256=sha256_file(inventory_path),
            scene_record_sha256=hashlib.sha256(canonical_json(record)).hexdigest(),
        ))
    if set(frozen) - {candidate.scene_id for candidate in candidates}:
        raise ValueError("source inventory does not contain the complete frozen Gate B set")
    return tuple(candidates)
