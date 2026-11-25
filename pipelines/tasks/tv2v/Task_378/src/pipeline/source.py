from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import DATASET_NAME, DATASET_REVISION, FILTER, RAW_PREFIX


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    clip_id: str
    video_id: str
    clip_path: str
    source_sha256: str
    source_bytes: int
    source_uri: str
    duration_sec: float
    width: int
    height: int
    fps: float
    start_sec: float
    end_sec: float
    motion_score: float
    optical_score: float
    aesthetic_score: float
    text_score: float
    pdq_group_id: str
    pdq_group_size: int
    cosmos_group_id: str
    cosmos_group_size: int
    tag_domain: str
    tag_scene: str
    tag_subjects: tuple[str, ...]
    tag_actions: tuple[str, ...]
    tag_style: str

    @property
    def sample_id(self) -> str:
        from .config import TASK_ID, TASK_NAME

        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    def segment_sample_id(self, segment_index: int) -> str:
        return f"{self.sample_id}_segment_{segment_index:03d}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_for(video_id: str) -> str:
    value = hashlib.sha256(video_id.encode("utf-8")).digest()[0]
    if value < 200:
        return "train"
    if value < 228:
        return "validation"
    return "test"


def eligible(row: dict[str, Any]) -> bool:
    return all(
        (
            min(int(row["width"]), int(row["height"])) >= FILTER["min_dimension_gte"],
            float(row["duration_sec"]) >= FILTER["duration_sec_gte"],
            float(row["optical_score"]) >= FILTER["optical_score_gte"],
            float(row["motion_score"]) >= FILTER["motion_score_gte"],
            float(row["aesthetic_score"]) >= FILTER["aesthetic_score_gte"],
            float(row["text_score"]) >= FILTER["text_score_gte"],
            int(row["pdq_is_best_clip_in_group"]) == 1,
            int(row["cosmos_is_best_clip_in_group"]) == 1,
            str(row["tag_watermark"]) == FILTER["watermark"],
            str(row["tag_domain"]) == FILTER["tag_domain"],
            not set(row["tag_subjects"]).intersection(FILTER["excluded_subject_tags"]),
        )
    )


def _quality_rank(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        min(int(row["width"]), int(row["height"])),
        float(row["optical_score"]),
        float(row["aesthetic_score"]),
        float(row["motion_score"]),
        float(row["duration_sec"]),
        int(row["filesize_bytes"]),
    )


def build_inventory(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    all_rows = list(rows)
    clip_ids = [str(row["clip_id"]) for row in all_rows]
    if len(clip_ids) != len(set(clip_ids)):
        raise ValueError("duplicate clip_id in source metadata")
    filtered = [row for row in all_rows if eligible(row)]
    by_video: dict[str, list[dict[str, Any]]] = {}
    for row in filtered:
        by_video.setdefault(str(row["video_id"]), []).append(row)
    retained: list[dict[str, Any]] = []
    for video_id, group in by_video.items():
        best_rank = max(_quality_rank(row) for row in group)
        tied = [row for row in group if _quality_rank(row) == best_rank]
        retained.append(min(tied, key=lambda row: str(row["clip_id"]).encode("utf-8")))

    split_order = {"train": 0, "validation": 1, "test": 2}
    retained.sort(
        key=lambda row: (
            split_order[split_for(str(row["video_id"]))],
            str(row["video_id"]).encode("utf-8"),
            str(row["clip_id"]).encode("utf-8"),
        )
    )
    candidates: list[dict[str, Any]] = []
    for ordinal, row in enumerate(retained):
        source_sha256 = str(row["sha256"])
        candidates.append(
            {
                "ordinal": ordinal,
                "split": split_for(str(row["video_id"])),
                "clip_id": str(row["clip_id"]),
                "video_id": str(row["video_id"]),
                "clip_path": str(row["clip_path"]),
                "source_sha256": source_sha256,
                "source_bytes": int(row["filesize_bytes"]),
                "source_uri": f"{RAW_PREFIX}/clips/{source_sha256}.mp4",
                "duration_sec": float(row["duration_sec"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "fps": float(row["fps"]),
                "start_sec": float(row["start_sec"]),
                "end_sec": float(row["end_sec"]),
                "motion_score": float(row["motion_score"]),
                "optical_score": float(row["optical_score"]),
                "aesthetic_score": float(row["aesthetic_score"]),
                "text_score": float(row["text_score"]),
                "pdq_group_id": str(row["pdq_group_id"]),
                "pdq_group_size": int(row["pdq_group_size"]),
                "cosmos_group_id": str(row["cosmos_group_id"]),
                "cosmos_group_size": int(row["cosmos_group_size"]),
                "tag_scene": str(row["tag_scene"]),
                "tag_domain": str(row["tag_domain"]),
                "tag_subjects": list(row["tag_subjects"]),
                "tag_actions": list(row["tag_actions"]),
                "tag_style": str(row["tag_style"]),
            }
        )
    logical_digest = hashlib.sha256(
        json.dumps(candidates, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "task378-vidaforge-source-inventory/1",
        "dataset": DATASET_NAME,
        "revision": DATASET_REVISION,
        "filter": FILTER,
        "source_row_count": len(all_rows),
        "metadata_eligible_count": len(filtered),
        "candidate_count": len(candidates),
        "excluded_same_video_extra_count": len(filtered) - len(retained),
        "ordering": "train,validation,test then video_id UTF-8 then clip_id UTF-8",
        "split_rule": (
            "sha256(video_id)[0]: 0-199 train, 200-227 validation, 228-255 test"
        ),
        "logical_inventory_sha256": logical_digest,
        "candidates": candidates,
    }


def load_inventory(path: Path) -> tuple[dict[str, Any], tuple[Candidate, ...]]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != "task378-vidaforge-source-inventory/1":
        raise ValueError("unexpected source inventory schema")
    if (
        record.get("dataset") != DATASET_NAME
        or record.get("revision") != DATASET_REVISION
    ):
        raise ValueError("source inventory dataset/revision mismatch")
    candidates = tuple(
        Candidate(
            **{
                **item,
                "tag_subjects": tuple(item["tag_subjects"]),
                "tag_actions": tuple(item["tag_actions"]),
            }
        )
        for item in record["candidates"]
    )
    if [item.ordinal for item in candidates] != list(range(len(candidates))):
        raise ValueError("candidate ordinals must be contiguous from zero")
    digest = hashlib.sha256(
        json.dumps(record["candidates"], sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    if digest != record.get("logical_inventory_sha256"):
        raise ValueError("source inventory digest mismatch")
    return record, candidates


def resolve_source(source_root: Path, candidate: Candidate) -> Path:
    choices = (
        source_root / f"{candidate.source_sha256}.mp4",
        source_root / Path(candidate.clip_path).name,
        source_root / candidate.clip_path,
    )
    for path in choices:
        if path.is_file():
            if path.stat().st_size != candidate.source_bytes:
                raise ValueError(f"source byte count mismatch: {path}")
            if file_sha256(path) != candidate.source_sha256:
                raise ValueError(f"source SHA-256 mismatch: {path}")
            return path
    raise FileNotFoundError(f"missing pinned source clip: {candidate.clip_id}")
