"""Load and validate the official SSv2 train/validation annotation inventory."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate


ANNOTATION_NAMES = {
    "train": ("train.json", "something-something-v2-train.json"),
    "validation": (
        "validation.json",
        "something-something-v2-validation.json",
    ),
}


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _annotation_path(raw_root: Path, split: str) -> Path:
    roots = (raw_root / "annotations", raw_root)
    for root in roots:
        for name in ANNOTATION_NAMES[split]:
            candidate = root / name
            if candidate.is_file():
                return candidate
    expected = ", ".join(ANNOTATION_NAMES[split])
    raise FileNotFoundError(f"missing {split} annotation JSON; expected {expected}")


def _video_path(raw_root: Path, video_id: str) -> Path:
    candidates = (
        raw_root / "videos" / f"{video_id}.webm",
        raw_root / "20bn-something-something-v2" / f"{video_id}.webm",
        raw_root / f"{video_id}.webm",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _video_sort_key(video_id: str) -> tuple[int, int | str, str]:
    if video_id.isdecimal():
        return (0, int(video_id), video_id)
    return (1, video_id, video_id)


def _load_rows(path: Path, split: str) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"{split} annotations must be a JSON array")
    rows: list[dict[str, Any]] = []
    for ordinal, row in enumerate(value):
        if not isinstance(row, dict):
            raise ValueError(f"{split} annotation row {ordinal} must be an object")
        video_id = str(row.get("id", "")).strip()
        label = row.get("label")
        template = row.get("template")
        placeholders = row.get("placeholders", [])
        if not video_id:
            raise ValueError(f"{split} annotation row {ordinal} has no video id")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{split} video {video_id} has no filled label")
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"{split} video {video_id} has no template")
        if not isinstance(placeholders, list) or not all(
            isinstance(item, str) for item in placeholders
        ):
            raise ValueError(f"{split} video {video_id} placeholders are malformed")
        rows.append(
            {
                "video_id": video_id,
                "official_filled_label": label.strip(),
                "official_template": template.strip(),
                "placeholders": tuple(placeholders),
            }
        )
    rows.sort(key=lambda item: _video_sort_key(str(item["video_id"])))
    return rows


def load_candidates(
    raw_root: str | Path,
    *,
    require_complete_source: bool = False,
    require_videos: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], list[Candidate]]:
    config.validate()
    root = Path(raw_root).resolve()
    annotation_paths = {
        split: _annotation_path(root, split) for split in ("train", "validation")
    }
    split_rows = {
        split: _load_rows(annotation_paths[split], split)
        for split in ("train", "validation")
    }
    observed_counts = {split: len(rows) for split, rows in split_rows.items()}
    expected_counts = {
        "train": config.train_count,
        "validation": config.validation_count,
    }
    if require_complete_source and observed_counts != expected_counts:
        raise ValueError(
            f"complete SSv2 counts mismatch: {observed_counts} != {expected_counts}"
        )

    all_ids = [
        str(row["video_id"])
        for split in ("train", "validation")
        for row in split_rows[split]
    ]
    duplicate_ids = sorted(
        video_id for video_id, count in Counter(all_ids).items() if count != 1
    )
    if duplicate_ids:
        raise ValueError(f"duplicate video IDs across train/validation: {duplicate_ids[:10]}")

    candidates: list[Candidate] = []
    for split in ("train", "validation"):
        for row in split_rows[split]:
            video_id = str(row["video_id"])
            video_path = _video_path(root, video_id)
            if require_videos and not video_path.is_file():
                raise FileNotFoundError(f"missing source video {video_id}: {video_path}")
            candidates.append(
                Candidate(
                    index=len(candidates),
                    split=split,
                    video_id=video_id,
                    official_filled_label=str(row["official_filled_label"]),
                    official_template=str(row["official_template"]),
                    placeholders=tuple(row["placeholders"]),
                    video_path=video_path,
                )
            )

    inventory_hasher = hashlib.sha256()
    for candidate in candidates:
        line = json.dumps(
            candidate.inventory_record(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        inventory_hasher.update(line.encode("utf-8") + b"\n")
    template_counts = Counter(
        candidate.official_template for candidate in candidates
    )
    inventory = {
        "schema_version": "task234-source-inventory/1",
        "dataset": config.source_dataset,
        "source_revision": config.source_revision,
        "raw_s3_prefix": config.raw_s3_prefix,
        "split_counts": observed_counts,
        "candidate_count": len(candidates),
        "template_count": len(template_counts),
        "annotation_files": {
            split: {
                "name": annotation_paths[split].name,
                "bytes": annotation_paths[split].stat().st_size,
                "sha256": sha256_file(annotation_paths[split]),
            }
            for split in ("train", "validation")
        },
        "candidate_inventory_sha256": inventory_hasher.hexdigest(),
        "template_counts": dict(sorted(template_counts.items())),
    }
    return inventory, candidates
