"""Parse and validate the official SA-FARI YTVIS-style annotations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from . import config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    video: dict[str, Any]
    annotations: tuple[dict[str, Any], ...]

    @property
    def video_name(self) -> str:
        return str(self.video["video_name"])

    @property
    def sample_id(self) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{self.ordinal + 1:09d}"


def _load(path: Path, split: str) -> list[tuple[str, dict[str, Any], tuple[dict[str, Any], ...]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if set(payload) != {"info", "videos", "annotations", "categories", "video_np_pairs"}:
        raise ValueError(f"SA-FARI annotation schema changed: {path}")
    videos = payload["videos"]
    expected = config.EXPECTED_TEST_VIDEOS if split == "test" else config.EXPECTED_TRAIN_VIDEOS
    if len(videos) != expected:
        raise ValueError(f"SA-FARI {split} video count changed: {len(videos)} != {expected}")
    grouped: dict[int, list[dict[str, Any]]] = {int(video["id"]): [] for video in videos}
    for annotation in payload["annotations"]:
        grouped[int(annotation["video_id"])].append(annotation)
    rows = []
    for video in videos:
        name = str(video["video_name"])
        annotations = tuple(sorted(grouped[int(video["id"])], key=lambda item: int(item["id"])))
        if not annotations:
            # The publisher's train split contains two released videos with no
            # positive masklet annotation.  Such a video cannot produce the
            # task's required non-identity Target, so Full excludes it by this
            # deterministic publisher-backed criterion instead of failing the
            # complete census or fabricating an annotation.
            continue
        length = int(video["length"])
        if len(video["file_names"]) != length:
            raise ValueError(f"SA-FARI frame-name length mismatch: {name}")
        for annotation in annotations:
            if len(annotation["segmentations"]) != length:
                raise ValueError(f"SA-FARI masklet length mismatch: {name}")
        rows.append((split, video, annotations))
    return rows


def load_candidates(annotation_root: Path) -> tuple[Candidate, ...]:
    rows: list[tuple[str, dict[str, Any], tuple[dict[str, Any], ...]]] = []
    test = annotation_root / "sa_fari_test_ext.json"
    train = annotation_root / "sa_fari_train_ext.json"
    if test.is_file():
        rows.extend(_load(test, "test"))
    if train.is_file():
        rows.extend(_load(train, "train"))
    if not rows:
        raise FileNotFoundError("no official SA-FARI *_ext.json annotation found")
    rows.sort(key=lambda row: (row[0], str(row[1]["video_name"])))
    return tuple(
        Candidate(ordinal=index, split=split, video=video, annotations=annotations)
        for index, (split, video, annotations) in enumerate(rows)
    )


def select_gate_b(candidates: tuple[Candidate, ...]) -> tuple[Candidate, ...]:
    by_name = {candidate.video_name: candidate for candidate in candidates if candidate.split == "test"}
    if set(config.GATE_B_VIDEO_NAMES) - set(by_name):
        raise ValueError("frozen Gate B video is absent from the official test annotation")
    return tuple(by_name[name] for name in config.GATE_B_VIDEO_NAMES)
