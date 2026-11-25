"""Deterministic SoftVTBench manifest and synchronized-stream resolution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import FRAME_COUNT, STRIDE, SUBSETS, TASK_KEY

DEMO_RE = re.compile(r"demo_(\d+)$")


@dataclass(frozen=True)
class Episode:
    subset: str
    task_suite: str
    task_id: int
    aligned_demo: str
    demo_id: str
    language: str
    num_samples: int
    eye_video: Path
    left_video: Path
    right_video: Path

    @property
    def episode_key(self) -> str:
        return f"{self.subset}/{self.task_suite}_task{self.task_id}/{self.aligned_demo}"


@dataclass(frozen=True)
class Candidate:
    index: int
    episode: Episode
    start: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_KEY}_{self.index:09d}"

    @property
    def stop(self) -> int:
        return self.start + FRAME_COUNT


def _demo_number(value: str) -> int:
    match = DEMO_RE.fullmatch(value)
    if not match:
        raise ValueError(f"invalid aligned demo: {value}")
    return int(match.group(1))


def _publisher_paths(source_root: Path, row: dict[str, object], subset: str) -> tuple[Path, Path, Path]:
    task_suite = str(row["task_suite"])
    task_id = int(row["task_id"])
    aligned_demo = str(row["aligned_demo"])
    task_dir = f"{task_suite}_task{task_id}"
    base = source_root / subset / task_suite / task_dir / "video_datasets" / task_dir
    eye = base / "videos" / f"{aligned_demo}_eye_in_hand_rgb.mp4"
    left = base / "tactile_outputs" / f"{aligned_demo}_gsmini_left_markers_rgb.mp4"
    right = base / "tactile_outputs" / f"{aligned_demo}_gsmini_right_markers_rgb.mp4"
    if all(path.is_file() for path in (eye, left, right)):
        return eye, left, right

    # Explicit small-download layout used only by build_demo.py. It keeps the
    # same subset/task identity and never falls back to global demo IDs.
    selected = source_root / "selected" / subset / task_dir
    if aligned_demo == "demo_0":
        selected_paths = (
            selected / "eye_in_hand_rgb.mp4",
            selected / "gsmini_left_markers_rgb.mp4",
            selected / "gsmini_right_markers_rgb.mp4",
        )
        if all(path.is_file() for path in selected_paths):
            return selected_paths
    return eye, left, right


def load_episodes(source_root: str | Path) -> list[Episode]:
    source_root = Path(source_root)
    episodes: list[Episode] = []
    for subset in SUBSETS:
        manifest = source_root / subset / "manifest.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        rows: list[dict[str, object]] = []
        with manifest.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                if row.get("success") is not True:
                    raise ValueError(f"{manifest}:{line_number}: non-success row")
                rows.append(row)
        rows.sort(key=lambda row: (int(row["task_id"]), _demo_number(str(row["aligned_demo"]))))
        for row in rows:
            eye, left, right = _publisher_paths(source_root, row, subset)
            episodes.append(
                Episode(
                    subset=subset,
                    task_suite=str(row["task_suite"]),
                    task_id=int(row["task_id"]),
                    aligned_demo=str(row["aligned_demo"]),
                    demo_id=str(row["demo_id"]),
                    language=str(row["language"]),
                    num_samples=int(row["num_samples"]),
                    eye_video=eye,
                    left_video=left,
                    right_video=right,
                )
            )
    return episodes


def build_candidates(source_root: str | Path) -> list[Candidate]:
    candidates: list[Candidate] = []
    for episode in load_episodes(source_root):
        for start in range(0, episode.num_samples - FRAME_COUNT + 1, STRIDE):
            candidates.append(Candidate(index=len(candidates) + 1, episode=episode, start=start))
    return candidates


def candidate_record(candidate: Candidate) -> dict[str, object]:
    episode = candidate.episode
    return {
        "index": candidate.index,
        "sample_id": candidate.sample_id,
        "subset": episode.subset,
        "task_suite": episode.task_suite,
        "publisher_task_id": episode.task_id,
        "aligned_demo": episode.aligned_demo,
        "demo_id": episode.demo_id,
        "start": candidate.start,
        "stop_exclusive": candidate.stop,
        "source_available": all(
            path.is_file() for path in (episode.eye_video, episode.left_video, episode.right_video)
        ),
    }
