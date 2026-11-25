"""Resolve publisher manifests to the pinned local snapshot."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .config import SUBSETS

VIDEO_RE = re.compile(r"demo_(\d+)_(agentview|eye_in_hand)_rgb\.mp4$")
TASK_RE = re.compile(r"(?:^|_)task(\d+)$")


@dataclass(frozen=True)
class EpisodeSource:
    subset: str
    task_id: int
    aligned_demo: str
    demo_id: str
    language: str
    manifest_num_samples: int
    hdf5_path: Path
    hdf5_member: str
    agent_video: Path
    eye_video: Path
    pairing_basis: str

    @property
    def episode_key(self) -> str:
        return f"{self.subset}/task{self.task_id}/{self.aligned_demo}"


def _task_id_from_path(path: Path) -> int | None:
    # Resolve the nearest publisher task directory.  Absolute snapshot roots
    # may themselves contain names such as ``task413`` and must never shadow
    # ``libero_object_task1`` / ``libero_spatial_task1`` below them.
    for part in reversed(path.parts):
        match = TASK_RE.search(part)
        if match:
            return int(match.group(1))
    return None


def _index_subset(subset_root: Path) -> tuple[dict[str, Path], dict[tuple[int, str, str], Path]]:
    hdf5: dict[str, Path] = {}
    videos: dict[tuple[int, str, str], Path] = {}
    for path in sorted(subset_root.rglob("*.hdf5")):
        if path.name in hdf5:
            raise RuntimeError(f"duplicate HDF5 basename in {subset_root}: {path.name}")
        hdf5[path.name] = path
    for path in sorted(subset_root.rglob("*.mp4")):
        match = VIDEO_RE.match(path.name)
        if not match:
            continue
        task_id = _task_id_from_path(path)
        if task_id is None:
            raise RuntimeError(f"cannot determine task id for {path}")
        demo_index, view = match.groups()
        key = (task_id, demo_index, view)
        if key in videos:
            raise RuntimeError(f"duplicate video identity {key}: {path}")
        videos[key] = path
    return hdf5, videos


def iter_sources(snapshot_root: Path) -> Iterator[EpisodeSource]:
    for subset in SUBSETS:
        subset_root = snapshot_root / subset
        manifest_path = subset_root / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        hdf5_index, video_index = _index_subset(subset_root)
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                aligned_demo = str(row["aligned_demo"])
                demo_match = re.fullmatch(r"demo_(\d+)", aligned_demo)
                if not demo_match:
                    raise RuntimeError(f"invalid aligned_demo at {manifest_path}:{line_number}")
                task_id = int(row["task_id"])
                hdf5_name = Path(str(row["aligned_hdf5"])).name
                if hdf5_name not in hdf5_index:
                    raise FileNotFoundError(f"{subset}: missing aligned HDF5 {hdf5_name}")
                demo_index = demo_match.group(1)
                try:
                    agent = video_index[(task_id, demo_index, "agentview")]
                    eye = video_index[(task_id, demo_index, "eye_in_hand")]
                except KeyError as exc:
                    raise FileNotFoundError(f"{subset}/task{task_id}/{aligned_demo}: missing RGB stream {exc}") from exc
                # Independently bind the actual resolver to the publisher's
                # declared paths, not only a coincidentally matching basename.
                task_dir = f"{row['task_suite']}_task{task_id}"
                def suffix(value):
                    path = Path(value)
                    if isinstance(value, Path):
                        path = path.relative_to(subset_root)
                    parts = path.parts
                    if task_dir not in parts:
                        raise ValueError("missing publisher task directory")
                    # Official video paths repeat the task directory beneath
                    # video_datasets; compare the complete suffix from the first.
                    return parts[parts.index(task_dir):]
                if suffix(row['aligned_hdf5']) != suffix(hdf5_index[hdf5_name]):
                    raise ValueError("publisher HDF5 declaration differs")
                camera_list = row.get('video_files', row.get('single_videos', []))
                if not isinstance(camera_list, list):
                    raise ValueError('invalid publisher camera list')
                pairing_basis = 'explicit-camera-list' if camera_list else 'documented-layout'
                for path in (agent, eye):
                    if camera_list:
                        declared = [v for v in camera_list if Path(v).name == path.name]
                        if len(declared) != 1 or suffix(declared[0]) != suffix(path):
                            raise ValueError("publisher RGB declaration differs")
                    elif suffix(path) != (task_dir, 'video_datasets', task_dir, 'videos', path.name):
                        raise ValueError('camera is outside the publisher documented aligned layout')
                yield EpisodeSource(
                    subset=subset,
                    task_id=task_id,
                    aligned_demo=aligned_demo,
                    demo_id=str(row["demo_id"]),
                    language=str(row["language"]),
                    manifest_num_samples=int(row["num_samples"]),
                    hdf5_path=hdf5_index[hdf5_name],
                    hdf5_member=f"data/{aligned_demo}",
                    agent_video=agent,
                    eye_video=eye,
                    pairing_basis=pairing_basis,
                )
