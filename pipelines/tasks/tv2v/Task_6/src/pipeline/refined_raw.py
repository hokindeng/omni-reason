"""Bounded archive readers for the Task 6 refined Raw collection."""

from __future__ import annotations

import io
import json
import re
import subprocess
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


INDEX_PATH = Path(__file__).with_name("refined_raw_index.json")


@dataclass(frozen=True)
class ArchiveClip:
    dataset_key: str
    dataset_name: str
    split: str
    source_id: str
    archive_keys: tuple[str, ...]
    frame_start: int
    frame_count: int


DATASET_NAMES = {
    "synthia_seqs": "SYNTHIA-SEQS",
    "kitti_step": "KITTI-STEP",
    "viper": "VIPER",
    "virtual_kitti_2": "Virtual KITTI 2",
    "carla_lane": "CARLA Lane Segmentation",
    "laia": "LAIA",
}


def load_index(path: Path = INDEX_PATH) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "task6-refined-raw-index/1":
        raise ValueError("Unsupported or missing refined Raw index")
    return payload


def indexed_clips(payload: dict) -> list[ArchiveClip]:
    result = []
    for group in payload["groups"]:
        for start in range(0, int(group["frame_count"]), int(payload["clip_frames"])):
            dataset = group["dataset"]
            result.append(ArchiveClip(
                dataset_key=dataset,
                dataset_name=DATASET_NAMES[dataset],
                split=group["source_id"].split("/", 1)[0],
                source_id=f'{group["source_id"]}:{start:06d}',
                archive_keys=tuple(group["archive_keys"]),
                frame_start=start,
                frame_count=min(int(payload["clip_frames"]), int(group["frame_count"]) - start),
            ))
    return result


class ArchiveReader:
    """Read selected members without expanding complete source archives."""

    def __init__(self, paths: dict[str, Path], *, names_cache=None):
        self.paths = paths
        self._names: dict[str, tuple[str, ...]] = (
            names_cache if names_cache is not None else {}
        )
        self._zip: dict[str, zipfile.ZipFile] = {}
        self._tar: dict[str, tarfile.TarFile] = {}
        self._temporary = tempfile.TemporaryDirectory(prefix="task6-archive-members-")
        self._extracted: dict[tuple[str, str], Path] = {}

    def close(self):
        for archive in [*self._zip.values(), *self._tar.values()]:
            archive.close()
        self._temporary.cleanup()

    def precache(self, key: str, members) -> None:
        """Extract selected expensive RAR/Zstandard members in one archive pass."""
        members = tuple(dict.fromkeys(members))
        missing = [member for member in members if (key, member) not in self._extracted]
        if not missing:
            return
        path = self.paths[key]
        lower = path.name.lower()
        if not lower.endswith((".rar", ".tar.zst", ".tzst", ".tar.gz", ".tgz")):
            return
        root = Path(self._temporary.name) / str(len(self._extracted))
        root.mkdir(parents=True)
        if lower.endswith(".rar"):
            subprocess.run(
                ["unrar", "x", "-idq", "-o+", str(path), *missing, f"{root}/"],
                check=True,
            )
        elif lower.endswith((".tar.zst", ".tzst")):
            subprocess.run(
                ["tar", "--zstd", "-xf", str(path), "-C", str(root), "--", *missing],
                check=True,
            )
        else:
            subprocess.run(
                ["tar", "-xzf", str(path), "-C", str(root), "--", *missing],
                check=True,
            )
        for member in missing:
            extracted = root / member
            if not extracted.is_file():
                raise KeyError(member)
            self._extracted[(key, member)] = extracted

    def names(self, key: str) -> tuple[str, ...]:
        if key in self._names:
            return self._names[key]
        path = self.paths[key]
        lower = path.name.lower()
        if lower.endswith(".zip"):
            archive = self._zip.setdefault(key, zipfile.ZipFile(path))
            names = tuple(name for name in archive.namelist() if not name.endswith("/"))
        elif lower.endswith(".rar"):
            output = subprocess.check_output(["7z", "l", "-ba", str(path)], text=True)
            names = tuple(fields[-1] for line in output.splitlines()
                          if (fields := line.split()) and not fields[-1].endswith("/"))
        elif lower.endswith((".tar.zst", ".tzst")):
            output = subprocess.check_output(["tar", "--zstd", "-tf", str(path)], text=True)
            names = tuple(line for line in output.splitlines() if line and not line.endswith("/"))
        else:
            archive = self._tar.setdefault(key, tarfile.open(path, "r:*"))
            names = tuple(member.name for member in archive.getmembers() if member.isfile())
        self._names[key] = names
        return names

    def bytes(self, key: str, member: str) -> bytes:
        extracted = self._extracted.get((key, member))
        if extracted is not None:
            return extracted.read_bytes()
        path = self.paths[key]
        lower = path.name.lower()
        if lower.endswith(".zip"):
            return self._zip.setdefault(key, zipfile.ZipFile(path)).read(member)
        if lower.endswith(".rar"):
            return subprocess.check_output(["7z", "x", "-so", str(path), member])
        if lower.endswith((".tar.zst", ".tzst")):
            return subprocess.check_output(["tar", "--zstd", "-xOf", str(path), member])
        archive = self._tar.setdefault(key, tarfile.open(path, "r:*"))
        extracted = archive.extractfile(member)
        if extracted is None:
            raise KeyError(member)
        return extracted.read()

    def image(self, key: str, member: str, flags=cv2.IMREAD_UNCHANGED):
        return cv2.imdecode(np.frombuffer(self.bytes(key, member), dtype=np.uint8), flags)


def _window(values, clip: ArchiveClip):
    values = sorted(values)
    return values[clip.frame_start:clip.frame_start + clip.frame_count]


def paired_members(reader: ArchiveReader, clip: ArchiveClip):
    """Return deterministic (RGB archive/member, label archive/member) pairs."""
    keys = clip.archive_keys
    group = clip.source_id.rsplit(":", 1)[0]
    if clip.dataset_key == "synthia_seqs":
        key = keys[0]
        marker = "/RGB/Stereo_Left/Omni_F/"
        rgb = [name for name in reader.names(key) if marker in name and name.endswith(".png")]
        pairs = [(name, name.replace(marker, "/GT/LABELS/Stereo_Left/Omni_F/"))
                 for name in rgb]
        names = set(reader.names(key))
        return [(key, a, key, b) for a, b in _window([p for p in pairs if p[1] in names], clip)]
    if clip.dataset_key == "kitti_step":
        rgb_key, label_key = keys
        split, sequence = group.split("/")
        label_prefix = f"kitti-step/panoptic_maps/{split}/{sequence}/"
        labels = [name for name in reader.names(label_key)
                  if name.startswith(label_prefix) and name.endswith(".png")]
        pairs = []
        rgb_names = set(reader.names(rgb_key))
        for label in labels:
            frame = Path(label).stem
            rgb = f"training/image_02/{sequence}/{frame}.png"
            if rgb in rgb_names:
                pairs.append((rgb, label))
        return [(rgb_key, a, label_key, b) for a, b in _window(pairs, clip)]
    if clip.dataset_key == "virtual_kitti_2":
        rgb_key, label_key = keys
        sequence, camera = group.rsplit("/", 1)
        prefix = f"{sequence}/frames/rgb/{camera}/"
        labels = set(reader.names(label_key))
        pairs = []
        for rgb in reader.names(rgb_key):
            if rgb.startswith(prefix) and rgb.endswith(".jpg"):
                frame = re.search(r"(\d{5})\.jpg$", rgb).group(1)
                label = f"{sequence}/frames/classSegmentation/{camera}/classgt_{frame}.png"
                if label in labels:
                    pairs.append((rgb, label))
        return [(rgb_key, a, label_key, b) for a, b in _window(pairs, clip)]
    if clip.dataset_key == "carla_lane":
        key = keys[0]
        names = set(reader.names(key))
        prefix = f"dataset/{group}/rgb/"
        pairs = [(name, name.replace("/rgb/", "/label_raw/"))
                 for name in names if name.startswith(prefix) and name.endswith(".png")]
        return [(key, a, key, b) for a, b in _window([p for p in pairs if p[1] in names], clip)]
    if clip.dataset_key == "laia":
        rgb_key, label_key = keys
        labels = {re.search(r"_(\d{7})\.png$", name).group(1): name
                  for name in reader.names(label_key)
                  if re.search(r"_(\d{7})\.png$", name)}
        pairs = []
        for rgb in reader.names(rgb_key):
            match = re.search(r"_(\d{7})\.jpg$", rgb)
            if match and match.group(1) in labels:
                pairs.append((rgb, labels[match.group(1)]))
        return [(rgb_key, a, label_key, b) for a, b in _window(pairs, clip)]
    raise ValueError(f"{clip.dataset_key} uses a specialized materializer")
