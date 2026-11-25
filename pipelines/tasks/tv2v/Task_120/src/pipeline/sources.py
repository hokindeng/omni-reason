"""Discover aligned MPI Sintel RGB and forward-flow assets."""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, List


_FRAME_RE = re.compile(r"^frame_(\d+)\.png$")
_PASSES = ("clean", "final")
_RAW_ARCHIVE_NAME = "MPI-Sintel-complete.zip"


@dataclass
class SequenceSource:
    render_pass: str
    sequence: str
    container: str
    rgb_frame_ids: List[str]
    flow_frame_ids: List[str]
    read_image: Callable[[str], bytes]
    read_flow: Callable[[str], bytes]
    read_invalid: Callable[[str], bytes | None]
    close: Callable[[], None] = lambda: None
    fps: float = 24.0
    width: int = 1024
    height: int = 436

    @property
    def stable_key(self) -> str:
        return f"{self.render_pass}/{self.sequence}"


def _training_parts(path: PurePosixPath) -> tuple[int, str, str] | None:
    parts = path.parts
    for index, part in enumerate(parts):
        if part == "training" and len(parts) > index + 3:
            return index, parts[index + 1], parts[index + 2]
    return None


def _from_zip(path: Path) -> List[SequenceSource]:
    archive = zipfile.ZipFile(path)
    name_list = archive.namelist()
    if len(name_list) != len(set(name_list)):
        archive.close()
        raise ValueError(f"ZIP contains duplicate member names: {path}")
    names = set(name_list)
    rgb: Dict[tuple[str, str], Dict[str, str]] = {}
    for name in sorted(names):
        item = PurePosixPath(name)
        parsed = _training_parts(item)
        match = _FRAME_RE.match(item.name)
        if not parsed or not match:
            continue
        root_index, category, sequence = parsed
        if category not in _PASSES:
            continue
        frame_id = match.group(1)
        prefix = PurePosixPath(*item.parts[: root_index + 1])
        frames = rgb.setdefault((category, sequence), {})
        if frame_id in frames:
            archive.close()
            raise ValueError(f"duplicate RGB ID for {category}/{sequence}/{frame_id}")
        frames[frame_id] = name
    sequences = []
    for (render_pass, sequence), images in sorted(rgb.items()):
        rgb_ids = sorted(images, key=int)
        flow_assets: Dict[str, tuple[str, str]] = {}
        prefix = PurePosixPath(*PurePosixPath(images[rgb_ids[0]]).parts[:-3])
        for frame_id in rgb_ids:
            flow_name = str(prefix / "flow" / sequence / f"frame_{frame_id}.flo")
            invalid_name = str(prefix / "invalid" / sequence / f"frame_{frame_id}.png")
            if flow_name in names:
                if invalid_name not in names:
                    raise ValueError(f"missing invalid mask for {render_pass}/{sequence}/{frame_id}")
                flow_assets[frame_id] = (flow_name, invalid_name)
        flow_ids = sorted(flow_assets, key=int)
        _validate_ids(render_pass, sequence, rgb_ids, flow_ids)
        sequences.append(
            SequenceSource(
                render_pass=render_pass,
                sequence=sequence,
                container=_RAW_ARCHIVE_NAME,
                rgb_frame_ids=rgb_ids,
                flow_frame_ids=flow_ids,
                read_image=lambda frame_id, images=images, archive=archive: archive.read(images[frame_id]),
                read_flow=lambda frame_id, assets=flow_assets, archive=archive: archive.read(assets[frame_id][0]),
                read_invalid=lambda frame_id, assets=flow_assets, archive=archive: archive.read(assets[frame_id][1]),
                close=archive.close,
            )
        )
    if not sequences:
        archive.close()
    return sequences


def _from_extracted(root: Path) -> List[SequenceSource]:
    rgb: Dict[tuple[str, str], Dict[str, Path]] = {}
    for image_path in sorted(root.rglob("frame_*.png")):
        try:
            relative = image_path.relative_to(root)
        except ValueError:
            continue
        parsed = _training_parts(PurePosixPath(relative.as_posix()))
        match = _FRAME_RE.match(image_path.name)
        if not parsed or not match:
            continue
        root_index, category, sequence = parsed
        if category not in _PASSES:
            continue
        training_root = root.joinpath(*relative.parts[: root_index + 1])
        frame_id = match.group(1)
        frames = rgb.setdefault((category, sequence), {})
        if frame_id in frames:
            raise ValueError(f"duplicate extracted RGB ID for {category}/{sequence}/{frame_id}")
        frames[frame_id] = image_path
    sequences = []
    for (render_pass, sequence), images in sorted(rgb.items()):
        rgb_ids = sorted(images, key=int)
        first = images[rgb_ids[0]]
        training_root = first.parents[2]
        flow_assets: Dict[str, tuple[Path, Path]] = {}
        for frame_id in rgb_ids:
            flow_path = training_root / "flow" / sequence / f"frame_{frame_id}.flo"
            invalid_path = training_root / "invalid" / sequence / f"frame_{frame_id}.png"
            if flow_path.is_file():
                if not invalid_path.is_file():
                    raise ValueError(f"missing invalid mask for {render_pass}/{sequence}/{frame_id}")
                flow_assets[frame_id] = (flow_path, invalid_path)
        flow_ids = sorted(flow_assets, key=int)
        _validate_ids(render_pass, sequence, rgb_ids, flow_ids)
        sequences.append(
            SequenceSource(
                render_pass=render_pass,
                sequence=sequence,
                container=_RAW_ARCHIVE_NAME,
                rgb_frame_ids=rgb_ids,
                flow_frame_ids=flow_ids,
                read_image=lambda frame_id, images=images: images[frame_id].read_bytes(),
                read_flow=lambda frame_id, assets=flow_assets: assets[frame_id][0].read_bytes(),
                read_invalid=lambda frame_id, assets=flow_assets: assets[frame_id][1].read_bytes(),
            )
        )
    return sequences


def _validate_ids(render_pass: str, sequence: str, rgb_ids: List[str], flow_ids: List[str]) -> None:
    if len(rgb_ids) != len(flow_ids) + 1:
        raise ValueError(f"{render_pass}/{sequence}: expected N RGB and N-1 flow frames")
    if flow_ids != rgb_ids[:-1]:
        raise ValueError(f"{render_pass}/{sequence}: flow IDs must match all RGB IDs except the last")
    for ids, label in ((rgb_ids, "RGB"), (flow_ids, "flow")):
        numbers = [int(item) for item in ids]
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            raise ValueError(f"{render_pass}/{sequence}: non-contiguous {label} IDs")


def discover_sequences(dataset_root: Path, source_filter: str | None = None) -> List[SequenceSource]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    extracted = _from_extracted(dataset_root)
    by_key = {sequence.stable_key: sequence for sequence in extracted}
    zip_paths = [dataset_root] if dataset_root.suffix.lower() == ".zip" else sorted(dataset_root.rglob("*.zip"))
    for zip_path in zip_paths:
        zip_sequences = _from_zip(zip_path)
        retained = False
        for sequence in zip_sequences:
            if sequence.stable_key not in by_key:
                by_key[sequence.stable_key] = sequence
                retained = True
        if zip_sequences and not retained:
            zip_sequences[0].close()
    result = [by_key[key] for key in sorted(by_key)]
    if source_filter:
        token = source_filter.lower()
        result = [sequence for sequence in result if token in sequence.stable_key.lower()]
    if not result:
        raise FileNotFoundError(f"No supervised Sintel training sequences found under {dataset_root}")
    return result
