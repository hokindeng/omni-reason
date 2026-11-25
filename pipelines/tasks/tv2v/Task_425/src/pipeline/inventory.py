from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

SUPPORTED_SUFFIXES = {".jpeg", ".jpg", ".png"}


def _natural_key(value: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sequence_digest(files: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _frame_files(directory: Path) -> tuple[Path, ...]:
    files = tuple(
        sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES
            ),
            key=lambda path: _natural_key(path.name),
        )
    )
    if not files:
        raise ValueError(f"no supported frames in {directory}")
    if len({path.name for path in files}) != len(files):
        raise ValueError(f"duplicate frame names in {directory}")
    return files


def _geometry(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return int(image.width), int(image.height)


@dataclass(frozen=True)
class SequenceRecord:
    split: str
    set_id: str
    sequence_id: str
    source_id: str
    frame_count: int
    width: int
    height: int
    fps: int
    first_frame: str
    last_frame: str
    thermal_sequence_sha256: str
    visible_sequence_sha256: str


def locate_images_root(source_root: Path) -> Path:
    candidates = (
        source_root / "kaist-cvpr15" / "images",
        source_root / "images",
        source_root,
    )
    for candidate in candidates:
        if candidate.is_dir() and any(path.is_dir() and path.name.startswith("set") for path in candidate.iterdir()):
            return candidate
    raise ValueError("cannot locate KAIST images/setXX/VXXX/{lwir,visible} tree")


def _split_for_set(set_id: str) -> str:
    match = re.fullmatch(r"set(\d{2})", set_id)
    if match is None:
        raise ValueError(f"invalid KAIST set name: {set_id}")
    index = int(match.group(1))
    if 0 <= index <= 5:
        return "train"
    if 6 <= index <= 11:
        return "test"
    raise ValueError(f"unexpected KAIST set index: {set_id}")


def inventory(source_root: Path) -> dict[str, object]:
    images_root = locate_images_root(source_root)
    records: list[SequenceRecord] = []
    seen_thermal_digests: dict[str, str] = {}

    set_dirs = sorted(
        (path for path in images_root.iterdir() if path.is_dir() and path.name.startswith("set")),
        key=lambda path: _natural_key(path.name),
    )
    if not set_dirs:
        raise ValueError("KAIST release contains no set directories")

    for set_dir in set_dirs:
        split = _split_for_set(set_dir.name)
        sequence_dirs = sorted(
            (path for path in set_dir.iterdir() if path.is_dir()),
            key=lambda path: _natural_key(path.name),
        )
        if not sequence_dirs:
            raise ValueError(f"no sequences in {set_dir}")
        for sequence_dir in sequence_dirs:
            thermal_dir = sequence_dir / "lwir"
            visible_dir = sequence_dir / "visible"
            if not thermal_dir.is_dir() or not visible_dir.is_dir():
                raise ValueError(f"missing lwir/visible partner in {sequence_dir}")
            thermal_files = _frame_files(thermal_dir)
            visible_files = _frame_files(visible_dir)
            thermal_names = tuple(path.name for path in thermal_files)
            visible_names = tuple(path.name for path in visible_files)
            if thermal_names != visible_names:
                raise ValueError(f"lwir/visible frame names disagree in {sequence_dir}")

            thermal_geometry = {_geometry(path) for path in thermal_files}
            visible_geometry = {_geometry(path) for path in visible_files}
            if len(thermal_geometry) != 1 or thermal_geometry != visible_geometry:
                raise ValueError(f"lwir/visible geometry disagrees in {sequence_dir}")
            width, height = next(iter(thermal_geometry))

            thermal_digest = _sequence_digest(thermal_files)
            visible_digest = _sequence_digest(visible_files)
            source_id = f"{set_dir.name}/{sequence_dir.name}"
            if thermal_digest in seen_thermal_digests:
                raise ValueError(
                    "duplicate thermal sequence bytes: "
                    f"{seen_thermal_digests[thermal_digest]} and {source_id}"
                )
            seen_thermal_digests[thermal_digest] = source_id
            if thermal_digest == visible_digest:
                raise ValueError(f"byte-identical lwir and visible sequences: {source_id}")

            records.append(
                SequenceRecord(
                    split=split,
                    set_id=set_dir.name,
                    sequence_id=sequence_dir.name,
                    source_id=source_id,
                    frame_count=len(thermal_files),
                    width=width,
                    height=height,
                    fps=20,
                    first_frame=thermal_names[0],
                    last_frame=thermal_names[-1],
                    thermal_sequence_sha256=thermal_digest,
                    visible_sequence_sha256=visible_digest,
                )
            )

    return {
        "schema_version": "task425-kaist-source-inventory/1",
        "inventory_scope": "complete-upstream-release",
        "images_root": str(images_root),
        "sequence_count": len(records),
        "frame_pair_count": sum(record.frame_count for record in records),
        "splits": {
            split: sum(record.split == split for record in records)
            for split in ("train", "test")
        },
        "sequences": [asdict(record) for record in records],
    }


def write_inventory(source_root: Path, output_json: Path) -> dict[str, object]:
    result = inventory(source_root)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
