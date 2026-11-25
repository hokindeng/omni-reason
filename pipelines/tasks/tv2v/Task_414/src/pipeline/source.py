from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable

from .config import FRAME_COUNT

FRAME_RE = re.compile(r"^(?P<sequence>.+)/(?P<frame>[0-9]{4})_(?P<suffix>.+)$")


class SourceError(RuntimeError):
    def __init__(self, reason_code: str, message: str):
        super().__init__(message)
        self.reason_code = reason_code


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_members(unrar: str, archive: Path) -> list[str]:
    output = subprocess.check_output([unrar, "lb", str(archive)], text=True)
    return sorted({line.strip().replace("\\", "/").lstrip("./") for line in output.splitlines() if line.strip()})


def infer_object_count(suffixes: Iterable[str]) -> int:
    values = set(suffixes)
    numbered = []
    for suffix in values:
        match = re.fullmatch(r"mask_image_obj([0-9]+)\.png", suffix)
        if match:
            numbered.append(int(match.group(1)))
    if numbered:
        maximum = max(numbered)
        if sorted(set(numbered)) != list(range(1, maximum + 1)):
            raise SourceError("MASK_OBJECT_COUNT_MISMATCH", f"non-contiguous object mask identities: {sorted(set(numbered))}")
        return maximum
    return 1 if "mask_image.png" in values else 0


def required_suffixes(object_count: int) -> set[str]:
    result = {"event_image.png", "data.mat", "bbox.txt"}
    if object_count == 1:
        result.add("mask_image.png")
    else:
        result.update(f"mask_image_obj{index}.png" for index in range(1, object_count + 1))
    return result


def split_for_archive(archive_name: str) -> str:
    bucket = int(hashlib.sha256(archive_name.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 7 else "validation" if bucket < 9 else "test"


def deterministic_sample_id(candidate: dict[str, Any]) -> str:
    archive = Path(candidate["archive"]).stem.replace(" ", "_")
    sequence = candidate["sequence"].replace("/", "_")
    frames = candidate["frame_ids"]
    return f"epose_{archive}_{sequence}_{frames[0]:04d}_{frames[-1]:04d}"


def contiguous_windows(frames: list[int], *, stride: int = FRAME_COUNT) -> list[list[int]]:
    complete = set(frames)
    windows: list[list[int]] = []
    for start in sorted(frames):
        if windows and start < windows[-1][0] + stride:
            continue
        window = list(range(start, start + FRAME_COUNT))
        if all(frame in complete for frame in window):
            windows.append(window)
    return windows


def census_archive(unrar: str, archive: Path, release: dict[str, Any]) -> dict[str, Any]:
    if archive.stat().st_size != int(release["size"]):
        raise SourceError("SOURCE_HASH_MISMATCH", f"{archive}: publisher byte count differs")
    observed_md5 = md5_file(archive)
    if observed_md5 != release["md5"]:
        raise SourceError("SOURCE_HASH_MISMATCH", f"{archive}: publisher MD5 differs")
    members = archive_members(unrar, archive)
    by_sequence: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    exact: dict[tuple[str, int, str], str] = {}
    for member in members:
        match = FRAME_RE.match(member)
        if not match:
            continue
        sequence = match.group("sequence")
        frame = int(match.group("frame"))
        suffix = match.group("suffix")
        by_sequence[sequence][frame].add(suffix)
        exact[(sequence, frame, suffix)] = member
    sequences = []
    for sequence in sorted(by_sequence):
        frame_map = by_sequence[sequence]
        object_counts = {infer_object_count(value) for value in frame_map.values() if infer_object_count(value)}
        if len(object_counts) != 1:
            sequences.append({"sequence": sequence, "status": "excluded", "reason_code": "MASK_OBJECT_COUNT_MISMATCH", "observed_object_counts": sorted(object_counts)})
            continue
        object_count = next(iter(object_counts))
        required = required_suffixes(object_count)
        complete = sorted(frame for frame, suffixes in frame_map.items() if required <= suffixes)
        windows = contiguous_windows(complete)
        sequences.append({
            "sequence": sequence,
            "status": "eligible" if windows else "excluded",
            "reason_code": None if windows else "NONCONTIGUOUS_FRAME_IDS",
            "object_count": object_count,
            "observed_frame_count": len(frame_map),
            "complete_intersection_frame_count": len(complete),
            "complete_frame_range": [complete[0], complete[-1]] if complete else None,
            "candidate_windows": [{"start": window[0], "end": window[-1], "frame_ids": window} for window in windows],
        })
    return {
        "archive": archive.name,
        "figshare_file_id": release["id"],
        "bytes": archive.stat().st_size,
        "md5": observed_md5,
        "sha256": sha256_file(archive),
        "member_count": len(members),
        "member_list_sha256": hashlib.sha256(canonical_json(members)).hexdigest(),
        "split": split_for_archive(archive.name),
        "sequences": sequences,
    }


def selected_members(sequence: str, frame_ids: list[int], object_count: int) -> list[str]:
    suffixes = sorted(required_suffixes(object_count))
    return [f"{sequence}/{frame:04d}_{suffix}" for frame in frame_ids for suffix in suffixes]


def extract_selected(unrar: str, archive: Path, members: list[str], destination: Path, list_path: Path) -> None:
    if destination.exists() or list_path.exists():
        raise FileExistsError(destination if destination.exists() else list_path)
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(members) + "\n", encoding="utf-8")
    destination.mkdir(parents=True)
    subprocess.run([unrar, "x", "-idq", "-o-", str(archive), f"@{list_path}", f"{destination}/"], check=True)
    missing = [member for member in members if not (destination / member).is_file()]
    if missing:
        raise SourceError("MISSING_CORE_MEMBER", f"extraction missed {len(missing)} selected members")


def member_receipts(root: Path, members: list[str]) -> list[dict[str, Any]]:
    return [{"member": member, "bytes": (root / member).stat().st_size, "sha256": sha256_file(root / member)} for member in members]
