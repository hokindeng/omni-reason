"""Generate aligned composite-to-harmonious HYouTube video pairs."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from core.base import TaskSample, validate_sample, write_sample
from .config import (FPS, FRAME_COUNT, PIPELINE_NAME, PIPELINE_VERSION, PROMPT,
                     RAW_BYTES, RAW_SHA256, RAW_URI, RAW_VERSION_ID, SPLIT_COUNTS,
                     TASK_ID, TASK_NAME, UPSTREAM_COMMIT, UPSTREAM_URL)


@dataclass(frozen=True)
class Candidate:
    split: str
    line_index: int
    video_id: str
    object_id: str
    target_dir: str
    mask_dir: str
    input_dir: str
    frame_names: tuple[str, ...]
    target_members: tuple[str, ...]
    mask_members: tuple[str, ...]
    input_members: tuple[str, ...]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _files_by_directory(archive: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    directories: dict[str, dict[str, str]] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        normalized = PurePosixPath(info.filename.replace("\\", "/"))
        if normalized.name.startswith(".") or "__MACOSX" in normalized.parts:
            continue
        directory = normalized.parent.as_posix()
        directories.setdefault(directory, {})[normalized.stem] = info.filename
    return directories


def _find_suffix(directories: dict[str, dict[str, str]], suffix: str) -> str:
    matches = [path for path in directories if path == suffix or path.endswith("/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one archive directory ending {suffix!r}, found {matches}")
    return matches[0]


def inventory(archive: zipfile.ZipFile) -> list[Candidate]:
    directories = _files_by_directory(archive)
    result: list[Candidate] = []
    for split in ("train", "test"):
        accepted_list_names = {split + ".txt", split + "_list.txt"}
        list_members = [name for name in archive.namelist() if PurePosixPath(name).name in accepted_list_names]
        if len(list_members) != 1:
            raise ValueError(f"expected one {split}.txt, found {list_members}")
        rows = archive.read(list_members[0]).decode("utf-8").splitlines()
        if len(rows) != SPLIT_COUNTS[split]:
            raise ValueError(f"expected {SPLIT_COUNTS[split]} {split} rows, found {len(rows)}")
        for line_index, row in enumerate(rows):
            fields = row.split()
            if len(fields) != 3:
                raise ValueError(f"invalid {split} row {line_index}: {row!r}")
            target_suffix, mask_suffix, input_suffix = fields
            target_dir = _find_suffix(directories, target_suffix)
            mask_dir = _find_suffix(directories, mask_suffix)
            input_dir = _find_suffix(directories, input_suffix)
            target, mask, composite = directories[target_dir], directories[mask_dir], directories[input_dir]
            selected_stems = set(mask)
            frame_names = tuple(sorted(selected_stems, key=lambda value: value.encode("utf-8")))
            if (len(frame_names) != FRAME_COUNT or selected_stems != set(composite)
                    or not selected_stems.issubset(target)):
                raise ValueError(f"unaligned or non-20-frame source row: {split}/{line_index}")
            input_path = PurePosixPath(input_suffix)
            result.append(Candidate(
                split, line_index, input_path.parts[-2], input_path.parts[-1],
                target_dir, mask_dir, input_dir, frame_names,
                tuple(target[stem] for stem in frame_names),
                tuple(mask[stem] for stem in frame_names),
                tuple(composite[stem] for stem in frame_names),
            ))
    return result


def validate_task_sample(directory: Path, expected_commit: str) -> dict[str, Any]:
    metadata = validate_sample(directory, expected_commit)
    input_media = metadata["media"]["input"]
    target_media = metadata["media"]["target"]
    for key in ("width", "height", "fps", "num_frames"):
        if input_media[key] != target_media[key]:
            raise ValueError(f"HYouTube Input/Target {key} mismatch")
    if input_media["num_frames"] != FRAME_COUNT:
        raise ValueError(f"HYouTube samples must contain exactly {FRAME_COUNT} frames")
    if (directory / "input_video.mp4").read_bytes() == (directory / "target_video.mp4").read_bytes():
        raise ValueError("composite Input must differ from harmonious Target")
    return metadata


def _extract_frames(archive: zipfile.ZipFile, members: tuple[str, ...], destination: Path, prefix: str) -> None:
    for frame_index, member in enumerate(members, 1):
        suffix = PurePosixPath(member).suffix.lower()
        output = destination / f"{prefix}-{frame_index:03d}{suffix}"
        with archive.open(member) as source, output.open("wb") as target:
            shutil.copyfileobj(source, target)


def _encode_frames(directory: Path, prefix: str, output: Path) -> None:
    first = sorted(directory.glob(prefix + "-*"))[0]
    pattern = directory / (prefix + "-%03d" + first.suffix)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(FPS),
        "-i", str(pattern), "-frames:v", str(FRAME_COUNT), "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "0", "-pix_fmt", "yuv444p", "-threads", "1",
        "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0",
        "-movflags", "+faststart", "-video_track_timescale", "90000", "-map_metadata", "-1",
        str(output),
    ]
    subprocess.run(command, check=True)


def _selected_ordinals(count: int, ordinals: list[int] | None, num_samples: int | None) -> list[int]:
    selected = ordinals if ordinals is not None else list(range(min(count, num_samples if num_samples is not None else count)))
    if len(selected) != len(set(selected)) or any(value < 0 or value >= count for value in selected):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def generate(raw_zip: Path, output_root: Path, commit: str, num_samples: int | None = None,
             ordinals: list[int] | None = None, inventory_json: Path | None = None,
             verify_raw_sha: bool = True) -> dict[str, Any]:
    if raw_zip.stat().st_size != RAW_BYTES:
        raise ValueError("Raw HYouTube archive byte count mismatch")
    if verify_raw_sha:
        if RAW_SHA256.startswith("PENDING_") or sha256_file(raw_zip) != RAW_SHA256:
            raise ValueError("Raw HYouTube archive SHA-256 is not pinned or does not match")
    with zipfile.ZipFile(raw_zip) as archive:
        source_candidates = inventory(archive)
        logical = [
            {"ordinal": index, "split": item.split, "line_index": item.line_index,
             "video_id": item.video_id, "object_id": item.object_id,
             "frame_names": list(item.frame_names)}
            for index, item in enumerate(source_candidates)
        ]
        inventory_sha = hashlib.sha256(json.dumps(logical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if inventory_json:
            inventory_json.parent.mkdir(parents=True, exist_ok=True)
            inventory_json.write_text(json.dumps({
                "schema_version": "1.0", "source": {"uri": RAW_URI, "bytes": RAW_BYTES,
                "sha256": RAW_SHA256, "version_id": RAW_VERSION_ID, "upstream_url": UPSTREAM_URL,
                "upstream_commit": UPSTREAM_COMMIT}, "candidate_count": len(source_candidates),
                "logical_inventory_sha256": inventory_sha, "candidates": logical,
            }, indent=2) + "\n")
        written = skipped = 0
        for ordinal in _selected_ordinals(len(source_candidates), ordinals, num_samples):
            candidate = source_candidates[ordinal]
            sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            with tempfile.TemporaryDirectory(prefix="task105-") as temporary_name:
                temporary = Path(temporary_name)
                _extract_frames(archive, candidate.input_members, temporary, "input")
                _extract_frames(archive, candidate.target_members, temporary, "target")
                _encode_frames(temporary, "input", temporary / "input_video.mp4")
                _encode_frames(temporary, "target", temporary / "target_video.mp4")
                sample = TaskSample(
                    sample_id=sample_id, input_video=temporary / "input_video.mp4",
                    target_video=temporary / "target_video.mp4", prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={"dataset": "HYouTube", "split": candidate.split,
                            "sample_id": f"{candidate.video_id}/{candidate.object_id}", "uri": RAW_URI},
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    optional={"source_list_index": candidate.line_index, "video_id": candidate.video_id,
                              "object_id": candidate.object_id, "frame_names": list(candidate.frame_names)},
                )
                status, destination = write_sample(sample, output_root)
                validate_task_sample(destination, commit)
                if status == "written":
                    written += 1
                else:
                    skipped += 1
    return {"candidate_count": len(source_candidates), "inventory_sha256": inventory_sha,
            "selected_count": written + skipped, "written": written, "skipped": skipped}
