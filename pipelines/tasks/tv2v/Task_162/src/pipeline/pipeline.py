"""Generate aligned clean/compressed 60-frame videos from REDS sharp sequences."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from core.base import TaskSample, validate_sample, write_sample
from .config import (CRF_STRATA, FPS, FRAME_COUNT, PIPELINE_NAME, PIPELINE_VERSION,
                     PROMPT, RAW_SOURCES, SOURCE_FRAME_COUNT, TASK_ID, TASK_NAME,
                     WINDOW_STRIDE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(archive: zipfile.ZipFile, split: str) -> list[tuple[str, tuple[str, ...]]]:
    root = f"{split}/{split}_sharp"
    groups: dict[str, list[str]] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename.replace("\\", "/"))
        if path.suffix.lower() != ".png" or not path.as_posix().startswith(root + "/"):
            continue
        sequence = path.parent.name
        groups.setdefault(sequence, []).append(info.filename)
    sequences = []
    for sequence, members in groups.items():
        ordered = tuple(sorted(members, key=lambda name: PurePosixPath(name).name.encode("utf-8")))
        if len(ordered) != SOURCE_FRAME_COUNT:
            raise ValueError(f"expected {SOURCE_FRAME_COUNT} REDS frames for {split}/{sequence}")
        sequences.append((sequence, ordered))
    expected = int(RAW_SOURCES[split]["sequence_count"])
    if len(sequences) != expected:
        raise ValueError(f"expected {expected} REDS {split} sequences, found {len(sequences)}")
    return sorted(sequences, key=lambda item: item[0].encode("utf-8"))


def candidates(archives: dict[str, zipfile.ZipFile]) -> list[tuple[str, str, int, tuple[str, ...]]]:
    result = []
    for split in ("val", "train"):
        for sequence, members in inventory(archives[split], split):
            for start in range(0, SOURCE_FRAME_COUNT - FRAME_COUNT + 1, WINDOW_STRIDE):
                result.append((split, sequence, start, members[start:start + FRAME_COUNT]))
    return result


def _encode(frame_pattern: Path, output: Path, crf: int) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(FPS),
        "-i", str(frame_pattern), "-frames:v", str(FRAME_COUNT), "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "1",
        "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0",
        "-movflags", "+faststart", "-video_track_timescale", "90000", "-map_metadata", "-1",
        str(output),
    ]
    subprocess.run(command, check=True)


def _candidate_ordinals(count: int, ordinals: list[int] | None, num_samples: int | None) -> list[int]:
    chosen = ordinals if ordinals is not None else list(range(min(count, num_samples if num_samples is not None else count)))
    if len(chosen) != len(set(chosen)) or any(value < 0 or value >= count for value in chosen):
        raise ValueError("candidate ordinals must be unique and in range")
    return chosen


def generate(raw_zips: dict[str, Path], output_root: Path, commit: str, num_samples: int | None = None, ordinals: list[int] | None = None, inventory_json: Path | None = None, verify_raw_sha: bool = True) -> dict[str, Any]:
    if set(raw_zips) != set(RAW_SOURCES):
        raise ValueError("exactly REDS val and train sharp archives are required")
    for split, path in raw_zips.items():
        source = RAW_SOURCES[split]
        if path.stat().st_size != source["bytes"]:
            raise ValueError(f"Raw {split} archive byte count mismatch")
        if verify_raw_sha and sha256_file(path) != source["sha256"]:
            raise ValueError(f"Raw {split} archive SHA-256 mismatch")
    written = skipped = 0
    with zipfile.ZipFile(raw_zips["val"]) as val_archive, zipfile.ZipFile(raw_zips["train"]) as train_archive:
        archives = {"val": val_archive, "train": train_archive}
        source_candidates = candidates(archives)
        logical = [{"ordinal": index, "split": split, "sequence": sequence, "window_start": start, "members": list(members)} for index, (split, sequence, start, members) in enumerate(source_candidates)]
        inventory_sha = hashlib.sha256(json.dumps(logical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if inventory_json:
            inventory_json.parent.mkdir(parents=True, exist_ok=True)
            inventory_json.write_text(json.dumps({"schema_version": "1.1", "raw_sources": RAW_SOURCES, "candidate_count": len(source_candidates), "logical_inventory_sha256": inventory_sha, "candidates": logical}, indent=2) + "\n")
        selected = _candidate_ordinals(len(source_candidates), ordinals, num_samples)
        for ordinal in selected:
            split, sequence, window_start, members = source_candidates[ordinal]
            crf = CRF_STRATA[ordinal % len(CRF_STRATA)]
            sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            with tempfile.TemporaryDirectory(prefix="task162-") as temporary_name:
                temporary = Path(temporary_name)
                for frame_index, member in enumerate(members, 1):
                    extracted = temporary / f"source-{frame_index}.png"
                    with archives[split].open(member) as source, extracted.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(extracted), str(temporary / f"frame-{frame_index}.png")], check=True)
                _encode(temporary / "frame-%d.png", temporary / "target_video.mp4", 0)
                _encode(temporary / "frame-%d.png", temporary / "input_video.mp4", crf)
                sample = TaskSample(
                    sample_id=sample_id, input_video=temporary / "input_video.mp4", target_video=temporary / "target_video.mp4", prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={"dataset": "REDS sharp", "split": "validation" if split == "val" else "train", "sample_id": f"{split}/{sequence}/window-{window_start:03d}-{window_start + FRAME_COUNT - 1:03d}", "uri": str(RAW_SOURCES[split]["uri"])},
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    optional={"sequence": sequence, "window_start": window_start, "window_end": window_start + FRAME_COUNT, "degradation_codec": "libx264", "degradation_crf": crf},
                )
                status, destination = write_sample(sample, output_root)
                validate_sample(destination, commit)
                if status == "written": written += 1
                else: skipped += 1
    return {"candidate_count": len(source_candidates), "inventory_sha256": inventory_sha, "selected_count": len(selected), "written": written, "skipped": skipped}
