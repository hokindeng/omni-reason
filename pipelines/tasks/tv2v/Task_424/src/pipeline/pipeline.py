"""Package exact RVSD snowy/clean image sequences as aligned V2V samples."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from core.base import TaskSample, canonical_fingerprint, validate_sample, write_sample

from .config import (
    DATASET_NAME,
    ENCODE_CRF,
    ENCODE_PRESET,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT,
    RAW_PREFIX,
    RAW_TRAIN_VERSION_ID,
    TASK_ID,
    TASK_NAME,
    UPSTREAM_TRAIN_BYTES,
    UPSTREAM_TRAIN_SHA256,
)
from .inventory import (
    Candidate,
    canonical_inventory,
    inventory,
    inventory_digest,
    select_candidate_ordinals,
)


def _natural_key(value: str) -> tuple[object, ...]:
    import re

    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", value)
    )


def _frames(release_root: Path, candidate: Candidate, role: str) -> tuple[Path, ...]:
    paths = tuple(
        sorted(
            (
                path
                for path in (release_root / candidate.split / role / candidate.sequence_id).iterdir()
                if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}
            ),
            key=lambda path: _natural_key(path.name),
        )
    )
    if len(paths) != candidate.frame_count:
        raise ValueError(f"source drift for {candidate.source_id}/{role}")
    return paths


def _concat_line(path: Path) -> str:
    return "file '" + str(path.resolve()).replace("'", "'\\''") + "'\n"


def _encode(frames: tuple[Path, ...], output: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", encoding="utf-8") as manifest:
        manifest.write("ffconcat version 1.0\n")
        for frame in frames:
            manifest.write(_concat_line(frame))
            manifest.write(f"duration {1 / PRESENTATION_FPS:.12f}\n")
        manifest.write(_concat_line(frames[-1]))
        manifest.flush()
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                manifest.name,
                "-frames:v",
                str(len(frames)),
                "-an",
                "-vf",
                f"fps={PRESENTATION_FPS},format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                ENCODE_PRESET,
                "-crf",
                str(ENCODE_CRF),
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-g",
                str(len(frames)),
                "-keyint_min",
                str(len(frames)),
                "-sc_threshold",
                "0",
                "-movflags",
                "+faststart",
                "-video_track_timescale",
                "90000",
                "-map_metadata",
                "-1",
                str(output),
            ],
            check=True,
        )


def generate(
    source_root: Path,
    output_root: Path,
    commit: str,
    generation_scope: str,
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    inventory_json: Path | None = None,
) -> dict[str, Any]:
    source_inventory, candidates = inventory(source_root)
    release_root = Path(str(source_inventory["release_root"]))
    source_inventory_sha256 = inventory_digest(source_inventory)
    selected = select_candidate_ordinals(
        len(candidates), generation_scope, ordinals, num_samples
    )
    if inventory_json is not None:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(canonical_inventory(source_inventory), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )

    written = 0
    skipped = 0
    sample_ids: list[str] = []
    for ordinal in selected:
        candidate = candidates[ordinal]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal + 1:09d}"
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": DATASET_NAME,
            "split": candidate.split,
            "sample_id": candidate.source_id,
            "uri": f"{RAW_PREFIX}/{candidate.split}.zip",
        }
        optional = {
            "sequence_id": candidate.sequence_id,
            "first_source_frame": candidate.first_frame,
            "last_source_frame": candidate.last_frame,
            "source_frame_count": candidate.frame_count,
            "snowy_sequence_sha256": candidate.snowy_sequence_sha256,
            "clean_sequence_sha256": candidate.clean_sequence_sha256,
            "raw_archive_bytes": UPSTREAM_TRAIN_BYTES,
            "raw_archive_sha256": UPSTREAM_TRAIN_SHA256,
            "raw_archive_version_id": RAW_TRAIN_VERSION_ID,
            "source_inventory_sha256": source_inventory_sha256,
        }
        destination = output_root / sample_id
        if destination.exists():
            metadata = validate_sample(destination, commit)
            expected_fingerprint = canonical_fingerprint(task, source, optional)
            if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
                raise ValueError(f"existing sample identity collision: {sample_id}")
            if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
                raise ValueError(f"existing Prompt collision: {sample_id}")
            skipped += 1
            sample_ids.append(sample_id)
            continue
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}.") as temporary:
            temporary_root = Path(temporary)
            input_video = temporary_root / "input_video.mp4"
            target_video = temporary_root / "target_video.mp4"
            _encode(_frames(release_root, candidate, "snow"), input_video)
            _encode(_frames(release_root, candidate, "clean"), target_video)
            status, _ = write_sample(
                TaskSample(
                    sample_id=sample_id,
                    input_video=input_video,
                    target_video=target_video,
                    prompt=PROMPT,
                    task=task,
                    source=source,
                    pipeline={
                        "name": PIPELINE_NAME,
                        "version": PIPELINE_VERSION,
                        "commit": commit,
                    },
                    optional=optional,
                ),
                output_root,
            )
            written += status == "written"
            skipped += status == "skipped"
            sample_ids.append(sample_id)
    return {
        "schema": "task424-generation-summary/1",
        "generation_scope": generation_scope,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "excluded_count": source_inventory["excluded_count"],
        "written": written,
        "skipped": skipped,
        "sample_ids": sample_ids,
    }
