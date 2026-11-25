"""Generate deterministic aligned TTC-risk visualization samples from AV2 Raw logs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from core.base import compute_sample_fingerprint, validate_metadata
from .config import (
    FPS,
    FRAME_COUNT,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
)
from .render import RenderFacts, render_frame
from .risk import build_risk_lookup
from .source import (
    Candidate,
    candidate_inventory,
    load_log,
    pair_camera_timestamps,
    select_candidates,
    validate_local_raw,
)
from .video import encode_video, probe_video


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_sample(
    path: Path, commit: str, expected_sample_id: str | None = None
) -> dict[str, object]:
    names = {item.name for item in path.iterdir() if item.is_file()}
    if names != EXPECTED_FILES or any(
        (path / name).stat().st_size == 0 for name in EXPECTED_FILES
    ):
        raise ValueError(
            f"{path.name} does not contain exactly four non-empty canonical files"
        )
    if (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"{path.name} Prompt differs from the frozen Prompt")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or path.name,
        expected_commit=commit,
        require_1_2=True,
    )
    for role in ("input", "target"):
        observed = probe_video(path / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{path.name} {role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{path.name} {role} fps mismatch")
    if _sha256(path / "input_video.mp4") == _sha256(path / "target_video.mp4"):
        raise ValueError(f"{path.name} Target is byte-identical to Input")
    return metadata


def _build_metadata(
    candidate: Candidate,
    commit: str,
    annotation_timestamps: list[int],
    camera_timestamps: list[int],
    facts: list[RenderFacts],
) -> dict[str, object]:
    total_counts = {
        level: sum(frame.risk_counts[level] for frame in facts)
        for level in ("HIGH", "MEDIUM", "LOW", "NONE")
    }
    finite_ttc = [
        frame.minimum_ttc_seconds
        for frame in facts
        if frame.minimum_ttc_seconds is not None
    ]
    optional = {
        "window_index": candidate.window_index,
        "annotation_start_timestamp_ns": annotation_timestamps[0],
        "annotation_end_timestamp_ns": annotation_timestamps[-1],
        "camera_start_timestamp_ns": camera_timestamps[0],
        "camera_end_timestamp_ns": camera_timestamps[-1],
        "maximum_pair_offset_ms": round(
            max(
                abs(first - second)
                for first, second in zip(annotation_timestamps, camera_timestamps)
            )
            / 1e6,
            6,
        ),
        "rendered_actor_frame_count": sum(
            frame.rendered_actor_count for frame in facts
        ),
        "risk_actor_frame_counts": total_counts,
        "minimum_ttc_seconds": round(min(finite_ttc), 3) if finite_ttc else None,
    }
    metadata: dict[str, object] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": f"{candidate.log_id}:window-{candidate.window_index}",
            "uri": f"{RAW_PREFIX}av2/sensor/{candidate.split}/{candidate.log_id}/",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": OUTPUT_WIDTH,
                "height": OUTPUT_HEIGHT,
                "fps": FPS,
                "num_frames": FRAME_COUNT,
            },
            "target": {
                "file": "target_video.mp4",
                "width": OUTPUT_WIDTH,
                "height": OUTPUT_HEIGHT,
                "fps": FPS,
                "num_frames": FRAME_COUNT,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def _generate_candidate(
    candidate: Candidate, raw_root: Path, output_root: Path, commit: str
) -> str:
    destination = output_root / candidate.sample_id
    if destination.exists():
        _validate_sample(destination, commit)
        return "skipped"

    log = load_log(raw_root, candidate.split, candidate.log_id)
    start = candidate.window_index * FRAME_COUNT
    annotation_timestamps = log.annotation_timestamps[start : start + FRAME_COUNT]
    if len(annotation_timestamps) != FRAME_COUNT:
        raise ValueError(
            f"{candidate.split}/{candidate.log_id} lacks complete window {candidate.window_index}"
        )
    camera_timestamps = pair_camera_timestamps(
        annotation_timestamps, sorted(log.camera_images)
    )
    rows_by_timestamp: dict[int, list[dict[str, object]]] = {}
    for row in log.annotations:
        rows_by_timestamp.setdefault(int(row["timestamp_ns"]), []).append(row)
    risks = build_risk_lookup(log.annotations, log.poses)

    input_frames: list[Image.Image] = []
    target_frames: list[Image.Image] = []
    facts: list[RenderFacts] = []
    for annotation_timestamp, camera_timestamp in zip(
        annotation_timestamps, camera_timestamps
    ):
        with Image.open(log.camera_images[camera_timestamp]) as source:
            input_frame = source.convert("RGB").resize(
                (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS
            )
        target_frame, frame_facts = render_frame(
            input_frame,
            rows_by_timestamp[annotation_timestamp],
            log.poses[annotation_timestamp],
            log.poses[camera_timestamp],
            log.camera,
            risks,
        )
        input_frames.append(input_frame)
        target_frames.append(target_frame)
        facts.append(frame_facts)

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root)
    )
    try:
        encode_video(input_frames, temporary / "input_video.mp4")
        encode_video(target_frames, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = _build_metadata(
            candidate, commit, annotation_timestamps, camera_timestamps, facts
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _validate_sample(temporary, commit, candidate.sample_id)
        try:
            os.rename(temporary, destination)
        except FileExistsError as error:
            raise ValueError(
                f"refusing to overwrite concurrently-created {destination}"
            ) from error
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return "generated"


def generate(
    *,
    raw_root: Path,
    output_root: Path,
    commit: str,
    inventory_path: Path | None,
    summary_path: Path | None,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    verify_raw: bool = True,
) -> dict[str, object]:
    raw_audit = None
    if verify_raw:
        if inventory_path is None or summary_path is None:
            raise ValueError("formal generation requires Raw inventory and summary")
        raw_audit = validate_local_raw(raw_root, inventory_path, summary_path)
    candidates = candidate_inventory(raw_root, summary_path, require_full=verify_raw)
    selected = select_candidates(candidates, num_samples, ordinals)
    counts = {"generated": 0, "skipped": 0}
    for candidate in selected:
        outcome = _generate_candidate(candidate, raw_root, output_root, commit)
        counts[outcome] += 1
    return {
        "schema": "task438-generation-result/1",
        "pipeline_commit": commit,
        "candidate_count": len(candidates),
        "selected_ordinals": [candidate.ordinal for candidate in selected],
        **counts,
        "raw_audit": raw_audit,
    }
