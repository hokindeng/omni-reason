"""Canonical sample generation and fail-closed resume behavior."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from core.base import FULL_COMMIT, compute_sample_fingerprint, validate_sample_directory

from .config import (
    FPS,
    HEIGHT,
    NUM_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_URI,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .render import encode_video, timeline
from .selection import load_selection
from .source import replay_states, sha256_file


def sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _write_sample(root: Path, record: dict[str, Any], commit: str, selection_sha256: str, prompt: str) -> None:
    target = record["target"]
    reference = record["reference"]
    _, target_states = replay_states(target)
    target_presented = target_states[0]
    _, reference_states = replay_states(reference)
    orientation = str(target["orientation"])
    reference_orientation = str(reference["orientation"])
    encode_video(timeline([target_presented], orientation), root / "input_video.mp4")
    encode_video(timeline(target_states, orientation), root / "target_video.mp4")
    reference_path = root / "reference" / "reference_video.mp4"
    encode_video(timeline(reference_states, reference_orientation), reference_path)
    (root / "prompt.txt").write_text(prompt, encoding="utf-8")
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": root.name,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": "Lichess Puzzle Database 2026-08-02",
            "split": str(record["split"]),
            "sample_id": str(target["puzzle_id"]),
            "uri": RAW_URI,
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": NUM_FRAMES},
            "target": {"file": "target_video.mp4", "width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": NUM_FRAMES},
        },
        "reference": {
            "directory": "reference",
            "assets": [{
                "path": "reference/reference_video.mp4",
                "mime_type": "video/mp4",
                "bytes": reference_path.stat().st_size,
                "sha256": sha256_file(reference_path),
                "properties": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "num_frames": NUM_FRAMES},
            }],
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "selection_sha256": selection_sha256,
            "full_ordinal": int(record["ordinal"]),
            "tactical_motif": str(record["motif"]),
            "target_puzzle_id": str(target["puzzle_id"]),
            "reference_puzzle_id": str(reference["puzzle_id"]),
            "target_presented_fen": str(target["presented_fen"]),
            "reference_presented_fen": str(reference["presented_fen"]),
            "target_solution_uci": list(target["moves"])[1:],
            "reference_solution_uci": list(reference["moves"])[1:],
            "target_rating": int(target["rating"]),
            "reference_rating": int(reference["rating"]),
            "rating_gap": int(record["rating_gap"]),
            "solution_ply_gap": int(record["solution_ply_gap"]),
            "board_orientation": orientation,
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    (root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    validate_sample_directory(root, expected_commit=commit)


def generate_one(output_root: Path, record: dict[str, Any], commit: str, selection_sha256: str, prompt: str) -> dict[str, object]:
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("commit must be a full lowercase Git SHA")
    destination = output_root / sample_id(int(record["ordinal"]))
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{destination.name}-", dir=output_root) as temp_name:
        temporary = Path(temp_name)
        build = temporary / destination.name
        build.mkdir()
        _write_sample(build, record, commit, selection_sha256, prompt)
        if destination.exists():
            validate_sample_directory(destination, expected_commit=commit)
            if _tree_hashes(destination) != _tree_hashes(build):
                raise ValueError(f"existing sample diverges; refusing overwrite: {destination.name}")
            status = "verified-existing"
        else:
            os.replace(build, destination)
            status = "created"
    return {"sample_id": destination.name, "status": status, "objects": _tree_hashes(destination)}


def generate_validation(task_root: Path, output_root: Path, selection_path: Path, commit: str) -> dict[str, object]:
    selection = load_selection(selection_path)
    prompt = (task_root / "prompt_v1.txt").read_text(encoding="utf-8")
    results = [
        generate_one(output_root, record, commit, selection["selection_sha256"], prompt)
        for record in selection["formal_validation"]
    ]
    return {"samples": len(results), "results": results}


def reconstruct_and_compare(task_root: Path, validation_root: Path, selection_path: Path, commit: str) -> list[dict[str, object]]:
    selection = load_selection(selection_path)
    prompt = (task_root / "prompt_v1.txt").read_text(encoding="utf-8")
    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="task452-reconstruct-") as name:
        reconstruction = Path(name)
        for record in selection["formal_validation"]:
            result = generate_one(reconstruction, record, commit, selection["selection_sha256"], prompt)
            sid = str(result["sample_id"])
            actual = validation_root / sid
            validate_sample_directory(actual, expected_commit=commit)
            exact = _tree_hashes(actual) == _tree_hashes(reconstruction / sid)
            if not exact:
                raise ValueError(f"byte reconstruction failed: {sid}")
            objects = [
                {"path": relative, "bytes": (actual / relative).stat().st_size, "sha256": digest}
                for relative, digest in _tree_hashes(actual).items()
            ]
            results.append({"sample_id": sid, "byte_reconstruction": "PASS", "objects": objects})
    return results
