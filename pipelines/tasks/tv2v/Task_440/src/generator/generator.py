"""Atomic four-file packaging, reconstruction, and resume validation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Sequence

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from . import config
from .render import encode_frames, frames_sha256, render_pair, verify_decoded
from .simulation import trajectory, trajectory_digest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected(
    index: int, commit: str
) -> tuple[config.Candidate, tuple, tuple, dict[str, object]]:
    candidate = config.candidate(index)
    truth = trajectory(candidate)
    input_frames, target_frames = render_pair(truth, candidate)
    optional = candidate.optional()
    optional.update(
        {
            "authoritative_state": "analytical-displacement-field-plus-finite-difference-green-strain",
            "trajectory_sha256": trajectory_digest(truth),
            "frame_truth": [frame.summary() for frame in truth],
            "render_trace": {
                "input_raw_frames_sha256": frames_sha256(input_frames),
                "target_raw_frames_sha256": frames_sha256(target_frames),
            },
        }
    )
    metadata: OrderedDict[str, object] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", config.sample_id(index)),
            (
                "task",
                OrderedDict(
                    [
                        ("id", config.TASK_ID),
                        ("name", config.TASK_NAME),
                        ("modality", "v2v"),
                    ]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", f"{config.TASK_NAME}_procedural"),
                        ("split", "generated"),
                        ("sample_id", candidate.candidate_id),
                        (
                            "uri",
                            f"generator://{config.TASK_ID}/{candidate.candidate_id}",
                        ),
                    ]
                ),
            ),
            (
                "media",
                OrderedDict(
                    [
                        (
                            "input",
                            OrderedDict(
                                [
                                    ("file", "input_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", config.NUM_FRAMES),
                                ]
                            ),
                        ),
                        (
                            "target",
                            OrderedDict(
                                [
                                    ("file", "target_video.mp4"),
                                    ("width", config.WIDTH),
                                    ("height", config.HEIGHT),
                                    ("fps", float(config.FPS)),
                                    ("num_frames", config.NUM_FRAMES),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", optional),
            ("identity", OrderedDict([("sample_fingerprint", "")])),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)  # type: ignore[index]
    return candidate, input_frames, target_frames, metadata


def validate_sample(
    root: Path, *, index: int, commit: str, deep_media: bool = False
) -> dict[str, object]:
    if (
        not root.is_dir()
        or {item.name for item in root.iterdir()} != config.CANONICAL_FILES
    ):
        raise ValueError(f"{root}: expected exactly the canonical four files")
    if any(
        (not (root / name).is_file())
        or (root / name).is_symlink()
        or (root / name).stat().st_size == 0
        for name in config.CANONICAL_FILES
    ):
        raise ValueError("canonical files must be non-empty regular files")
    if (root / "prompt.txt").read_bytes() != (config.PROMPT + "\n").encode("utf-8"):
        raise ValueError("prompt bytes drifted")
    candidate, input_frames, target_frames, reconstructed = expected(index, commit)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata, sample_id=config.sample_id(index), expected_commit=commit
    )
    if metadata != reconstructed:
        raise ValueError("metadata differs from reconstructed authoritative truth")
    media: dict[str, object] = {"deep_checked": False}
    if deep_media:
        media = {
            "deep_checked": True,
            "input": verify_decoded(root / "input_video.mp4", input_frames),
            "target": verify_decoded(root / "target_video.mp4", target_frames),
        }
    return {
        "sample_id": config.sample_id(index),
        "candidate_id": candidate.candidate_id,
        "seed": candidate.seed,
        "material": candidate.material,
        "load_type": candidate.load_type,
        "intensity": candidate.intensity,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "payload_bytes": sum(
            (root / name).stat().st_size for name in config.CANONICAL_FILES
        ),
        "file_sha256": {
            name: sha256_file(root / name) for name in sorted(config.CANONICAL_FILES)
        },
        "media": media,
    }


def build_sample(
    output_root: Path, *, index: int, commit: str, deep_media: bool = False
) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / config.sample_id(index)
    if final.exists():
        result = validate_sample(
            final, index=index, commit=commit, deep_media=deep_media
        )
        result["status"] = "skipped-valid-existing"
        return result
    _candidate, input_frames, target_frames, metadata = expected(index, commit)
    with tempfile.TemporaryDirectory(
        prefix=f".{final.name}.", dir=output_root
    ) as temporary_text:
        temporary = Path(temporary_text) / final.name
        temporary.mkdir()
        encode_frames(input_frames, temporary / "input_video.mp4")
        encode_frames(target_frames, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_bytes((config.PROMPT + "\n").encode("utf-8"))
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_sample(temporary, index=index, commit=commit, deep_media=deep_media)
        os.rename(temporary, final)
    result = validate_sample(final, index=index, commit=commit, deep_media=deep_media)
    result["status"] = "generated"
    return result


def generate_dataset(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    indices: Sequence[int],
    commit: str | None = None,
    deep_media: bool = False,
) -> dict[str, object]:
    if not indices or list(indices) != sorted(set(indices)):
        raise ValueError("candidate indices must be non-empty, unique, and ascending")
    for index in indices:
        config.candidate(index)
    producing_commit = commit or resolve_clean_commit(repository_root)
    results = [
        build_sample(
            Path(output_root),
            index=index,
            commit=producing_commit,
            deep_media=deep_media,
        )
        for index in indices
    ]
    return {
        "schema": "task440-generation-result/1",
        "status": "PASS",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "pipeline_version": config.PIPELINE_VERSION,
        "producing_commit": producing_commit,
        "candidate_indices": list(indices),
        "sample_count": len(results),
        "payload_object_count": len(results) * 4,
        "payload_bytes": sum(int(item["payload_bytes"]) for item in results),
        "materials": dict(
            sorted(Counter(str(item["material"]) for item in results).items())
        ),
        "load_types": dict(
            sorted(Counter(str(item["load_type"]) for item in results).items())
        ),
        "intensities": dict(
            sorted(Counter(str(item["intensity"]) for item in results).items())
        ),
        "statuses": dict(
            sorted(Counter(str(item["status"]) for item in results).items())
        ),
        "samples": results,
    }


def write_report(path: Path, report: dict[str, object]) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise ValueError(f"refusing to overwrite different report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
