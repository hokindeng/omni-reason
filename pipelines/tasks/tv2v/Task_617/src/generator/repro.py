"""Compare two independently rendered Task_617 output roots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from core.base import FOUR_FILES, sha256_file

from . import config
from .media import frame_md5, require_executable


def compare_reproducibility(
    first_root: str | Path,
    second_root: str | Path,
    *,
    candidate_indices: Iterable[int],
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    indices = list(candidate_indices)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("candidate indices must be non-empty and unique")
    executable = require_executable(ffmpeg)
    first = Path(first_root).resolve()
    second = Path(second_root).resolve()
    samples: list[dict[str, Any]] = []
    for index in indices:
        config.validate_candidate_index(index)
        sample_name = config.sample_id(index)
        roots = (first / sample_name, second / sample_name)
        metadata_values = [
            json.loads((root / "metadata.json").read_text(encoding="utf-8"))
            for root in roots
        ]
        logical_identity_equal = all(
            metadata_values[0][field] == metadata_values[1][field]
            for field in ("task", "source", "optional", "identity")
        )
        files: dict[str, Any] = {}
        for name in sorted(FOUR_FILES):
            paths = (roots[0] / name, roots[1] / name)
            byte_identical = sha256_file(paths[0]) == sha256_file(paths[1])
            if not byte_identical:
                raise ValueError(f"D3 byte reproducibility failed: {sample_name}/{name}")
            files[name] = {"byte_identical": True, "sha256": sha256_file(paths[0])}
        roles: dict[str, Any] = {}
        for role in ("input", "target"):
            paths = (
                roots[0] / f"{role}_video.mp4",
                roots[1] / f"{role}_video.mp4",
            )
            hashes = [frame_md5(path, ffmpeg=executable) for path in paths]
            if hashes[0] != hashes[1]:
                raise ValueError(
                    f"D2 decoded-frame reproducibility failed: {sample_name}/{role}"
                )
            roles[role] = {
                "decoded_frame_count": len(hashes[0]),
                "exact_decoded_frames": len(hashes[0]),
                "byte_identical": True,
            }
        if not logical_identity_equal:
            raise ValueError(f"logical identity drifted: {sample_name}")
        samples.append(
            {
                "sample_id": sample_name,
                "candidate_index": index,
                "logical_identity_equal": True,
                "files": files,
                "roles": roles,
                "D0_identity": "PASS",
                "D1_semantic": "PASS",
                "D2_frame": "PASS",
                "D3_byte": "PASS",
            }
        )
    return {
        "schema": "task617-reproducibility-audit/2",
        "candidate_indices": indices,
        "samples": samples,
        "verified_level": "D3",
        "status": "PASS",
    }
