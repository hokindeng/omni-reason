from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from core.base import validate_sample_directory

from .config import FRAME_COUNT, PROMPT, REFERENCE_PATH
from .media import colorize_disparity, encode_video, load_rgb
from .metadata import build_metadata


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _timestamps(path: Path) -> list[int]:
    values = [int(line) for line in path.read_text().splitlines() if line.strip()]
    if not values or any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError(f"invalid timestamp stream: {path}")
    return values


def _raw_identity_for_metadata(verification: dict[str, Any]) -> dict[str, Any]:
    assets: dict[str, Any] = {}
    for key, row in verification["assets"].items():
        local = row["local"]
        assets[key] = {
            "source_url": row["source"]["url"],
            "bytes": local["bytes"],
            "sha256": local["sha256"],
        }
    return {
        "raw_verification_sha256": verification["raw_verification_sha256"],
        "assets": assets,
    }


def _validate_existing(
    sample_root: Path,
    pipeline_commit: str,
    candidate: dict[str, Any],
    source_uri: str,
    adapter_contract_sha256: str,
) -> dict[str, Any]:
    validation = validate_sample_directory(
        sample_root,
        expected_commit=pipeline_commit,
    )
    prompt = (sample_root / "prompt.txt").read_text(encoding="utf-8")
    if prompt != PROMPT + "\n":
        raise ValueError(f"existing prompt drift: {sample_root}")
    metadata = _load_json(sample_root / "metadata.json")
    observed = {
        "source_uri": metadata["source"]["uri"],
        "source_sample_id": metadata["source"]["sample_id"],
        "adapter_contract_sha256": metadata["optional"][
            "adapter_contract_sha256"
        ],
    }
    expected = {
        "source_uri": source_uri,
        "source_sample_id": candidate["source_sample_id"],
        "adapter_contract_sha256": adapter_contract_sha256,
    }
    if observed != expected:
        raise ValueError(f"existing logical source identity drift: {sample_root}")
    return {**validation, "status": "resumed-existing"}


def generate_candidate(
    *,
    candidate: dict[str, Any],
    raw_root: Path,
    output_root: Path,
    source_uri: str,
    pipeline_commit: str,
    adapter_contract_sha256: str,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(pipeline_commit):
        raise ValueError("pipeline_commit must be a full lowercase 40-character SHA")
    if not source_uri.startswith("s3://"):
        raise ValueError("formal source_uri must use s3://")

    sample_id = candidate["sample_id"]
    sample_root = output_root / sample_id
    if sample_root.exists():
        return _validate_existing(
            sample_root,
            pipeline_commit,
            candidate,
            source_uri,
            adapter_contract_sha256,
        )

    sequence = candidate["sequence"]
    sequence_root = raw_root / "dsec" / "train" / sequence
    extracted = sequence_root / "extracted"
    verification = _load_json(sequence_root / "raw-verification.json")
    if verification["sequence"] != sequence:
        raise ValueError(f"Raw verification sequence mismatch: {sequence}")

    disparity_names = sorted(path.name for path in (extracted / "disparity").glob("*.png"))
    start = candidate["start_disparity_ordinal"]
    stop = candidate["stop_disparity_ordinal_exclusive"]
    frame_names = disparity_names[start:stop]
    if len(frame_names) != FRAME_COUNT:
        raise ValueError(f"candidate does not resolve to {FRAME_COUNT} disparity frames")
    for name in frame_names:
        for kind in ("left", "right", "disparity"):
            path = extracted / kind / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"missing synchronized Raw frame: {path}")

    timestamp_path = (
        sequence_root / "archives" / f"{sequence}_disparity_timestamps.txt"
    )
    timestamp_values = _timestamps(timestamp_path)[start:stop]
    if len(timestamp_values) != FRAME_COUNT:
        raise ValueError("candidate timestamp count mismatch")
    if timestamp_values[0] != candidate["timestamp_start_us"]:
        raise ValueError("candidate start timestamp drift")
    if timestamp_values[-1] != candidate["timestamp_end_us"]:
        raise ValueError("candidate end timestamp drift")

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=".task394-partial-", dir=output_root)
    )
    temporary = temporary_parent / sample_id
    temporary.mkdir()
    try:
        (temporary / "reference").mkdir()
        input_count = encode_video(
            temporary / "input_video.mp4",
            (load_rgb(extracted / "left" / name) for name in frame_names),
        )
        reference_count = encode_video(
            temporary / REFERENCE_PATH,
            (load_rgb(extracted / "right" / name) for name in frame_names),
        )
        disparity_statistics: list[dict[str, float]] = []

        def target_frames():
            for name in frame_names:
                frame, statistics = colorize_disparity(
                    extracted / "disparity" / name
                )
                disparity_statistics.append(statistics)
                yield frame

        target_count = encode_video(
            temporary / "target_video.mp4",
            target_frames(),
        )
        if {input_count, reference_count, target_count} != {FRAME_COUNT}:
            raise ValueError("encoded videos do not have the canonical frame count")
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        metadata = build_metadata(
            sample_id=sample_id,
            candidate=candidate,
            sample_root=temporary,
            source_uri=source_uri,
            pipeline_commit=pipeline_commit,
            adapter_contract_sha256=adapter_contract_sha256,
            raw_identities=_raw_identity_for_metadata(verification),
            source_frame_names=frame_names,
            source_timestamps_us=timestamp_values,
            disparity_statistics=disparity_statistics,
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample_directory(temporary, expected_commit=pipeline_commit)
        if sample_root.exists():
            raise FileExistsError(f"refusing to overwrite sample: {sample_root}")
        os.rename(temporary, sample_root)
        temporary_parent.rmdir()
        return {
            **validate_sample_directory(
                sample_root,
                expected_commit=pipeline_commit,
            ),
            "status": "generated",
        }
    except Exception:
        if temporary_parent.exists():
            failed = temporary_parent.with_name(
                temporary_parent.name.replace(".task394-partial-", ".task394-failed-")
            )
            temporary_parent.rename(failed)
        raise
