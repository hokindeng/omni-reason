"""Generate synchronized Task 376 four-file samples from canonical Raw Zarr."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.sample import TaskSample, validate_sample, write_sample

from .candidates import build_candidates, select_candidates
from .config import (
    COASTLINE_RELATIVE_PATH,
    DATASET_NAME,
    FPS,
    HEIGHT,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_STORE_URI,
    TASK,
    TIME_STEPS,
    WIDTH,
)
from .renderer import render_pair
from .zarr_reader import WeatherBenchReader

SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _validate_existing(
    destination: Path,
    *,
    candidate,
    commit: str,
    source_inventory_sha256: str,
) -> None:
    metadata = validate_sample(destination, commit, candidate.sample_id)
    if metadata["task"] != TASK:
        raise ValueError(f"existing sample has wrong Task identity: {candidate.sample_id}")
    if metadata["source"] != {
        "dataset": DATASET_NAME,
        "split": candidate.split,
        "sample_id": candidate.logical_sample_id,
        "uri": RAW_STORE_URI,
    }:
        raise ValueError(f"existing sample has wrong source identity: {candidate.sample_id}")
    optional = metadata["optional"]
    if (
        optional.get("source_group_id") != candidate.group_id
        or optional.get("start_utc") != candidate.start_utc
        or optional.get("end_utc") != candidate.end_utc
        or optional.get("timestamps_utc") != list(candidate.timestamps_utc)
        or optional.get("time_index_range_inclusive")
        != [candidate.time_index_start, candidate.time_index_end]
        or optional.get("source_inventory_sha256") != source_inventory_sha256
    ):
        raise ValueError(f"existing sample identity facts drift: {candidate.sample_id}")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"existing Prompt differs: {candidate.sample_id}")


def generate(
    *,
    raw_root: str,
    output_root: Path,
    commit: str,
    source_inventory_sha256: str,
    num_samples: int | None = None,
    ordinals: Iterable[int] | None = None,
    start_utcs: Iterable[str] | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full lowercase Git SHA")
    if not SHA256.fullmatch(source_inventory_sha256):
        raise ValueError("source inventory must be a lowercase SHA-256")
    candidates = select_candidates(
        build_candidates(),
        num_samples=num_samples,
        ordinals=ordinals,
        start_utcs=start_utcs,
    )
    processed = 0
    skipped = 0
    output_ids: list[str] = []
    pending = []
    for candidate in candidates:
        destination = output_root / candidate.sample_id
        if destination.exists():
            _validate_existing(
                destination,
                candidate=candidate,
                commit=commit,
                source_inventory_sha256=source_inventory_sha256,
            )
            skipped += 1
            output_ids.append(candidate.sample_id)
        else:
            pending.append(candidate)
    if pending:
        reader = WeatherBenchReader(raw_root)
        coastline_bytes, _ = reader.store.read_bytes(COASTLINE_RELATIVE_PATH)
        for candidate in pending:
            z500_meters, t2m_celsius, receipts = reader.read_window(candidate)
            with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}.") as name:
                temporary = Path(name)
                render_stats = render_pair(
                    z500_meters,
                    t2m_celsius,
                    candidate.timestamps_utc,
                    coastline_bytes,
                    temporary / "input_video.mp4",
                    temporary / "target_video.mp4",
                )
                optional = {
                    "source_group_id": candidate.group_id,
                    "start_utc": candidate.start_utc,
                    "end_utc": candidate.end_utc,
                    "timestamps_utc": list(candidate.timestamps_utc),
                    "time_index_range_inclusive": [
                        candidate.time_index_start,
                        candidate.time_index_end,
                    ],
                    "source_inventory_sha256": source_inventory_sha256,
                    "raw_chunk_receipts": [receipt.to_dict() for receipt in receipts],
                    **render_stats,
                }
                status, destination = write_sample(
                    TaskSample(
                        sample_id=candidate.sample_id,
                        input_video=temporary / "input_video.mp4",
                        target_video=temporary / "target_video.mp4",
                        prompt=PROMPT,
                        task=TASK,
                        source={
                            "dataset": DATASET_NAME,
                            "split": candidate.split,
                            "sample_id": candidate.logical_sample_id,
                            "uri": RAW_STORE_URI,
                        },
                        pipeline={
                            "name": PIPELINE_NAME,
                            "version": PIPELINE_VERSION,
                            "commit": commit,
                        },
                        optional=optional,
                    ),
                    output_root,
                )
            metadata = validate_sample(destination, commit, candidate.sample_id)
            for role in ("input", "target"):
                media = metadata["media"][role]
                if (
                    media["num_frames"] != TIME_STEPS
                    or media["width"] != WIDTH
                    or media["height"] != HEIGHT
                    or abs(float(media["fps"]) - FPS) > 1e-9
                ):
                    raise ValueError(f"wrong {role} media contract: {candidate.sample_id}")
            processed += status == "written"
            skipped += status == "skipped"
            output_ids.append(candidate.sample_id)
    return {
        "candidate_count": len(candidates),
        "processed": processed,
        "skipped": skipped,
        "failed": 0,
        "sample_ids": output_ids,
        "source_inventory_sha256": source_inventory_sha256,
    }
