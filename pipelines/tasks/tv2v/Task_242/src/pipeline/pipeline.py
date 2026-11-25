"""Generate Task 242 samples from a frame-audited manifest."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from core.sample import TaskSample, validate_sample, write_sample

from .config import (
    CATALOG_SHA256,
    DATASET_NAME,
    FPS,
    FRAME_MINUTES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    S3_DATA_PREFIX,
    TASK,
)
from .render import encode
from .source import load_manifest, open_vil, read_event, sha256_file


def sample_id(ordinal: int) -> str:
    return f"Task_242_radar_precipitation_nowcasting_{ordinal:09d}"


def generate(
    manifest_path: Path,
    output_root: Path,
    commit: str,
    *,
    data_root: Path | None = None,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> dict[str, Any]:
    records = load_manifest(manifest_path)
    manifest_sha256 = sha256_file(manifest_path)
    if num_samples is not None:
        records = records[:num_samples]
    if ordinals is not None:
        wanted = set(ordinals)
        if len(wanted) != len(ordinals) or any(value < 0 for value in ordinals):
            raise ValueError("--ordinals must contain unique non-negative integers")
        by_ordinal = {row["ordinal"]: row for row in records}
        missing = wanted - set(by_ordinal)
        if missing:
            raise ValueError(f"unknown ordinals: {sorted(missing)}")
        records = [by_ordinal[value] for value in ordinals]

    processed = 0
    skipped = 0
    output_ids: list[str] = []
    by_file: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_file.setdefault(record["file_name"], []).append(record)
    for file_name in sorted(by_file):
        with open_vil(file_name, data_root) as handle:
            cached_event_id: str | None = None
            event = None
            file_records = sorted(
                by_file[file_name],
                key=lambda row: (row["file_index"], row["window_index"]),
            )
            for record in file_records:
                identifier = sample_id(record["ordinal"])
                if record["event_id"] != cached_event_id:
                    event = read_event(handle, record)
                    cached_event_id = record["event_id"]
                assert event is not None
                input_indices = record["input_frame_indices"]
                target_indices = record["target_frame_indices"]
                input_values = event[:, :, input_indices]
                target_values = event[:, :, target_indices]
                if (
                    int(input_values.max()) != record["input_max"]
                    or int(target_values.max()) != record["target_max"]
                ):
                    raise ValueError(f"manifest/source echo audit mismatch: {identifier}")
                source = {
                    "dataset": DATASET_NAME,
                    "split": record["split"],
                    "sample_id": f"{record['event_id']}:window-{record['window_index']}",
                    "uri": f"{S3_DATA_PREFIX}/{record['file_name']}",
                }
                optional = {
                    "sevir_event_id": record["event_id"],
                    "window_index": record["window_index"],
                    "file_index": record["file_index"],
                    "time_utc": record["time_utc"],
                    "input_frame_indices": input_indices,
                    "target_frame_indices": target_indices,
                    "input_minute_offsets": [
                        record["minute_offsets"][index] for index in input_indices
                    ],
                    "target_minute_offsets": [
                        record["minute_offsets"][index] for index in target_indices
                    ],
                    "physical_frame_cadence_minutes": FRAME_MINUTES,
                    "review_fps": FPS,
                    "catalog_event_min_encoded_vil": record["catalog_data_min"],
                    "catalog_event_max_encoded_vil": record["catalog_data_max"],
                    "input_max_encoded_vil": record["input_max"],
                    "target_max_encoded_vil": record["target_max"],
                    "input_echo_pixel_count": record["input_echo_pixels"],
                    "target_echo_pixel_count": record["target_echo_pixels"],
                    "event_type": record["event_type"],
                    "episode_id": record["episode_id"],
                    "ncei_event_id": record["ncei_event_id"],
                    "geospatial_bounds": record["bounds"],
                    "catalog_sha256": CATALOG_SHA256,
                    "clean_manifest_sha256": manifest_sha256,
                }
                with tempfile.TemporaryDirectory(prefix=f"{identifier}.") as name:
                    temporary = Path(name)
                    encode(input_values, temporary / "input_video.mp4")
                    encode(target_values, temporary / "target_video.mp4")
                    status, destination = write_sample(
                        TaskSample(
                            sample_id=identifier,
                            input_video=temporary / "input_video.mp4",
                            target_video=temporary / "target_video.mp4",
                            prompt=PROMPT,
                            task=TASK,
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
                metadata = validate_sample(destination, commit, identifier)
                if metadata["media"]["input"]["num_frames"] != len(input_indices):
                    raise ValueError("encoded Input frame count mismatch")
                if metadata["media"]["target"]["num_frames"] != len(target_indices):
                    raise ValueError("encoded Target frame count mismatch")
                processed += status == "written"
                skipped += status == "skipped"
                output_ids.append(identifier)
    return {
        "candidate_count": len(records),
        "processed": processed,
        "skipped": skipped,
        "failed": 0,
        "sample_ids": sorted(output_ids),
    }
