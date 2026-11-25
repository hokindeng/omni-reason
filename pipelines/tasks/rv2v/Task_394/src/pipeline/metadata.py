from __future__ import annotations

from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    ADAPTER_ID,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_PATH,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
)
from .media import file_identity, probe_video


def build_metadata(
    *,
    sample_id: str,
    candidate: dict[str, Any],
    sample_root: Path,
    source_uri: str,
    pipeline_commit: str,
    adapter_contract_sha256: str,
    raw_identities: dict[str, Any],
    source_frame_names: list[str],
    source_timestamps_us: list[int],
    disparity_statistics: list[dict[str, float]],
) -> dict[str, Any]:
    if not source_uri.startswith("s3://"):
        raise ValueError("formal Pipeline source URI must use s3://")
    input_properties = probe_video(sample_root / "input_video.mp4")
    target_properties = probe_video(sample_root / "target_video.mp4")
    reference_file = sample_root / REFERENCE_PATH
    reference_properties = probe_video(reference_file)
    reference_identity = file_identity(reference_file)

    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "rv2v",
        },
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate["split"],
            "sample_id": candidate["source_sample_id"],
            "uri": source_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_properties},
            "target": {"file": "target_video.mp4", **target_properties},
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": REFERENCE_PATH,
                    "mime_type": "video/mp4",
                    **reference_identity,
                    "properties": reference_properties,
                }
            ],
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "adapter_id": ADAPTER_ID,
            "adapter_contract_sha256": adapter_contract_sha256,
            "source_id": candidate["source_id"],
            "source_sequence": candidate["sequence"],
            "source_family": candidate["family"],
            "start_disparity_ordinal": candidate["start_disparity_ordinal"],
            "stop_disparity_ordinal_exclusive": candidate[
                "stop_disparity_ordinal_exclusive"
            ],
            "source_frame_names": source_frame_names,
            "source_timestamps_us": source_timestamps_us,
            "raw_identities": raw_identities,
            "target_semantics": {
                "annotation": "official DSEC image-view disparity",
                "decode": "uint16 / 256 = source-resolution pixels",
                "colormap": "OpenCV COLORMAP_TURBO",
                "fixed_range_source_pixels": [0, 192],
                "invalid": "raw zero rendered black",
                "interpolation_or_hole_filling": "forbidden",
            },
            "disparity_frame_statistics": disparity_statistics,
            "prompt_sha256": __import__("hashlib").sha256(
                (PROMPT + "\n").encode("utf-8")
            ).hexdigest(),
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=pipeline_commit,
    )
    return metadata
