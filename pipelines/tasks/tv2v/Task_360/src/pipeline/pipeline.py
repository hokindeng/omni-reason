"""Task 360 four-file sample generation and validation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    FPS,
    MODALITY,
    OUTPUT_SIZE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_ARCHIVE_URI,
    SOURCE_DATASET,
    SOURCE_LICENSE,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
    UDM_OVERLAP_THRESHOLD,
)
from .media import encode_video, probe_video
from .models import Candidate
from .render import (
    load_frame,
    load_geometry_sequence,
    load_udm_sequence,
    render_target,
)

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _source_member_digest(candidate: Candidate) -> str:
    members = {
        "images": [path.name for path in candidate.image_paths],
        "labels_match_pix": [path.name for path in candidate.label_paths],
        "udm_masks": [
            path.name if path is not None else None for path in candidate.udm_paths
        ],
    }
    return hashlib.sha256(_canonical_bytes(members)).hexdigest()


def build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    raw_inventory_sha256: str,
    raw_inventory_version_id: str,
) -> dict[str, Any]:
    media = {
        "file": "input_video.mp4",
        "width": OUTPUT_SIZE,
        "height": OUTPUT_SIZE,
        "fps": FPS,
        "num_frames": len(candidate.months),
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": MODALITY},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": candidate.source_key,
            "uri": SOURCE_ARCHIVE_URI,
        },
        "media": {
            "input": dict(media),
            "target": {**media, "file": "target_video.mp4"},
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "archive": {
                "bytes": SOURCE_ARCHIVE_BYTES,
                "sha256": SOURCE_ARCHIVE_SHA256,
                "license": SOURCE_LICENSE,
                "raw_inventory_sha256": raw_inventory_sha256,
                "raw_inventory_uri": (
                    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                    "Task_360_satellite_building_lifecycle_tracking_data-pipeline/"
                    f"_SOURCE_INVENTORY.{raw_inventory_sha256}.json"
                ),
                "raw_inventory_version_id": raw_inventory_version_id,
            },
            "aoi_id": candidate.aoi_id,
            "tile": {
                "row": candidate.row,
                "col": candidate.col,
                "x0": candidate.x0,
                "y0": candidate.y0,
                "source_crop_size": 256,
                "output_size": OUTPUT_SIZE,
                "source_width": candidate.source_width,
                "source_height": candidate.source_height,
            },
            "months": list(candidate.months),
            "source_members": {
                "images": [path.name for path in candidate.image_paths],
                "labels_match_pix": [path.name for path in candidate.label_paths],
                "udm_masks": [
                    path.name if path is not None else None
                    for path in candidate.udm_paths
                ],
                "member_list_sha256": _source_member_digest(candidate),
            },
            "events": [event.metadata_record() for event in candidate.events],
            "event_counts": {
                "construction": candidate.construction_count,
                "demolition": candidate.demolition_count,
            },
            "render_policy": {
                "construction_color_rgb": [0, 255, 80],
                "demolition_color_rgb": [255, 45, 45],
                "unchanged_buildings_marked": False,
                "udm_bad_overlap_threshold": UDM_OVERLAP_THRESHOLD,
                "model_generated_labels": False,
            },
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_sample(
    sample_dir: Path,
    candidate: Candidate,
    *,
    expected_commit: str,
    raw_inventory_sha256: str,
    raw_inventory_version_id: str,
) -> dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"missing sample directory: {sample_dir}")
    observed = {path.name for path in sample_dir.iterdir()}
    if observed != FILES:
        raise ValueError(f"{sample_dir} must contain exactly {sorted(FILES)}")
    if (sample_dir / "prompt.txt").read_bytes() != PROMPT.encode():
        raise ValueError("prompt is not byte-frozen")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata, sample_id=candidate.sample_id, expected_commit=expected_commit
    )
    expected = build_metadata(
        candidate,
        commit=expected_commit,
        raw_inventory_sha256=raw_inventory_sha256,
        raw_inventory_version_id=raw_inventory_version_id,
    )
    if metadata != expected:
        raise ValueError("metadata does not match deterministic candidate record")
    input_probe = probe_video(sample_dir / "input_video.mp4")
    target_probe = probe_video(sample_dir / "target_video.mp4")
    for key in ("width", "height", "fps", "num_frames", "duration"):
        if input_probe[key] != target_probe[key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if input_probe["num_frames"] != len(candidate.months):
        raise ValueError("video frame count does not equal official month count")
    input_hash = hashlib.sha256(
        (sample_dir / "input_video.mp4").read_bytes()
    ).hexdigest()
    target_hash = hashlib.sha256(
        (sample_dir / "target_video.mp4").read_bytes()
    ).hexdigest()
    if input_hash == target_hash:
        raise ValueError("Target contains no lifecycle overlay")
    return {
        "sample_id": candidate.sample_id,
        "input_sha256": input_hash,
        "target_sha256": target_hash,
        "frame_count": input_probe["num_frames"],
        "construction_count": candidate.construction_count,
        "demolition_count": candidate.demolition_count,
        "valid": True,
    }


class Task360Pipeline:
    def __init__(
        self,
        output_root: str | Path,
        *,
        commit: str,
        raw_inventory_sha256: str,
        raw_inventory_version_id: str,
    ):
        self.output_root = Path(output_root)
        self.commit = commit
        self.raw_inventory_sha256 = raw_inventory_sha256
        self.raw_inventory_version_id = raw_inventory_version_id
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("commit must be a full lowercase 40-character SHA")
        if not SHA256.fullmatch(raw_inventory_sha256):
            raise ValueError("raw inventory identity must be lowercase SHA-256")

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.output_root / candidate.sample_id
        if destination.exists():
            result = validate_sample(
                destination,
                candidate,
                expected_commit=self.commit,
                raw_inventory_sha256=self.raw_inventory_sha256,
                raw_inventory_version_id=self.raw_inventory_version_id,
            )
            return {**result, "status": "skipped-valid-existing"}

        self.output_root.mkdir(parents=True, exist_ok=True)
        temporary = self.output_root / (
            f".{candidate.sample_id}.tmp-{uuid.uuid4().hex}"
        )
        temporary.mkdir()
        try:
            geometries = load_geometry_sequence(candidate)
            udms = load_udm_sequence(candidate)
            input_frames = []
            target_frames = []
            changed_pixels = 0
            for frame_index in range(len(candidate.months)):
                input_frame = load_frame(candidate, frame_index)
                target_frame = render_target(
                    candidate, frame_index, input_frame, geometries, udms
                )
                changed_pixels += int(
                    np.count_nonzero(
                        np.asarray(input_frame) != np.asarray(target_frame)
                    )
                )
                input_frames.append(input_frame)
                target_frames.append(target_frame)
            if changed_pixels == 0:
                raise ValueError("renderer produced no changed pixels")
            input_count = encode_video(input_frames, temporary / "input_video.mp4")
            target_count = encode_video(target_frames, temporary / "target_video.mp4")
            if input_count != target_count or input_count != len(candidate.months):
                raise ValueError("encoder frame-count mismatch")
            (temporary / "prompt.txt").write_bytes(PROMPT.encode())
            metadata = build_metadata(
                candidate,
                commit=self.commit,
                raw_inventory_sha256=self.raw_inventory_sha256,
                raw_inventory_version_id=self.raw_inventory_version_id,
            )
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            result = validate_sample(
                temporary,
                candidate,
                expected_commit=self.commit,
                raw_inventory_sha256=self.raw_inventory_sha256,
                raw_inventory_version_id=self.raw_inventory_version_id,
            )
            temporary.rename(destination)
            return {
                **result,
                "changed_channel_values_preencode": changed_pixels,
                "status": "generated",
            }
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def generate(self, candidates: Iterable[Candidate]) -> list[dict[str, Any]]:
        return [self.generate_one(candidate) for candidate in candidates]
