"""TrackingNet Raw and frozen candidate-inventory access."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig
from .corruption import Box


CANDIDATE_INVENTORY_SCHEMA = "task194-candidate-inventory/1"


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def inventory_digest(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("inventory_digest", None)
    return hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"invalid S3 URI: {uri!r}")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(f"S3 URI must not contain params/query/fragment: {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def s3_client(profile: str | None, region: str) -> Any:
    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client(
        "s3",
        region_name=region,
        config=Config(
            retries={"max_attempts": 10, "mode": "adaptive"},
            max_pool_connections=64,
        ),
    )


def read_bytes(location: str | Path, *, client: Any | None = None) -> bytes:
    if isinstance(location, Path) or not str(location).startswith("s3://"):
        return Path(location).read_bytes()
    if client is None:
        raise ValueError("an S3 client is required for S3 reads")
    bucket, key = parse_s3_uri(str(location))
    return client.get_object(Bucket=bucket, Key=key)["Body"].read()


def parse_annotation_bytes(data: bytes) -> list[Box]:
    text = data.decode("utf-8-sig")
    boxes: list[Box] = []
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            raise ValueError(f"blank annotation line {line_number}")
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            raise ValueError(f"annotation line {line_number} has {len(parts)} values")
        try:
            values = [float(part) for part in parts]
        except ValueError as exc:
            raise ValueError(f"annotation line {line_number} is not numeric") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"annotation line {line_number} contains non-finite values"
            )
        boxes.append(Box(*values))
    if not boxes:
        raise ValueError("annotation contains no boxes")
    return boxes


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    sequence_id: str
    chunk: str
    source_uri: str
    frames_zip_uri: str
    annotation_uri: str
    window_start: int
    num_source_frames: int
    source_frame_indices: tuple[int, ...]
    source_width: int
    source_height: int
    output_width: int
    output_height: int
    corruption: dict[str, Any]
    strata_metrics: dict[str, Any]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        required = {
            "index",
            "sample_id",
            "sequence_id",
            "chunk",
            "source_uri",
            "frames_zip_uri",
            "annotation_uri",
            "window_start",
            "num_source_frames",
            "source_frame_indices",
            "source_width",
            "source_height",
            "output_width",
            "output_height",
            "corruption",
            "strata_metrics",
        }
        if set(value) != required:
            raise ValueError(
                f"candidate fields mismatch: {sorted(set(value) ^ required)}"
            )
        candidate = cls(
            index=int(value["index"]),
            sample_id=str(value["sample_id"]),
            sequence_id=str(value["sequence_id"]),
            chunk=str(value["chunk"]),
            source_uri=str(value["source_uri"]),
            frames_zip_uri=str(value["frames_zip_uri"]),
            annotation_uri=str(value["annotation_uri"]),
            window_start=int(value["window_start"]),
            num_source_frames=int(value["num_source_frames"]),
            source_frame_indices=tuple(
                int(item) for item in value["source_frame_indices"]
            ),
            source_width=int(value["source_width"]),
            source_height=int(value["source_height"]),
            output_width=int(value["output_width"]),
            output_height=int(value["output_height"]),
            corruption=dict(value["corruption"]),
            strata_metrics=dict(value["strata_metrics"]),
        )
        candidate.validate()
        return candidate

    def validate(self, config: PipelineConfig = DEFAULT_CONFIG) -> None:
        expected_id = f"{config.task_id}_{config.task_name}_{self.index:09d}"
        if self.sample_id != expected_id:
            raise ValueError(
                f"sample_id mismatch: expected {expected_id}, got {self.sample_id}"
            )
        if self.chunk not in {"TRAIN_0", "TRAIN_1", "TRAIN_2"}:
            raise ValueError(f"invalid chunk: {self.chunk}")
        if (
            self.window_start < 0
            or self.window_start % config.source_frames_per_window != 0
        ):
            raise ValueError(
                f"window start is not a non-negative 180-frame boundary: {self.window_start}"
            )
        if self.num_source_frames != config.source_frames_per_window:
            raise ValueError("candidate num_source_frames violates frozen contract")
        expected_indices = tuple(
            self.window_start + config.source_frame_step * index
            for index in range(config.output_frames)
        )
        if self.source_frame_indices != expected_indices:
            raise ValueError(
                "candidate source-frame mapping violates frozen 30-to-10 FPS mapping"
            )
        if (
            min(
                self.source_width,
                self.source_height,
                self.output_width,
                self.output_height,
            )
            <= 0
        ):
            raise ValueError("candidate geometry must be positive")
        if self.output_height != config.output_height:
            raise ValueError("candidate output height must equal 512")
        if not self.source_uri.endswith(f"/{self.chunk}/sequences/{self.sequence_id}/"):
            raise ValueError("candidate source_uri is not its Raw sequence directory")
        expected_metric_keys = {
            "edge_clipped_frame_count",
            "max_area_ratio",
            "max_step_motion_diagonal_ratio",
            "mean_area_ratio",
            "mean_step_motion_diagonal_ratio",
            "min_area_ratio",
            "visible_gt_frame_count",
        }
        if set(self.strata_metrics) != expected_metric_keys:
            raise ValueError("candidate strata_metrics fields mismatch")
        for key, value in self.strata_metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"candidate strata metric {key} must be numeric")
            if value < 0:
                raise ValueError(f"candidate strata metric {key} must be non-negative")


def load_candidate_inventory(
    location: str | Path,
    *,
    profile: str | None = None,
    region: str = "us-east-2",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], list[Candidate]]:
    client = s3_client(profile, region) if str(location).startswith("s3://") else None
    value = json.loads(read_bytes(location, client=client))
    if value.get("schema_version") != CANDIDATE_INVENTORY_SCHEMA:
        raise ValueError("unsupported candidate inventory schema")
    if value.get("inventory_digest") != inventory_digest(value):
        raise ValueError("candidate inventory digest mismatch")
    if value.get("task") != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("candidate inventory task identity mismatch")
    candidates = [Candidate.from_dict(item) for item in value.get("candidates", [])]
    if not candidates:
        raise ValueError("candidate inventory contains no candidates")
    for index, candidate in enumerate(candidates):
        if candidate.index != index:
            raise ValueError("candidate indexes must be continuous from zero")
    order = [(item.sequence_id, item.window_start) for item in candidates]
    if order != sorted(order) or len(order) != len(set(order)):
        raise ValueError(
            "candidates must be unique and sorted by (sequence_id, window_start)"
        )
    expected_count = int(value["summary"]["admitted_window_count"])
    if expected_count != len(candidates):
        raise ValueError("candidate count disagrees with inventory summary")
    return value, candidates


def download_s3_object_to_path(
    client: Any, uri: str, destination: Path
) -> dict[str, Any]:
    bucket, key = parse_s3_uri(uri)
    destination.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(destination))
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError(f"download produced no file: {uri}")
    return client.head_object(Bucket=bucket, Key=key)


def load_candidate_source(
    candidate: Candidate,
    *,
    client: Any,
    temp_root: Path,
) -> tuple[list[Image.Image], list[Box]]:
    zip_path = temp_root / f"{candidate.chunk}-{candidate.sequence_id}.zip"
    download_s3_object_to_path(client, candidate.frames_zip_uri, zip_path)
    annotation_bytes = read_bytes(candidate.annotation_uri, client=client)
    all_boxes = parse_annotation_bytes(annotation_bytes)
    if max(candidate.source_frame_indices) >= len(all_boxes):
        raise ValueError("candidate source-frame mapping exceeds annotation count")
    images: list[Image.Image] = []
    with zipfile.ZipFile(zip_path) as archive:
        member_by_index = {
            int(Path(info.filename).stem): info
            for info in archive.infolist()
            if not info.is_dir()
            and Path(info.filename).suffix.lower() in {".jpg", ".jpeg"}
        }
        for frame_index in candidate.source_frame_indices:
            if frame_index not in member_by_index:
                raise ValueError(f"source zip missing frame {frame_index}")
            with archive.open(member_by_index[frame_index]) as handle:
                with Image.open(handle) as image:
                    image.load()
                    images.append(image.convert("RGB"))
    zip_path.unlink(missing_ok=True)
    boxes = [all_boxes[index] for index in candidate.source_frame_indices]
    return images, boxes
