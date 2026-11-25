"""Deterministic SketchGraphs-to-video pipeline for Task 619."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import boto3
import imageio.v2 as imageio
import numpy as np
from botocore.exceptions import ClientError
from sketchgraphs.data import flat_array
from sketchgraphs.data.sequence import EdgeOp

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET,
    EXPECTED_SAMPLES,
    FINAL_HOLD_FRAMES,
    FPS,
    FRAMES_PER_STEP,
    HEIGHT,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    REGION,
    SOURCE_COMMIT,
    SOURCE_OBJECTS,
    SOURCE_REPOSITORY,
    SPLITS,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .render import bounds_for, count_constraints, extract_primitives, render_frame


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    local_index: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"


def candidate_for_index(index: int) -> Candidate:
    if not 0 <= index < EXPECTED_SAMPLES:
        raise ValueError(f"candidate index must be in [0, {EXPECTED_SAMPLES})")
    offset = 0
    for split in SPLITS:
        count = int(SOURCE_OBJECTS[split]["count"])
        if index < offset + count:
            return Candidate(index=index, split=split, local_index=index - offset)
        offset += count
    raise AssertionError("candidate mapping fell through")


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class GenerationConfig:
    repository_root: Path
    source_root: Path
    output_root: Path
    expected_commit: str
    stage: str = "smoke"
    candidate_indices: tuple[int, ...] | None = None
    num_samples: int | None = None
    source_receipt: Path | None = None
    s3_prefix: str | None = None
    region: str = REGION

    def validate(self) -> None:
        if self.stage not in {"smoke", "validation", "full"}:
            raise ValueError("stage must be smoke, validation, or full")
        if len(self.expected_commit) != 40 or any(c not in "0123456789abcdef" for c in self.expected_commit):
            raise ValueError("expected_commit must be a full lowercase commit SHA")
        if not self.source_root.is_dir():
            raise ValueError("source_root must exist")
        if self.candidate_indices is not None and self.num_samples is not None:
            raise ValueError("candidate_indices and num_samples are mutually exclusive")
        if self.candidate_indices is not None and (
            not self.candidate_indices
            or len(self.candidate_indices) != len(set(self.candidate_indices))
            or min(self.candidate_indices) < 0
            or max(self.candidate_indices) >= EXPECTED_SAMPLES
        ):
            raise ValueError("candidate_indices must be unique valid global indices")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.stage in {"validation", "full"}:
            if self.source_receipt is None or not self.source_receipt.is_file():
                raise ValueError("formal generation requires a verified Raw staging receipt")
            if self.s3_prefix is None:
                raise ValueError("formal generation requires an S3 output prefix")
        if self.stage == "validation":
            if self.candidate_indices is None or not 6 <= len(self.candidate_indices) <= 8:
                raise ValueError("Gate B Validation requires 6-8 explicit risk-selected candidates")
            if "/validation/Task_619_cad_primitive_type_visualization/" not in self.s3_prefix:
                raise ValueError("Validation must use the versioned Task 619 validation namespace")
        if self.stage == "full" and (self.candidate_indices is not None or self.num_samples is not None):
            raise ValueError("Full must process the complete 9,808,288-sketch census")


class Task619Pipeline:
    def __init__(self, config: GenerationConfig) -> None:
        config.validate()
        self.config = config
        self._datasets: dict[str, dict[str, Any]] = {}
        self._validate_receipt()
        self.s3 = boto3.client("s3", region_name=config.region) if config.s3_prefix else None

    def _validate_receipt(self) -> None:
        if self.config.source_receipt is None:
            return
        receipt = json.loads(self.config.source_receipt.read_text(encoding="utf-8"))
        records = {record["split"]: record for record in receipt.get("objects", [])}
        for split in SPLITS:
            if split not in records:
                raise ValueError(f"source receipt lacks {split}")
            expected = SOURCE_OBJECTS[split]
            observed = records[split]
            for field in ("filename", "size_bytes", "sha256", "version_id"):
                if observed.get(field) != expected[field]:
                    raise ValueError(f"source receipt {split}.{field} differs")
            path = self.config.source_root / str(expected["filename"])
            if not path.is_file() or path.stat().st_size != int(expected["size_bytes"]):
                raise ValueError(f"staged Raw object is absent or truncated: {path}")

    def selected(self) -> tuple[Candidate, ...]:
        if self.config.candidate_indices is not None:
            return tuple(candidate_for_index(index) for index in sorted(self.config.candidate_indices))
        if self.config.num_samples is not None:
            return tuple(candidate_for_index(index) for index in range(self.config.num_samples))
        return tuple(candidate_for_index(index) for index in range(EXPECTED_SAMPLES))

    def _dataset(self, split: str) -> dict[str, Any]:
        if split not in self._datasets:
            expected = SOURCE_OBJECTS[split]
            path = self.config.source_root / str(expected["filename"])
            if not path.is_file() or path.stat().st_size != int(expected["size_bytes"]):
                raise ValueError(f"source object is absent or has wrong size: {path}")
            data = flat_array.load_dictionary_flat(np.load(path, mmap_mode="r"))
            if len(data["sequences"]) != int(expected["count"]):
                raise ValueError(f"source count drift for {split}")
            self._datasets[split] = data
        return self._datasets[split]

    def _encode(self, path: Path, primitives, *, semantic_color: bool) -> int:
        bounds = bounds_for(primitives)
        writer = imageio.get_writer(
            path,
            fps=FPS,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
            ffmpeg_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
        )
        frame_count = 0
        try:
            for visible in range(len(primitives) + 1):
                frame = render_frame(primitives, visible, semantic_color=semantic_color, bounds=bounds)
                for _ in range(FRAMES_PER_STEP):
                    writer.append_data(frame)
                    frame_count += 1
            final_frame = render_frame(primitives, len(primitives), semantic_color=semantic_color, bounds=bounds)
            for _ in range(FINAL_HOLD_FRAMES):
                writer.append_data(final_frame)
                frame_count += 1
        finally:
            writer.close()
        return frame_count

    def _metadata(self, candidate: Candidate, sequence, primitives, sketch_id, frame_count: int) -> dict[str, Any]:
        source = SOURCE_OBJECTS[candidate.split]
        document_id, part_index, sketch_index = _json_value(sketch_id)
        primitive_counts = Counter(primitive.kind for primitive in primitives)
        constraint_counts = Counter(
            operation.label.name for operation in sequence if isinstance(operation, EdgeOp)
        )
        primitive_records = [
            {
                "index": index,
                "type": primitive.kind,
                "is_construction": primitive.construction,
                "parameters": _json_value(primitive.parameters),
            }
            for index, primitive in enumerate(primitives)
        ]
        source_id = f"{candidate.split}:{candidate.local_index}:{document_id}/{part_index}/{sketch_index}"
        version = quote(str(source["version_id"]), safe="")
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": DATASET,
                "split": candidate.split,
                "sample_id": source_id,
                "uri": f"{RAW_PREFIX}{source['filename']}?versionId={version}",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": frame_count,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": FPS,
                    "num_frames": frame_count,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.config.expected_commit,
            },
            "optional": {
                "candidate_index": candidate.index,
                "local_index": candidate.local_index,
                "source_repository": SOURCE_REPOSITORY,
                "source_commit": SOURCE_COMMIT,
                "source_object": {
                    "filename": source["filename"],
                    "size_bytes": source["size_bytes"],
                    "sha256": source["sha256"],
                    "version_id": source["version_id"],
                },
                "sketch_id": {
                    "document_id": document_id,
                    "part_index": int(part_index),
                    "sketch_index": int(sketch_index),
                },
                "sequence_operation_count": len(sequence),
                "primitive_count": len(primitives),
                "primitive_type_counts": dict(sorted(primitive_counts.items())),
                "constraint_operation_count": count_constraints(sequence),
                "constraint_type_counts": dict(sorted(constraint_counts.items())),
                "primitives": primitive_records,
                "timeline": {
                    "blank_stage_frames": FRAMES_PER_STEP,
                    "frames_per_primitive_stage": FRAMES_PER_STEP,
                    "final_hold_frames": FINAL_HOLD_FRAMES,
                    "constraint_operations_create_frames": False,
                },
                "renderer": {
                    "width": WIDTH,
                    "height": HEIGHT,
                    "stable_final_sketch_bounds": True,
                    "semantic_color_map": {
                        "Point": "#D81B60",
                        "Line": "#1E5AA8",
                        "Circle": "#F28E2B",
                        "Arc": "#2E8B57",
                    },
                },
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.config.expected_commit,
            require_1_2=True,
        )
        return metadata

    def _publish_s3(self, sample_dir: Path) -> list[dict[str, Any]]:
        assert self.s3 is not None and self.config.s3_prefix is not None
        if not self.config.s3_prefix.startswith("s3://__OMNI_TV2V_BUCKET__/"):
            raise ValueError("Task 619 publication is restricted to s3://__OMNI_TV2V_BUCKET__/")
        bucket_and_key = self.config.s3_prefix[5:].split("/", 1)
        bucket, prefix = bucket_and_key[0], bucket_and_key[1].rstrip("/")
        records = []
        for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
            path = sample_dir / name
            key = f"{prefix}/{sample_dir.name}/{name}"
            body = path.read_bytes()
            created = False
            try:
                head = self.s3.head_object(Bucket=bucket, Key=key)
            except ClientError as error:
                if error.response["Error"].get("Code") not in {"404", "NoSuchKey", "NotFound"}:
                    raise
                try:
                    response = self.s3.put_object(
                        Bucket=bucket,
                        Key=key,
                        Body=body,
                        IfNoneMatch="*",
                        ServerSideEncryption="AES256",
                        Tagging="Owner=task-owner&Task=Task_619&Stage=validation",
                        ContentType=("video/mp4" if name.endswith(".mp4") else "application/json" if name.endswith(".json") else "text/plain; charset=utf-8"),
                    )
                except ClientError as put_error:
                    if put_error.response["Error"].get("Code") in {"PreconditionFailed", "412"}:
                        raise FileExistsError(f"concurrent S3 collision at s3://{bucket}/{key}") from put_error
                    raise
                created = True
                version_id = response.get("VersionId")
                etag = response["ETag"].strip('"')
            else:
                version_id = head.get("VersionId")
                etag = head["ETag"].strip('"')
            if not version_id:
                raise ValueError(f"S3 did not return a VersionId for {key}")
            readback = self.s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)["Body"].read()
            if readback != body:
                raise FileExistsError(f"existing S3 object differs at s3://{bucket}/{key}")
            tags = {
                item["Key"]: item["Value"]
                for item in self.s3.get_object_tagging(
                    Bucket=bucket, Key=key, VersionId=version_id
                )["TagSet"]
            }
            if tags != {"Owner": "task-owner", "Task": "Task_619", "Stage": "validation"}:
                raise ValueError(f"S3 object tags differ for {key}")
            records.append(
                {
                    "uri": f"s3://{bucket}/{key}",
                    "version_id": version_id,
                    "etag": etag,
                    "size_bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "action": "created" if created else "skipped-valid",
                }
            )
        return records

    def _validate_existing(self, candidate: Candidate, destination: Path) -> dict[str, Any]:
        expected_names = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
        if {path.name for path in destination.iterdir()} != expected_names:
            raise ValueError(f"existing sample has non-canonical contents: {destination}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"existing sample prompt differs: {destination}")
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.config.expected_commit,
            require_1_2=True,
        )
        optional = metadata["optional"]
        if (
            optional.get("candidate_index") != candidate.index
            or optional.get("local_index") != candidate.local_index
            or metadata["source"]["split"] != candidate.split
        ):
            raise ValueError(f"existing sample identity differs: {destination}")
        for name in ("input_video.mp4", "target_video.mp4"):
            if not (destination / name).is_file() or (destination / name).stat().st_size <= 0:
                raise ValueError(f"existing sample media is absent: {destination / name}")
        result = {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "split": candidate.split,
            "local_index": candidate.local_index,
            "primitive_count": optional["primitive_count"],
            "primitive_types": sorted(optional["primitive_type_counts"]),
            "construction_primitive_count": sum(
                bool(item["is_construction"]) for item in optional["primitives"]
            ),
            "frame_count": metadata["media"]["input"]["num_frames"],
            "input_sha256": sha256_file(destination / "input_video.mp4"),
            "target_sha256": sha256_file(destination / "target_video.mp4"),
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "action": "skipped-valid",
            "s3_objects": [],
        }
        if self.s3 is not None:
            result["s3_objects"] = self._publish_s3(destination)
        return result

    def generate_one(self, candidate: Candidate) -> dict[str, Any]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            return self._validate_existing(candidate, destination)
        data = self._dataset(candidate.split)
        sequence = data["sequences"][candidate.local_index]
        sketch_id = data["sketch_ids"][candidate.local_index]
        primitives = extract_primitives(sequence)
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}-", dir=self.config.output_root))
        try:
            input_frames = self._encode(temporary / "input_video.mp4", primitives, semantic_color=False)
            target_frames = self._encode(temporary / "target_video.mp4", primitives, semantic_color=True)
            if input_frames != target_frames:
                raise ValueError("Input and Target frame counts differ")
            (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            metadata = self._metadata(candidate, sequence, primitives, sketch_id, input_frames)
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(temporary, destination)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        s3_objects = self._publish_s3(destination) if self.s3 is not None else []
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "split": candidate.split,
            "local_index": candidate.local_index,
            "primitive_count": len(primitives),
            "primitive_types": sorted({primitive.kind for primitive in primitives}),
            "construction_primitive_count": sum(primitive.construction for primitive in primitives),
            "frame_count": input_frames,
            "input_sha256": sha256_file(destination / "input_video.mp4"),
            "target_sha256": sha256_file(destination / "target_video.mp4"),
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "action": "created",
            "s3_objects": s3_objects,
        }

    def generate(self) -> dict[str, Any]:
        selected = self.selected()
        records = [self.generate_one(candidate) for candidate in selected]
        return {
            "schema": "task619-generation-audit/1",
            "task_id": TASK_ID,
            "stage": self.config.stage,
            "expected_population": EXPECTED_SAMPLES,
            "producing_commit": self.config.expected_commit,
            "sample_count": len(records),
            "samples": records,
        }
