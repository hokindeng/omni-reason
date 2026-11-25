from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import boto3
from botocore.exceptions import ClientError

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .config import (
    BEV_HEIGHT,
    BEV_WIDTH,
    CAMERA_NAMES,
    CLASS_NAMES,
    DATASET_NAME,
    EXPECTED_CANDIDATE_COUNT,
    EXPECTED_SAMPLE_FILES,
    FPS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    METRES_PER_PIXEL,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_S3_PREFIX,
    SOURCE_ARCHIVE_KEY,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    TARGET_PROVENANCE,
    WINDOW_FRAMES,
    WINDOW_STARTS,
    WINDOW_STRIDE,
    PipelineConfig,
)
from .media import (
    MediaAudit,
    audit_round_trip,
    build_frames,
    decode_frame_count,
    encode_rgb_frames,
)
from .prompt import prompt_for_camera, prompt_sha256
from .source import Candidate, inventory

SAMPLE_ID = re.compile(rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_[0-9]{{9}}$")
VALIDATION_PREFIX = re.compile(
    rf"^validation/{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}/runs/"
    r"(?P<run_id>[0-9a-f]{64})/gate-b/$"
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config
        status = subprocess.run(
            [
                "git",
                "-C",
                str(config.repository_root),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        self.local_dirty = bool(status)
        self.generation_commit = (
            resolve_clean_commit(config.repository_root)
            if config.formal
            else subprocess.run(
                ["git", "-C", str(config.repository_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )

    def inventory(self) -> tuple[Candidate, ...]:
        return inventory(self.config.raw_root)

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
        all_samples: bool,
    ) -> tuple[Candidate, ...]:
        if (
            sum(
                value is not None and value is not False
                for value in (num_samples, sample_indices, all_samples)
            )
            != 1
        ):
            raise ValueError(
                "Choose exactly one of num_samples, sample_indices, or all_samples"
            )
        if num_samples is not None:
            if num_samples <= 0 or num_samples > len(candidates):
                raise ValueError(f"num_samples must be in [1, {len(candidates)}]")
            return candidates[:num_samples]
        if sample_indices is not None:
            by_index = {candidate.index: candidate for candidate in candidates}
            missing = sorted(set(sample_indices) - set(by_index))
            if missing:
                raise ValueError(f"Unknown canonical sample indices: {missing}")
            return tuple(by_index[index] for index in sample_indices)
        return candidates

    @staticmethod
    def inventory_report(candidates: tuple[Candidate, ...]) -> dict[str, object]:
        by_sequence = Counter(candidate.sequence_id for candidate in candidates)
        by_camera = Counter(candidate.camera_name for candidate in candidates)
        return {
            "schema": "task347-pandaset-inventory/1",
            "candidate_count": len(candidates),
            "expected_candidate_count": EXPECTED_CANDIDATE_COUNT,
            "semantic_sequence_count": len(by_sequence),
            "candidates_per_sequence": dict(sorted(by_sequence.items())),
            "candidates_per_camera": {
                camera_name: by_camera[camera_name] for camera_name in CAMERA_NAMES
            },
            "ordering": (
                "ascending three-digit sequence ID, then window start 0,10,20,30,40, "
                "then camera front, front-left, front-right"
            ),
            "window_frames": WINDOW_FRAMES,
            "window_stride": WINDOW_STRIDE,
            "window_starts": list(WINDOW_STARTS),
            "target_provenance": TARGET_PROVENANCE,
            "first_sample_id": candidates[0].sample_id if candidates else None,
            "last_sample_id": candidates[-1].sample_id if candidates else None,
            "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        }

    def _metadata(self, candidate: Candidate, audit: MediaAudit) -> dict[str, Any]:
        optional = {
            "source_sequence_id": candidate.sequence_id,
            "window_start_frame": candidate.window_start,
            "window_stop_frame_exclusive": candidate.window_stop,
            "camera": candidate.camera_name,
            "camera_to_lidar_indices": list(audit.camera_to_lidar_indices),
            "camera_to_vehicle_heading_indices": list(audit.camera_to_heading_indices),
            "maximum_timestamp_delta_seconds": audit.max_time_delta_seconds,
            "maximum_heading_timestamp_delta_seconds": audit.max_heading_time_delta_seconds,
            "bev_grid": {
                "width": BEV_WIDTH,
                "height": BEV_HEIGHT,
                "metres_per_pixel": METRES_PER_PIXEL,
                "ego_pixel": [BEV_WIDTH // 2, 410],
                "orientation": "vehicle-forward-is-image-up",
            },
            "semantic_classes": [CLASS_NAMES[key] for key in sorted(CLASS_NAMES)],
            "visible_point_count": audit.visible_point_count,
            "selected_class_point_counts": {
                str(key): value
                for key, value in sorted(audit.selected_class_point_counts.items())
            },
            "observed_cell_fraction_final": audit.observed_cell_fraction_final,
            "selected_cell_fraction_final": audit.selected_cell_fraction_final,
            "visibility_policy": "input-camera-frustum-only-static-semantics-nearest-timestamp-lidar",
            "temporal_policy": "cumulative-world-points-reprojected-into-current-vehicle-heading-frame",
            "bev_origin": "nearest-lidar-position-with-front-camera-heading-proxy",
            "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "prompt_sha256": prompt_sha256(candidate.camera_name),
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": TASK_MODALITY},
            "source": {
                "dataset": DATASET_NAME,
                "split": "all",
                "sample_id": candidate.stable_key,
                "uri": (
                    f"{RAW_S3_PREFIX}/{SOURCE_ARCHIVE_KEY}#pandaset/"
                    f"{candidate.sequence_id}/camera/{candidate.camera_name}"
                ),
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": INPUT_WIDTH,
                    "height": INPUT_HEIGHT,
                    "fps": FPS,
                    "num_frames": WINDOW_FRAMES,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": BEV_WIDTH,
                    "height": BEV_HEIGHT,
                    "fps": FPS,
                    "num_frames": WINDOW_FRAMES,
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        return metadata

    def _validate_existing(self, output: Path, candidate: Candidate) -> None:
        observed = {path.name for path in output.iterdir() if path.is_file()}
        if observed != EXPECTED_SAMPLE_FILES or any(
            path.is_dir() for path in output.iterdir()
        ):
            raise FileExistsError(f"Existing output is not exact four-file: {output}")
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if metadata["source"]["sample_id"] != candidate.stable_key:
            raise FileExistsError(f"Existing source identity differs: {output}")
        expected_prompt = prompt_for_camera(candidate.camera_name).encode("utf-8")
        if (output / "prompt.txt").read_bytes() != expected_prompt:
            raise FileExistsError(f"Existing prompt differs: {output}")
        if (
            decode_frame_count(
                output / "input_video.mp4",
                ffmpeg=self.config.ffmpeg,
                width=INPUT_WIDTH,
                height=INPUT_HEIGHT,
            )
            != WINDOW_FRAMES
        ):
            raise FileExistsError(f"Existing input frame count differs: {output}")
        if (
            decode_frame_count(
                output / "target_video.mp4",
                ffmpeg=self.config.ffmpeg,
                width=BEV_WIDTH,
                height=BEV_HEIGHT,
            )
            != WINDOW_FRAMES
        ):
            raise FileExistsError(f"Existing target frame count differs: {output}")

    def generate_one(self, candidate: Candidate) -> dict[str, object]:
        if not SAMPLE_ID.fullmatch(candidate.sample_id):
            raise ValueError(f"Invalid canonical sample ID: {candidate.sample_id}")
        output = self.config.output_root / candidate.sample_id
        if output.exists():
            if not output.is_dir():
                raise FileExistsError(f"Output collision: {output}")
            self._validate_existing(output, candidate)
            return {
                "status": "resumed",
                "sample_id": candidate.sample_id,
                "output": str(output),
            }
        temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"Temporary output collision: {temporary}")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        input_frames, target_frames, audit = build_frames(candidate)
        encode_rgb_frames(
            input_frames,
            temporary / "input_video.mp4",
            ffmpeg=self.config.ffmpeg,
            crf=18,
        )
        encode_rgb_frames(
            target_frames,
            temporary / "target_video.mp4",
            ffmpeg=self.config.ffmpeg,
            crf=10,
        )
        if (
            decode_frame_count(
                temporary / "input_video.mp4",
                ffmpeg=self.config.ffmpeg,
                width=INPUT_WIDTH,
                height=INPUT_HEIGHT,
            )
            != WINDOW_FRAMES
        ):
            raise ValueError("Encoded input frame count differs")
        if (
            decode_frame_count(
                temporary / "target_video.mp4",
                ffmpeg=self.config.ffmpeg,
                width=BEV_WIDTH,
                height=BEV_HEIGHT,
            )
            != WINDOW_FRAMES
        ):
            raise ValueError("Encoded target frame count differs")
        input_psnr, target_mismatch = audit_round_trip(
            input_frames,
            target_frames,
            temporary / "input_video.mp4",
            temporary / "target_video.mp4",
            ffmpeg=self.config.ffmpeg,
        )
        audit = replace(
            audit,
            input_rgb_psnr_db=round(input_psnr, 9),
            target_max_interior_class_mismatch_fraction=round(target_mismatch, 12),
        )
        (temporary / "prompt.txt").write_bytes(
            prompt_for_camera(candidate.camera_name).encode("utf-8")
        )
        metadata = self._metadata(candidate, audit)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        observed = {path.name for path in temporary.iterdir() if path.is_file()}
        if observed != EXPECTED_SAMPLE_FILES:
            raise ValueError(f"Generated sample is not exact four-file: {temporary}")
        temporary.rename(output)
        return {
            "status": "generated",
            "sample_id": candidate.sample_id,
            "output": str(output),
            "media_audit": audit.as_dict(),
            "objects": {
                path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                for path in sorted(output.iterdir())
            },
        }

    def generate(
        self, candidates: tuple[Candidate, ...]
    ) -> tuple[dict[str, object], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

    @staticmethod
    def _parse_validation_uri(uri: str, generation_run_id: str) -> tuple[str, str]:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError("publish_s3_uri must be an s3:// URI")
        prefix = parsed.path.lstrip("/")
        if not prefix.endswith("/"):
            prefix += "/"
        match = VALIDATION_PREFIX.fullmatch(prefix)
        if match is None or match.group("run_id") != generation_run_id:
            raise ValueError(
                "Gate B publication must use the exact content-addressed Task 347 Validation prefix"
            )
        return parsed.netloc, prefix

    @staticmethod
    def _readback_sha256(body: object) -> str:
        digest = hashlib.sha256()
        while True:
            chunk = body.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        return digest.hexdigest()

    def publish(
        self,
        candidates: tuple[Candidate, ...],
        *,
        publish_s3_uri: str,
        generation_run_id: str,
    ) -> tuple[dict[str, object], ...]:
        bucket, prefix = self._parse_validation_uri(publish_s3_uri, generation_run_id)
        client = boto3.client("s3", region_name="us-east-2")
        receipts: list[dict[str, object]] = []
        content_types = {
            "input_video.mp4": "video/mp4",
            "target_video.mp4": "video/mp4",
            "prompt.txt": "text/plain; charset=utf-8",
            "metadata.json": "application/json",
        }
        for candidate in candidates:
            sample_root = self.config.output_root / candidate.sample_id
            self._validate_existing(sample_root, candidate)
            for filename in sorted(EXPECTED_SAMPLE_FILES):
                path = sample_root / filename
                key = f"{prefix}{candidate.sample_id}/{filename}"
                sha256 = _sha256(path)
                size = path.stat().st_size
                try:
                    head = client.head_object(Bucket=bucket, Key=key)
                except ClientError as error:
                    if error.response.get("Error", {}).get("Code") not in {
                        "404",
                        "NoSuchKey",
                        "NotFound",
                    }:
                        raise
                    head = None
                status = "resumed"
                if head is None:
                    with path.open("rb") as stream:
                        client.put_object(
                            Bucket=bucket,
                            Key=key,
                            Body=stream,
                            ContentLength=size,
                            ContentType=content_types[filename],
                            ServerSideEncryption="AES256",
                            Metadata={"sha256": sha256, "task": TASK_ID},
                            Tagging=f"Owner={quote('task-owner')}&Task={quote(TASK_ID)}",
                            IfNoneMatch="*",
                        )
                    head = client.head_object(Bucket=bucket, Key=key)
                    status = "uploaded"
                if (
                    int(head["ContentLength"]) != size
                    or head.get("Metadata", {}).get("sha256") != sha256
                    or head.get("ServerSideEncryption") != "AES256"
                ):
                    raise FileExistsError(
                        f"Remote Validation object differs: s3://{bucket}/{key}"
                    )
                get_kwargs = {"Bucket": bucket, "Key": key}
                if version_id := head.get("VersionId"):
                    get_kwargs["VersionId"] = version_id
                response = client.get_object(**get_kwargs)
                observed_sha256 = self._readback_sha256(response["Body"])
                if observed_sha256 != sha256:
                    raise ValueError(
                        f"Remote Validation readback SHA differs: s3://{bucket}/{key}"
                    )
                receipts.append(
                    {
                        "status": status,
                        "uri": f"s3://{bucket}/{key}",
                        "version_id": head.get("VersionId"),
                        "bytes": size,
                        "sha256": sha256,
                    }
                )
        return tuple(receipts)

    @staticmethod
    def write_report(path: Path, report: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical_json(report) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to overwrite a different report: {path}")
        path.write_text(payload, encoding="utf-8")
