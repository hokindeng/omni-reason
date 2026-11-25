from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import boto3
from botocore.exceptions import ClientError

from core.base import (
    canonical_json,
    repository_commit,
    sample_fingerprint,
    sha256_file,
    validate_metadata,
)

from .config import (
    CLASS_NAMES,
    DATASET_NAME,
    EXPECTED_SAMPLE_FILES,
    FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_VERSION,
    RAW_S3_PREFIX,
    SOURCE_ARCHIVE_KEY,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    WINDOW_FRAMES,
    PipelineConfig,
)
from .media import audit_round_trip, build_frames, decode_frames, encode_frames
from .prompt import PROMPT, prompt_sha256
from .source import Candidate, load_manifest

SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_[0-9]{{9}}$")
VALIDATION_PREFIX = re.compile(
    rf"^validation/{TASK_ID}_{TASK_NAME}/runs/(?P<run_id>[0-9a-f]{{64}})/gate-b/$"
)


class TaskPipeline:
    def __init__(self, config: PipelineConfig, candidate_manifest: Path):
        config.validate()
        self.config = config
        self.commit, self.local_dirty = repository_commit(
            config.repository_root, require_clean=config.formal
        )
        self.candidate_manifest_path = candidate_manifest
        self.candidates = load_manifest(candidate_manifest, config.raw_root)
        self.manifest = json.loads(candidate_manifest.read_text(encoding="utf-8"))

    def select(self, indices: tuple[int, ...]) -> tuple[Candidate, ...]:
        by_index = {
            candidate.canonical_index: candidate for candidate in self.candidates
        }
        missing = sorted(set(indices) - set(by_index))
        if missing:
            raise ValueError(f"indices are not retained positives: {missing}")
        return tuple(by_index[index] for index in indices)

    def _metadata(self, candidate: Candidate, audit: object) -> dict[str, Any]:
        optional = {
            "source_sequence_id": candidate.sequence_id,
            "camera": candidate.camera,
            "window_start_frame": candidate.window_start,
            "window_stop_frame_exclusive": candidate.window_stop,
            "visibility_rule": "at-least-10-of-20-frames-with-minimum-projected-mask-support",
            "excluded_semantic_class": "Signs (36)",
            "included_semantic_classes": [CLASS_NAMES[key] for key in CLASS_NAMES],
            "renderer": "synchronized-LiDAR-semseg-projection-conservative-splat-mask",
            "candidate_manifest_sha256": self.manifest["manifest_sha256"],
            "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "prompt_sha256": prompt_sha256(),
            "media_audit": audit.as_dict(),
            "split_group": candidate.sequence_id,
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": TASK_MODALITY},
            "source": {
                "dataset": DATASET_NAME,
                "split": "all",
                "sample_id": candidate.stable_key,
                "uri": f"{RAW_S3_PREFIX}/{SOURCE_ARCHIVE_KEY}#pandaset/{candidate.sequence_id}",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": FPS,
                    "num_frames": WINDOW_FRAMES,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": OUTPUT_WIDTH,
                    "height": OUTPUT_HEIGHT,
                    "fps": FPS,
                    "num_frames": WINDOW_FRAMES,
                },
            },
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=candidate.sample_id, commit=self.commit)
        return metadata

    def _validate_existing(self, root: Path, candidate: Candidate) -> None:
        observed = {path.name for path in root.iterdir() if path.is_file()}
        if observed != EXPECTED_SAMPLE_FILES or any(
            path.is_dir() for path in root.iterdir()
        ):
            raise FileExistsError(f"existing sample is not exact four-file: {root}")
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=candidate.sample_id, commit=self.commit)
        if metadata["source"]["sample_id"] != candidate.stable_key:
            raise FileExistsError(f"existing sample source differs: {root}")
        if (root / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
            raise FileExistsError(f"existing prompt differs: {root}")
        for name in ("input_video.mp4", "target_video.mp4"):
            if (
                len(decode_frames(root / name, ffmpeg=self.config.ffmpeg))
                != WINDOW_FRAMES
            ):
                raise FileExistsError(
                    f"existing media frame count differs: {root / name}"
                )

    def generate_one(self, candidate: Candidate) -> dict[str, object]:
        if not SAMPLE_ID.fullmatch(candidate.sample_id):
            raise ValueError("invalid canonical sample ID")
        output = self.config.output_root / candidate.sample_id
        if output.exists():
            self._validate_existing(output, candidate)
            return {"status": "resumed", "sample_id": candidate.sample_id}
        temporary = self.config.output_root / f".{candidate.sample_id}.tmp"
        if temporary.exists():
            raise FileExistsError(f"temporary output collision: {temporary}")
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        inputs, targets, audit = build_frames(candidate)
        encode_frames(
            inputs, temporary / "input_video.mp4", ffmpeg=self.config.ffmpeg, crf=18
        )
        encode_frames(
            targets, temporary / "target_video.mp4", ffmpeg=self.config.ffmpeg, crf=12
        )
        audit = audit_round_trip(
            inputs,
            targets,
            temporary / "input_video.mp4",
            temporary / "target_video.mp4",
            audit,
            ffmpeg=self.config.ffmpeg,
        )
        (temporary / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(self._metadata(candidate, audit), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        if {
            path.name for path in temporary.iterdir() if path.is_file()
        } != EXPECTED_SAMPLE_FILES:
            raise ValueError("generated sample is not exact four-file")
        temporary.rename(output)
        return {
            "status": "generated",
            "sample_id": candidate.sample_id,
            "media_audit": audit.as_dict(),
            "objects": {
                path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in sorted(output.iterdir())
            },
        }

    def generate(
        self, candidates: tuple[Candidate, ...]
    ) -> tuple[dict[str, object], ...]:
        return tuple(self.generate_one(candidate) for candidate in candidates)

    @staticmethod
    def _destination(uri: str, run_id: str) -> tuple[str, str]:
        parsed = urlparse(uri)
        prefix = parsed.path.lstrip("/")
        if not prefix.endswith("/"):
            prefix += "/"
        match = VALIDATION_PREFIX.fullmatch(prefix)
        if (
            parsed.scheme != "s3"
            or not parsed.netloc
            or match is None
            or match.group("run_id") != run_id
        ):
            raise ValueError(
                "Validation URI is not the exact content-addressed Task 350 Gate B prefix"
            )
        return parsed.netloc, prefix

    def publish(
        self, candidates: tuple[Candidate, ...], *, uri: str, run_id: str
    ) -> tuple[dict[str, object], ...]:
        bucket, prefix = self._destination(uri, run_id)
        client = boto3.client("s3", region_name="us-east-2")
        receipts = []
        types = {
            "input_video.mp4": "video/mp4",
            "target_video.mp4": "video/mp4",
            "prompt.txt": "text/plain; charset=utf-8",
            "metadata.json": "application/json",
        }
        for candidate in candidates:
            root = self.config.output_root / candidate.sample_id
            self._validate_existing(root, candidate)
            for filename in sorted(EXPECTED_SAMPLE_FILES):
                path = root / filename
                key = f"{prefix}{candidate.sample_id}/{filename}"
                digest = sha256_file(path)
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
                            ContentType=types[filename],
                            ServerSideEncryption="AES256",
                            Metadata={"sha256": digest, "task": TASK_ID},
                            Tagging=f"Owner={quote('task-owner')}&Task={quote(TASK_ID)}",
                            IfNoneMatch="*",
                        )
                    head = client.head_object(Bucket=bucket, Key=key)
                    status = "uploaded"
                if (
                    int(head["ContentLength"]) != size
                    or head.get("Metadata", {}).get("sha256") != digest
                ):
                    raise FileExistsError(f"remote object differs: s3://{bucket}/{key}")
                tag_response = client.get_object_tagging(
                    Bucket=bucket, Key=key, VersionId=head.get("VersionId")
                )
                observed_tags = {
                    item["Key"]: item["Value"] for item in tag_response["TagSet"]
                }
                if (
                    observed_tags.get("Owner") != "task-owner"
                    or observed_tags.get("Task") != TASK_ID
                ):
                    raise FileExistsError(
                        f"remote object tags differ: s3://{bucket}/{key}"
                    )
                body = client.get_object(
                    Bucket=bucket, Key=key, VersionId=head.get("VersionId")
                )["Body"]
                import hashlib

                observed = hashlib.sha256()
                for block in iter(lambda: body.read(1024 * 1024), b""):
                    observed.update(block)
                if observed.hexdigest() != digest:
                    raise ValueError(f"remote readback differs: s3://{bucket}/{key}")
                receipts.append(
                    {
                        "status": status,
                        "uri": f"s3://{bucket}/{key}",
                        "version_id": head.get("VersionId"),
                        "bytes": size,
                        "sha256": digest,
                        "tags": observed_tags,
                    }
                )
        return tuple(receipts)

    @staticmethod
    def write_report(path: Path, report: dict[str, object]) -> None:
        payload = canonical_json(report) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"refusing to overwrite different report: {path}")
            return
        path.write_text(payload, encoding="utf-8")
