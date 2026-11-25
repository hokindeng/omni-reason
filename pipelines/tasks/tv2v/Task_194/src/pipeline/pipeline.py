"""End-to-end deterministic Task 194 sample generation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from botocore.exceptions import ClientError

from core.base import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig
from .corruption import Box, build_corruption_plan
from .render import (
    encode_mp4,
    line_width,
    render_pair_frames,
    resize_rgb,
    scale_box,
    sha256_file,
    validate_decoded_pair,
)
from .source import Candidate, load_candidate_source, s3_client


EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def canonical_metadata_bytes(metadata: dict[str, Any]) -> bytes:
    return (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def build_metadata(
    *,
    candidate: Candidate,
    corruption: dict[str, Any],
    commit: str,
    line_width_pixels: int,
    config: PipelineConfig,
) -> dict[str, Any]:
    media_item = {
        "file": "input_video.mp4",
        "width": candidate.output_width,
        "height": candidate.output_height,
        "fps": config.output_fps,
        "num_frames": config.output_frames,
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.source_dataset,
            "split": config.source_split,
            "sample_id": f"{candidate.sequence_id}/window-{candidate.window_start:06d}",
            "uri": candidate.source_uri,
        },
        "media": {
            "input": dict(media_item),
            "target": {**media_item, "file": "target_video.mp4"},
        },
        "pipeline": {
            "name": config.task_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": {
            "source_window": {
                "sequence_id": candidate.sequence_id,
                "chunk": candidate.chunk,
                "frame_start": candidate.window_start,
                "num_source_frames": candidate.num_source_frames,
                "source_fps": config.source_fps,
                "output_fps": config.output_fps,
                "source_frame_step": config.source_frame_step,
                "selected_source_frame_indices": list(candidate.source_frame_indices),
            },
            "corruption": corruption,
            "render": {
                "box_color": config.box_color_hex,
                "line_width_rule": "max(2, round_half_up(0.006 * min(output_width, output_height)))",
                "line_width_pixels": line_width_pixels,
                "resize_rule": "preserve-aspect-ratio-to-height-512-lanczos",
                "source_width": candidate.source_width,
                "source_height": candidate.source_height,
                "output_width": candidate.output_width,
                "output_height": candidate.output_height,
                "style_version": config.style_version,
            },
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def validate_sample_directory(sample_dir: Path, expected_commit: str) -> dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory does not exist: {sample_dir}")
    names = {path.name for path in sample_dir.iterdir()}
    if names != EXPECTED_FILES:
        raise ValueError(f"sample file set mismatch: {sorted(names)}")
    for name in EXPECTED_FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"empty sample file: {name}")
    if (sample_dir / "prompt.txt").read_bytes() != DEFAULT_CONFIG.prompt.encode(
        "utf-8"
    ):
        raise ValueError("prompt.txt bytes do not match the frozen template")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    return metadata


def _verify_plan_matches_inventory(
    candidate: Candidate, plan_metadata: dict[str, Any]
) -> None:
    if plan_metadata != candidate.corruption:
        raise ValueError(
            f"candidate corruption drift for {candidate.sequence_id}@{candidate.window_start}"
        )


def _put_file_if_absent(
    client: Any,
    *,
    bucket: str,
    key: str,
    path: Path,
    sha256: str,
    content_type: str,
) -> str:
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in {"404", "NoSuchKey", "NotFound"}:
            raise
        head = None
    if head is not None:
        if (
            int(head["ContentLength"]) != path.stat().st_size
            or head.get("Metadata", {}).get("sha256") != sha256
        ):
            raise ValueError(
                f"existing S3 object does not match local payload: s3://{bucket}/{key}"
            )
        return "verified-existing"
    with path.open("rb") as handle:
        try:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ContentLength=path.stat().st_size,
                ContentType=content_type,
                Metadata={"sha256": sha256},
                IfNoneMatch="*",
            )
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code not in {"PreconditionFailed", "412"}:
                raise
            head = client.head_object(Bucket=bucket, Key=key)
            if (
                int(head["ContentLength"]) != path.stat().st_size
                or head.get("Metadata", {}).get("sha256") != sha256
            ):
                raise ValueError(
                    f"S3 race produced mismatched payload: s3://{bucket}/{key}"
                )
            return "verified-race-existing"
    return "uploaded"


def publish_sample_to_s3(
    sample_dir: Path,
    *,
    bucket: str,
    prefix: str,
    client: Any,
) -> dict[str, str]:
    content_types = {
        "input_video.mp4": "video/mp4",
        "target_video.mp4": "video/mp4",
        "prompt.txt": "text/plain; charset=utf-8",
        "metadata.json": "application/json",
    }
    states: dict[str, str] = {}
    for name in sorted(EXPECTED_FILES):
        path = sample_dir / name
        digest = sha256_file(path)
        key = f"{prefix.rstrip('/')}/{sample_dir.name}/{name}"
        states[name] = _put_file_if_absent(
            client,
            bucket=bucket,
            key=key,
            path=path,
            sha256=digest,
            content_type=content_types[name],
        )
    return states


def generate_candidate(
    candidate: Candidate,
    *,
    output_root: Path,
    commit: str,
    profile: str | None,
    region: str,
    config: PipelineConfig = DEFAULT_CONFIG,
    s3_bucket: str | None = None,
    s3_prefix: str | None = None,
) -> dict[str, Any]:
    config.validate()
    candidate.validate(config)
    sample_dir = output_root / candidate.sample_id
    if sample_dir.exists():
        metadata = validate_sample_directory(sample_dir, commit)
        files = {
            name: {
                "bytes": (sample_dir / name).stat().st_size,
                "sha256": sha256_file(sample_dir / name),
            }
            for name in sorted(EXPECTED_FILES)
        }
        state = "verified-existing"
        media_validation: dict[str, Any] = {"valid": True, "resume_check": True}
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        client = s3_client(profile, region)
        with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-") as temporary:
            temp_root = Path(temporary)
            images, source_boxes = load_candidate_source(
                candidate, client=client, temp_root=temp_root
            )
            if any(
                image.width != candidate.source_width
                or image.height != candidate.source_height
                for image in images
            ):
                raise ValueError(
                    "selected source JPEG geometry disagrees with candidate inventory"
                )
            plan = build_corruption_plan(
                candidate.sequence_id,
                candidate.window_start,
                source_boxes,
                candidate.source_width,
                candidate.source_height,
                config,
            )
            plan_metadata = plan.to_metadata()
            _verify_plan_matches_inventory(candidate, plan_metadata)
            base_frames = [resize_rgb(image, config) for image in images]
            scaled_targets = [
                scale_box(
                    box,
                    candidate.source_width,
                    candidate.source_height,
                    candidate.output_width,
                    candidate.output_height,
                )
                for box in source_boxes
            ]
            scaled_inputs: list[Box | None] = [
                None
                if box is None
                else scale_box(
                    box,
                    candidate.source_width,
                    candidate.source_height,
                    candidate.output_width,
                    candidate.output_height,
                )
                for box in plan.input_boxes
            ]
            input_frames, target_frames, union_masks = render_pair_frames(
                base_frames, scaled_inputs, scaled_targets, config
            )
            staged_dir = temp_root / candidate.sample_id
            staged_dir.mkdir()
            input_path = staged_dir / "input_video.mp4"
            target_path = staged_dir / "target_video.mp4"
            encode_mp4(input_frames, input_path, config)
            encode_mp4(target_frames, target_path, config)
            media_validation = validate_decoded_pair(
                input_path,
                target_path,
                input_frames,
                target_frames,
                union_masks,
                codec_tolerance=3,
            )
            (staged_dir / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
            metadata = build_metadata(
                candidate=candidate,
                corruption=plan_metadata,
                commit=commit,
                line_width_pixels=line_width(
                    candidate.output_width, candidate.output_height
                ),
                config=config,
            )
            (staged_dir / "metadata.json").write_bytes(
                canonical_metadata_bytes(metadata)
            )
            validate_sample_directory(staged_dir, commit)
            try:
                os.rename(staged_dir, sample_dir)
            except FileExistsError:
                validate_sample_directory(sample_dir, commit)
            state = "generated"
        files = {
            name: {
                "bytes": (sample_dir / name).stat().st_size,
                "sha256": sha256_file(sample_dir / name),
            }
            for name in sorted(EXPECTED_FILES)
        }
    s3_states: dict[str, str] | None = None
    if (s3_bucket is None) != (s3_prefix is None):
        raise ValueError("s3_bucket and s3_prefix must be supplied together")
    if s3_bucket is not None and s3_prefix is not None:
        client = s3_client(profile, region)
        s3_states = publish_sample_to_s3(
            sample_dir,
            bucket=s3_bucket,
            prefix=s3_prefix,
            client=client,
        )
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.index,
        "sequence_id": candidate.sequence_id,
        "window_start": candidate.window_start,
        "state": state,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "corruption": metadata["optional"]["corruption"],
        "media_validation": media_validation,
        "files": files,
        "s3_states": s3_states,
    }


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None,
    selected_indexes: Sequence[int],
) -> list[Candidate]:
    if num_samples is not None and selected_indexes:
        raise ValueError("--num-samples and --sample-index are mutually exclusive")
    if num_samples is not None:
        if num_samples < 1:
            raise ValueError("--num-samples must be >= 1")
        return list(candidates[:num_samples])
    if selected_indexes:
        if len(set(selected_indexes)) != len(selected_indexes):
            raise ValueError("--sample-index values must be unique")
        if min(selected_indexes) < 0 or max(selected_indexes) >= len(candidates):
            raise ValueError("--sample-index is outside the frozen candidate inventory")
        return [candidates[index] for index in sorted(selected_indexes)]
    return list(candidates)
