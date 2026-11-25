"""Task 365 four-file generation and independent sample validation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .annotations import Candidate, canonical_sha256, sha256_file
from .config import DEFAULT_CONFIG, PipelineConfig
from .video import audit_pair, encode_input, encode_target, render_action_card

CANONICAL_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def _load_source_inventory(
    path: str | Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], str | None]:
    if path is None:
        return {}, {}, None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task-365-source-inventory/1":
        raise ValueError("source inventory schema is not canonical")
    if payload.get("task") != {
        "id": "Task_365",
        "name": "clip_action_recognition_overlay",
    }:
        raise ValueError("source inventory task identity is invalid")
    digest = payload.get("source_inventory_sha256")
    digest_input = dict(payload)
    digest_input.pop("source_inventory_sha256", None)
    if not isinstance(digest, str) or digest != canonical_sha256(digest_input):
        raise ValueError("source inventory digest is invalid")
    video_rows, annotation_rows = payload.get("videos"), payload.get("annotations")
    if not isinstance(video_rows, list) or not isinstance(annotation_rows, list):
        raise ValueError("source inventory must contain videos and annotations lists")
    required = {
        "uri",
        "version_id",
        "etag",
        "sha256",
        "size_bytes",
        "server_side_encryption",
        "owner_tag",
    }
    videos: dict[str, dict[str, Any]] = {}
    for item in video_rows:
        if not isinstance(item, dict) or not isinstance(item.get("video_id"), str):
            raise ValueError("source inventory contains an invalid video record")
        video_id = item["video_id"]
        if not (required | {"video_id"}).issubset(item) or video_id in videos:
            raise ValueError("source inventory video record is incomplete/duplicate")
        videos[video_id] = item
    annotations: dict[str, dict[str, Any]] = {}
    for item in annotation_rows:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError("source inventory contains an invalid annotation record")
        name = item["name"]
        if not (required | {"name"}).issubset(item) or name in annotations:
            raise ValueError("source inventory annotation record is incomplete/duplicate")
        annotations[name] = item
    return videos, annotations, digest


def _validate_existing(
    sample_root: Path,
    *,
    expected_commit: str,
    config: PipelineConfig,
    candidate: Candidate | None = None,
) -> dict[str, Any]:
    names = sorted(path.name for path in sample_root.iterdir() if path.is_file())
    if names != sorted(CANONICAL_FILES):
        raise ValueError(f"existing sample is incomplete: {sample_root}")
    metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    optional = metadata.get("optional", {})
    if (
        metadata.get("task")
        != {"id": config.task_id, "name": config.task_name, "modality": "v2v"}
        or metadata.get("source", {}).get("dataset") != config.source_dataset
        or metadata.get("pipeline", {}).get("name") != config.task_name
        or metadata["pipeline"].get("version") != config.pipeline_version
        or optional.get("prompt") != config.prompt
    ):
        raise ValueError(f"existing sample task identity differs: {sample_root}")
    if candidate is not None and (
        metadata["source"].get("split") != candidate.split
        or metadata["source"].get("sample_id") != candidate.video_id
        or metadata["source"].get("uri")
        != config.source_video_uri(candidate.video_id)
        or optional.get("candidate_index") != candidate.index
        or optional.get("source_candidate_index") != candidate.source_index
        or optional.get("class_id") != candidate.class_id
        or optional.get("label") != candidate.label
        or optional.get("template") != candidate.template
        or optional.get("placeholders") != list(candidate.placeholders)
        or optional.get("overlay", {}).get("action_text") != candidate.label
    ):
        raise ValueError(f"existing sample candidate identity differs: {sample_root}")
    if (sample_root / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("existing Prompt bytes differ")
    audit_pair(
        sample_root / "input_video.mp4",
        sample_root / "target_video.mp4",
        metadata["optional"]["overlay"]["encoded_support_bbox"],
        config=config,
    )
    return {"status": "verified-existing", "sample_id": sample_root.name}


def generate_sample(
    candidate: Candidate,
    *,
    raw_root: str | Path,
    output_root: str | Path,
    expected_commit: str,
    source_inventory: str | Path | None = None,
    annotation_sha256: dict[str, str] | None = None,
    formal: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    if len(expected_commit) != 40 or any(character not in "0123456789abcdef" for character in expected_commit):
        raise ValueError("expected_commit must be a full lowercase SHA")
    raw = Path(raw_root)
    source_path = raw / candidate.source_relative_path
    if not source_path.is_file() or source_path.is_symlink():
        raise FileNotFoundError(source_path)
    output = Path(output_root)
    sample_id = candidate.sample_id(config)
    sample_root = output / sample_id
    if sample_root.exists():
        if not sample_root.is_dir() or sample_root.is_symlink():
            raise ValueError(f"sample path is not a safe directory: {sample_root}")
        return _validate_existing(
            sample_root,
            candidate=candidate,
            expected_commit=expected_commit,
            config=config,
        )
    inventory, annotation_inventory, _ = _load_source_inventory(
        source_inventory
    )
    source_sha = sha256_file(source_path)
    source_size = source_path.stat().st_size
    source_record = inventory.get(candidate.video_id)
    if formal and source_record is None:
        raise ValueError("formal generation requires an immutable source record")
    if source_record is not None and (
        source_record["sha256"] != source_sha
        or int(source_record["size_bytes"]) != source_size
        or source_record["uri"] != config.source_video_uri(candidate.video_id)
        or not source_record["version_id"]
        or not source_record["etag"]
        or source_record["server_side_encryption"] != "AES256"
        or source_record["owner_tag"] != "task-owner"
    ):
        raise ValueError("local source bytes differ from immutable source inventory")
    expected_annotations = {"labels.json", "train.json", "validation.json"}
    if annotation_sha256 is not None and set(annotation_sha256) != expected_annotations:
        raise ValueError("annotation hashes must cover the exact frozen source set")
    if formal:
        if annotation_sha256 is None or set(annotation_inventory) != expected_annotations:
            raise ValueError("formal generation requires all immutable annotation records")
        for name in sorted(expected_annotations):
            record = annotation_inventory[name]
            if (
                record["uri"] != config.annotation_uri(name)
                or record["sha256"] != annotation_sha256[name]
                or int(record["size_bytes"]) <= 0
                or not record["version_id"]
                or not record["etag"]
                or record["server_side_encryption"] != "AES256"
                or record["owner_tag"] != "task-owner"
            ):
                raise ValueError("annotation source inventory differs from the frozen census")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{sample_id}-", dir=output) as temporary:
        temp_root = Path(temporary) / sample_id
        temp_root.mkdir()
        input_path = temp_root / "input_video.mp4"
        target_path = temp_root / "target_video.mp4"
        overlay_path = Path(temporary) / "overlay.png"
        source_probe, input_probe = encode_input(source_path, input_path, config=config)
        overlay = render_action_card(
            candidate.label,
            width=input_probe.width,
            height=input_probe.height,
            destination=overlay_path,
            config=config,
        )
        target_probe = encode_target(input_path, overlay_path, target_path, config=config)
        pair_audit = audit_pair(
            input_path,
            target_path,
            overlay["encoded_support_bbox"],
            config=config,
        )
        (temp_root / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
        source_uri = (
            source_record["uri"]
            if source_record is not None
            else config.source_video_uri(candidate.video_id)
        )
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {
                "id": config.task_id,
                "name": config.task_name,
                "modality": "v2v",
            },
            "source": {
                "dataset": config.source_dataset,
                "split": candidate.split,
                "sample_id": candidate.video_id,
                "uri": source_uri,
            },
            "media": {
                "input": input_probe.media_dict("input_video.mp4"),
                "target": target_probe.media_dict("target_video.mp4"),
            },
            "pipeline": {
                "name": config.task_name,
                "version": config.pipeline_version,
                "commit": expected_commit,
            },
            "optional": {
                "candidate_index": candidate.index,
                "source_candidate_index": candidate.source_index,
                "class_id": candidate.class_id,
                "label": candidate.label,
                "template": candidate.template,
                "placeholders": list(candidate.placeholders),
                "prompt": config.prompt,
                "source_video": {
                    "sha256": source_sha,
                    "size_bytes": source_size,
                    "version_id": source_record["version_id"] if source_record else None,
                    "etag": source_record["etag"] if source_record else None,
                    "server_side_encryption": (
                        source_record["server_side_encryption"] if source_record else None
                    ),
                    "owner_tag": source_record["owner_tag"] if source_record else None,
                    "width": source_probe.width,
                    "height": source_probe.height,
                    "fps": source_probe.fps,
                    "num_frames": source_probe.num_frames,
                    "duration_seconds": source_probe.duration_seconds,
                },
                "source_annotations": {
                    name: {
                        "uri": config.annotation_uri(name),
                        "sha256": digest,
                        "size_bytes": (
                            int(annotation_inventory[name]["size_bytes"])
                            if name in annotation_inventory
                            else None
                        ),
                        "version_id": (
                            annotation_inventory[name]["version_id"]
                            if name in annotation_inventory
                            else None
                        ),
                        "etag": (
                            annotation_inventory[name]["etag"]
                            if name in annotation_inventory
                            else None
                        ),
                    }
                    for name, digest in sorted((annotation_sha256 or {}).items())
                },
                "normalization": {
                    "operation": (
                        "frame-order-preserving-12fps-timestamp-normalization-and-"
                        "right-bottom-even-padding"
                    ),
                    "padded_width_pixels": input_probe.width - source_probe.width,
                    "padded_height_pixels": input_probe.height - source_probe.height,
                    "audio_removed": True,
                },
                "overlay": overlay,
                "pair_audit": pair_audit,
                "output_sha256": {
                    "input_video.mp4": sha256_file(input_path),
                    "target_video.mp4": sha256_file(target_path),
                    "prompt.txt": sha256_file(temp_root / "prompt.txt"),
                },
            },
            "identity": {"sample_fingerprint": "0" * 64},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=expected_commit,
            require_1_2=True,
        )
        metadata_path = temp_root / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for name in CANONICAL_FILES:
            if not (temp_root / name).is_file() or (temp_root / name).stat().st_size <= 0:
                raise ValueError(f"generated sample is missing {name}")
        os.replace(temp_root, sample_root)
    return {
        "status": "generated",
        "sample_id": sample_id,
        "source_video_id": candidate.video_id,
        "input_sha256": sha256_file(sample_root / "input_video.mp4"),
        "target_sha256": sha256_file(sample_root / "target_video.mp4"),
    }


def audit_sample(
    sample_root: str | Path,
    *,
    expected_commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(sample_root)
    result = _validate_existing(root, expected_commit=expected_commit, config=config)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    hashes = metadata["optional"]["output_sha256"]
    for name in ("input_video.mp4", "target_video.mp4", "prompt.txt"):
        if sha256_file(root / name) != hashes[name]:
            raise ValueError(f"{root.name}: output hash drift for {name}")
    return {**result, "status": "valid", "fingerprint": metadata["identity"]["sample_fingerprint"]}
