from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

from core.base import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate
from .video import (
    decoded_frame_hashes,
    encode_pair,
    probe_video,
    validate_normalized_probe,
)


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def prompt_for_candidate(
    candidate: Candidate, config: PipelineConfig = DEFAULT_CONFIG
) -> str:
    sentence = candidate.sentence
    if not sentence.strip():
        raise ValueError("candidate English sentence is empty")
    return (
        "English sentence to sign:\n"
        f"{sentence}\n\n"
        f"{config.prompt_instruction}"
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidates(path: str | Path) -> tuple[list[Candidate], str]:
    body = Path(path).read_bytes()
    payload = json.loads(body)
    if payload.get("schema_version") != "task586-candidate-inventory/1":
        raise ValueError("unsupported candidate inventory")
    candidates = [Candidate.from_dict(row) for row in payload["candidates"]]
    if [candidate.index for candidate in candidates] != list(range(len(candidates))):
        raise ValueError("candidate inventory indexes are not contiguous")
    return candidates, hashlib.sha256(body).hexdigest()


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None,
    selected_indexes: Iterable[int],
) -> list[Candidate]:
    indexes = sorted(set(int(index) for index in selected_indexes))
    if num_samples is not None and indexes:
        raise ValueError("--num-samples and --sample-index are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        return candidates[:num_samples]
    if not indexes:
        return list(candidates)
    if indexes[0] < 0 or indexes[-1] >= len(candidates):
        raise ValueError("selected candidate index is outside the inventory")
    return [candidates[index] for index in indexes]


def load_source_inventory(path: str | Path) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    body = Path(path).read_bytes()
    payload = json.loads(body)
    if payload.get("schema_version") != "task586-source-inventory/1":
        raise ValueError("unsupported source inventory")
    result = {}
    for row in payload["sources"]:
        key = (str(row["split"]), str(row["video_id"]))
        prior = result.setdefault(key, row)
        if prior != row:
            raise ValueError(f"conflicting staged source records: {key}")
    return result, hashlib.sha256(body).hexdigest()


def source_uri(source: dict[str, Any]) -> str:
    return (
        f"{source['s3_uri']}?versionId="
        f"{urllib.parse.quote(str(source['version_id']))}"
    )


def expected_optional(
    candidate: Candidate,
    source: dict[str, Any],
    *,
    candidate_inventory_sha256: str,
    source_inventory_sha256: str,
) -> dict[str, Any]:
    return {
        "realigned_interval": {
            "start_seconds": candidate.start_seconds,
            "end_seconds": candidate.end_seconds,
        },
        "sentence_id": candidate.sentence_id,
        "sentence_name": candidate.sentence_name,
        "english_translation": candidate.sentence,
        "target_frames": candidate.target_frames,
        "split_frame": candidate.split_frame,
        "input_frames": candidate.input_frames,
        "suffix_rule": "decoded frames target[split_frame:]",
        "annotation": {
            "uri": candidate.annotation_s3_uri,
            "version_id": candidate.annotation_version_id,
            "sha256": candidate.annotation_sha256,
        },
        "continuous_source": {
            "uri": source["s3_uri"],
            "version_id": source["version_id"],
            "sha256": source["sha256"],
            "size": source["size"],
            "upstream_archive_path": candidate.source_archive_path,
            "upstream_archive_size": candidate.source_archive_size,
            "upstream_archive_git_oid": candidate.source_archive_git_oid,
            "upstream_member": candidate.source_member,
            "upstream_member_size": candidate.source_member_size,
            "upstream_member_crc32": candidate.source_member_crc32,
        },
        "candidate_inventory_sha256": candidate_inventory_sha256,
        "source_inventory_sha256": source_inventory_sha256,
    }


def build_metadata(
    candidate: Candidate,
    source: dict[str, Any],
    *,
    commit: str,
    input_probe,
    target_probe,
    candidate_inventory_sha256: str,
    source_inventory_sha256: str,
    config: PipelineConfig,
) -> dict[str, Any]:
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.source_dataset,
            "split": candidate.split,
            "sample_id": candidate.sentence_name,
            "uri": source_uri(source),
        },
        "media": {
            "input": input_probe.media_dict("input_video.mp4"),
            "target": target_probe.media_dict("target_video.mp4"),
        },
        "pipeline": {
            "name": config.task_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": expected_optional(
            candidate,
            source,
            candidate_inventory_sha256=candidate_inventory_sha256,
            source_inventory_sha256=source_inventory_sha256,
        ),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_sample_dir(
    root: str | Path,
    *,
    candidate: Candidate,
    source: dict[str, Any],
    expected_commit: str,
    candidate_inventory_sha256: str,
    source_inventory_sha256: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(root)
    if {item.name for item in root.iterdir()} != CANONICAL_FILES:
        raise ValueError(f"sample has noncanonical files: {root}")
    expected_prompt = prompt_for_candidate(candidate, config)
    if (root / "prompt.txt").read_bytes() != expected_prompt.encode("utf-8"):
        raise ValueError("Prompt bytes mismatch")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("task identity mismatch")
    if metadata["source"] != {
        "dataset": config.source_dataset,
        "split": candidate.split,
        "sample_id": candidate.sentence_name,
        "uri": source_uri(source),
    }:
        raise ValueError("source identity mismatch")
    if metadata["pipeline"] != {
        "name": config.task_name,
        "version": config.pipeline_version,
        "commit": expected_commit,
    }:
        raise ValueError("pipeline provenance mismatch")
    if metadata["optional"] != expected_optional(
        candidate,
        source,
        candidate_inventory_sha256=candidate_inventory_sha256,
        source_inventory_sha256=source_inventory_sha256,
    ):
        raise ValueError("task-specific metadata mismatch")
    input_probe = probe_video(root / "input_video.mp4")
    target_probe = probe_video(root / "target_video.mp4")
    validate_normalized_probe(
        input_probe, expected_frames=candidate.input_frames, config=config
    )
    validate_normalized_probe(
        target_probe, expected_frames=candidate.target_frames, config=config
    )
    if metadata["media"] != {
        "input": input_probe.media_dict("input_video.mp4"),
        "target": target_probe.media_dict("target_video.mp4"),
    }:
        raise ValueError("metadata media probe mismatch")
    if decoded_frame_hashes(
        root / "target_video.mp4", start_frame=candidate.split_frame
    ) != decoded_frame_hashes(root / "input_video.mp4"):
        raise ValueError("Input is not the exact decoded Target suffix")
    files = {
        name: {
            "size": (root / name).stat().st_size,
            "sha256": sha256_file(root / name),
        }
        for name in sorted(CANONICAL_FILES)
    }
    return {
        "sample_id": root.name,
        "index": candidate.index,
        "split": candidate.split,
        "video_id": candidate.video_id,
        "sentence_name": candidate.sentence_name,
        "target_frames": candidate.target_frames,
        "input_frames": candidate.input_frames,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    source: dict[str, Any],
    source_path: str | Path,
    output_root: str | Path,
    commit: str,
    candidate_inventory_sha256: str,
    source_inventory_sha256: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    sample_dir = output_root / candidate.sample_id
    if sample_dir.exists():
        result = validate_sample_dir(
            sample_dir,
            candidate=candidate,
            source=source,
            expected_commit=commit,
            candidate_inventory_sha256=candidate_inventory_sha256,
            source_inventory_sha256=source_inventory_sha256,
            config=config,
        )
        return {"state": "verified-existing", **result}
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root))
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        input_probe, target_probe = encode_pair(
            source_path,
            start_seconds=candidate.start_seconds,
            target_frames=candidate.target_frames,
            split_frame=candidate.split_frame,
            input_path=stage / "input_video.mp4",
            target_path=stage / "target_video.mp4",
            config=config,
        )
        (stage / "prompt.txt").write_bytes(
            prompt_for_candidate(candidate, config).encode("utf-8")
        )
        metadata = build_metadata(
            candidate,
            source,
            commit=commit,
            input_probe=input_probe,
            target_probe=target_probe,
            candidate_inventory_sha256=candidate_inventory_sha256,
            source_inventory_sha256=source_inventory_sha256,
            config=config,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage,
            candidate=candidate,
            source=source,
            expected_commit=commit,
            candidate_inventory_sha256=candidate_inventory_sha256,
            source_inventory_sha256=source_inventory_sha256,
            config=config,
        )
        if sample_dir.exists():
            raise FileExistsError(f"refusing to overwrite {sample_dir}")
        os.rename(stage, sample_dir)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)
