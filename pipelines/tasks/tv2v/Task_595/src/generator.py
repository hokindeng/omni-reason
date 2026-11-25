"""Task 595 source-row to canonical four-file sample generation."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)
from src import config
from src.container import MANIM_IMAGE, PLATFORM, render_scene
from src.files import sha256_file, validate_sample_directory
from src.media import (
    compare_boundary_frames,
    decoded_hashes_at,
    inspect_video,
    split_frame_from_seconds,
    split_video_by_decoded_frames,
    validate_boundary_similarity,
)
from src.source import PROMPT_POLICY, Candidate, extract_python, inspect_row, load_rows, source_census
from src.text_first import (
    ORDER_POLICY,
    parse_text_phase_end_seconds,
    transform_text_first_math_second,
)


EXPECTED_SOURCE_ROWS = 6023
EXPECTED_STATIC_CANDIDATES = 1984


def verify_source(path: Path) -> None:
    if path.stat().st_size != config.SOURCE_BYTES:
        raise ValueError("source JSONL byte count mismatch")
    if sha256_file(path) != config.SOURCE_SHA256:
        raise ValueError("source JSONL SHA-256 mismatch")


def _condition_key(prompt_bytes: bytes, input_sequence_sha256: str) -> str:
    return hashlib.sha256(prompt_bytes + b"\0" + input_sequence_sha256.encode("ascii")).hexdigest()


def _validate_media_contract(media: OrderedDict, facts: dict[str, Any]) -> None:
    if (media["width"], media["height"], media["fps"]) != (
        config.MANIM_WIDTH,
        config.MANIM_HEIGHT,
        float(config.MANIM_FPS),
    ):
        raise ValueError("packaged media dimensions or FPS differ from the contract")
    if facts["codec"] != "h264" or facts["pixel_format"] != "yuv420p":
        raise ValueError("packaged video must be H.264/yuv420p")
    if facts["audio_streams"] != 0:
        raise ValueError("audio is forbidden")
    if facts["unique_decoded_frames"] < 2:
        raise ValueError("video has no visible temporal change")
    if facts["nonblank_frame_fraction"] < 0.5:
        raise ValueError("more than half of the decoded frames are blank")


def _build_metadata(
    *,
    candidate: Candidate,
    commit: str,
    input_media: OrderedDict,
    target_media: OrderedDict,
    input_facts: dict[str, Any],
    target_facts: dict[str, Any],
    render_order: dict[str, Any],
    split: dict[str, Any],
    artifacts: dict[str, str],
) -> OrderedDict:
    sample = config.sample_id(candidate.row_index)
    prompt_bytes = candidate.prompt.encode("utf-8")
    optional = OrderedDict(
        [
            ("candidate_index", candidate.row_index),
            ("prompt_policy", PROMPT_POLICY),
            (
                "source_binding",
                OrderedDict(
                    [
                        ("dataset_revision", config.SOURCE_REVISION),
                        ("source_file", config.SOURCE_FILE),
                        ("source_file_bytes", config.SOURCE_BYTES),
                        ("source_file_sha256", config.SOURCE_SHA256),
                        ("raw_version_id", config.SOURCE_VERSION_ID),
                        ("row_index", candidate.row_index),
                        ("row_sha256", candidate.row_sha256),
                        ("human_sha256", candidate.human_sha256),
                        ("assistant_code_sha256", candidate.assistant_code_sha256),
                        ("scene_class", candidate.scene_class),
                        (
                            "prompt_transformations",
                            [item.to_dict() for item in candidate.prompt_transformations],
                        ),
                    ]
                ),
            ),
            (
                "render",
                OrderedDict(
                    [
                        ("container_image", MANIM_IMAGE),
                        ("platform", PLATFORM),
                        ("manim_version", "0.19.0"),
                        ("renderer", "cairo"),
                        ("width", config.MANIM_WIDTH),
                        ("height", config.MANIM_HEIGHT),
                        ("fps", config.MANIM_FPS),
                        ("network", "none"),
                        ("read_only_root", True),
                    ]
                ),
            ),
            ("render_order", OrderedDict(render_order.items())),
            ("split", OrderedDict(split.items())),
            (
                "decoded_media",
                OrderedDict([("input", input_facts), ("target", target_facts)]),
            ),
            (
                "condition_key_sha256",
                _condition_key(prompt_bytes, input_facts["decoded_sequence_sha256"]),
            ),
            ("artifact_sha256", OrderedDict(artifacts.items())),
            (
                "reproducibility",
                OrderedDict(
                    [
                        ("identity", "D0-verified"),
                        ("semantic", "D1-target"),
                        ("frame", "D2-not-claimed-across-runtimes"),
                        ("byte", "D3-not-claimed-across-runtimes"),
                    ]
                ),
            ),
        ]
    )
    metadata: OrderedDict[str, Any] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", sample),
            (
                "task",
                OrderedDict(
                    [("id", config.TASK_ID), ("name", config.TASK_NAME), ("modality", "v2v")]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", config.SOURCE_DATASET),
                        ("split", "train"),
                        ("sample_id", candidate.candidate_id),
                        ("uri", config.SOURCE_URI),
                    ]
                ),
            ),
            ("media", OrderedDict([("input", input_media), ("target", target_media)])),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", optional),
            ("identity", OrderedDict([("sample_fingerprint", "0" * 64)])),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample, expected_commit=commit)
    return metadata


def validate_existing_sample(
    destination: Path,
    *,
    candidate: Candidate,
    expected_commit: str,
) -> OrderedDict:
    metadata = validate_sample_directory(
        destination,
        expected_commit=expected_commit,
        expected_prompt=candidate.prompt,
    )
    binding = metadata["optional"]["source_binding"]
    expected = {
        "row_index": candidate.row_index,
        "row_sha256": candidate.row_sha256,
        "human_sha256": candidate.human_sha256,
        "assistant_code_sha256": candidate.assistant_code_sha256,
        "scene_class": candidate.scene_class,
        "prompt_transformations": [item.to_dict() for item in candidate.prompt_transformations],
        "source_file_sha256": config.SOURCE_SHA256,
        "raw_version_id": config.SOURCE_VERSION_ID,
    }
    for key, value in expected.items():
        if binding.get(key) != value:
            raise ValueError(f"existing sample source binding mismatch: {key}")
    if metadata["source"]["uri"] != config.SOURCE_URI:
        raise ValueError("existing sample canonical Raw URI mismatch")
    if metadata["optional"].get("prompt_policy") != PROMPT_POLICY:
        raise ValueError("existing sample prompt policy mismatch")
    if metadata["optional"].get("render_order", {}).get("policy") != ORDER_POLICY:
        raise ValueError("existing sample render-order policy mismatch")
    for filename in ("input_video.mp4", "target_video.mp4", "prompt.txt"):
        if metadata["optional"]["artifact_sha256"].get(filename) != sha256_file(destination / filename):
            raise ValueError(f"existing sample artifact hash mismatch: {filename}")
    for role in ("input", "target"):
        media, facts = inspect_video(destination / f"{role}_video.mp4")
        if media != metadata["media"][role] or facts != metadata["optional"]["decoded_media"][role]:
            raise ValueError(f"existing sample decoded {role} facts mismatch")
    boundary_similarity = compare_boundary_frames(
        destination / "input_video.mp4",
        destination / "target_video.mp4",
    )
    validate_boundary_similarity(boundary_similarity)
    if metadata["optional"]["split"].get("boundary_similarity") != boundary_similarity:
        raise ValueError("existing sample boundary-similarity facts mismatch")
    return metadata


def generate_candidate(
    *,
    row: object,
    candidate: Candidate,
    output_root: Path,
    commit: str,
    timeout_seconds: int,
    docker_executable: str,
) -> dict[str, Any]:
    sample = config.sample_id(candidate.row_index)
    destination = output_root / sample
    if destination.exists():
        validate_existing_sample(destination, candidate=candidate, expected_commit=commit)
        return {"sample_id": sample, "row_index": candidate.row_index, "status": "resumed-valid-existing"}

    code = extract_python(row["conversations"][2]["value"])
    if code is None:
        raise ValueError("eligible candidate lost its Manim code")
    program = transform_text_first_math_second(code, candidate.scene_class)
    work = Path(tempfile.mkdtemp(prefix=f".t595-{candidate.row_index:06d}-", dir=str(output_root)))
    job_dir = work / "job"
    render_dir = work / "render"
    sample_staging = work / sample
    job_dir.mkdir()
    sample_staging.mkdir()
    try:
        (job_dir / "scene.py").write_bytes(program.code.encode("utf-8"))
        render_result = render_scene(
            job_dir=job_dir,
            render_dir=render_dir,
            scene_class=candidate.scene_class,
            timeout_seconds=timeout_seconds,
            docker_executable=docker_executable,
        )
        input_path = sample_staging / "input_video.mp4"
        target_path = sample_staging / "target_video.mp4"
        marker_seconds = parse_text_phase_end_seconds(render_result.logs)
        split_frame = split_frame_from_seconds(marker_seconds, config.MANIM_FPS)
        plan = split_video_by_decoded_frames(
            render_result.video_path,
            input_path,
            target_path,
            split_frame=split_frame,
        )
        input_media, input_facts = inspect_video(input_path)
        target_media, target_facts = inspect_video(target_path)
        _validate_media_contract(input_media, input_facts)
        _validate_media_contract(target_media, target_facts)
        if input_media["num_frames"] != plan.input_frames or target_media["num_frames"] != plan.target_frames:
            raise ValueError("packaged videos differ from the semantic split plan")
        if input_facts["decoded_sequence_sha256"] == target_facts["decoded_sequence_sha256"]:
            raise ValueError("Input and Target decoded sequences are identical")
        boundary = decoded_hashes_at(
            render_result.video_path,
            [plan.split_frame - 1, plan.split_frame],
        )
        if input_facts["last_frame_rgb_sha256"] != boundary[plan.split_frame - 1]:
            raise ValueError("Input endpoint differs from the authoritative full render")
        if target_facts["first_frame_rgb_sha256"] != boundary[plan.split_frame]:
            raise ValueError("Target start differs from the authoritative full render")
        boundary_similarity = compare_boundary_frames(input_path, target_path)
        validate_boundary_similarity(boundary_similarity)
        (sample_staging / "prompt.txt").write_bytes(candidate.prompt.encode("utf-8"))
        split = {
            "method": "semantic-text-first-boundary",
            "decoded_frames": plan.decoded_frames,
            "split_marker_seconds": marker_seconds,
            "split_frame": plan.split_frame,
            "input_frames": plan.input_frames,
            "target_frames": plan.target_frames,
            "source_full_video_sha256": sha256_file(render_result.video_path),
            "source_input_endpoint_rgb_sha256": boundary[plan.split_frame - 1],
            "source_target_start_rgb_sha256": boundary[plan.split_frame],
            "boundary_similarity": boundary_similarity,
        }
        render_order = {
            "policy": ORDER_POLICY,
            "source_code_sha256": candidate.assistant_code_sha256,
            "transformed_code_sha256": hashlib.sha256(program.code.encode("utf-8")).hexdigest(),
            "text_base_expressions": list(program.text_base_expressions),
            "source_play_calls": program.source_play_calls,
            "text_play_calls": program.text_play_calls,
            "math_play_calls": program.math_play_calls,
        }
        artifacts = {
            name: sha256_file(sample_staging / name)
            for name in ("input_video.mp4", "target_video.mp4", "prompt.txt")
        }
        metadata = _build_metadata(
            candidate=candidate,
            commit=commit,
            input_media=input_media,
            target_media=target_media,
            input_facts=input_facts,
            target_facts=target_facts,
            render_order=render_order,
            split=split,
            artifacts=artifacts,
        )
        (sample_staging / "metadata.json").write_bytes(
            (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        )
        validate_existing_sample(sample_staging, candidate=candidate, expected_commit=commit)
        sample_staging.replace(destination)
        return {"sample_id": sample, "row_index": candidate.row_index, "status": "generated"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def generate_dataset(
    *,
    source_jsonl: Path,
    output_root: Path,
    repository_root: Path,
    candidate_rows: Iterable[int] | None,
    num_samples: int | None,
    timeout_seconds: int,
    docker_executable: str = "docker",
) -> OrderedDict:
    if (candidate_rows is None) == (num_samples is None):
        raise ValueError("choose exactly one of candidate_rows or num_samples")
    verify_source(source_jsonl)
    rows = load_rows(source_jsonl)
    candidates, _ = source_census(rows)
    if len(rows) != EXPECTED_SOURCE_ROWS or len(candidates) != EXPECTED_STATIC_CANDIDATES:
        raise ValueError("frozen source census differs from the reviewed inventory")
    by_row = {candidate.row_index: candidate for candidate in candidates}
    if candidate_rows is not None:
        selected_rows = list(candidate_rows)
    else:
        assert num_samples is not None
        if num_samples <= 0 or num_samples > len(candidates):
            raise ValueError("num_samples is outside the static candidate population")
        selected_rows = [candidate.row_index for candidate in candidates[:num_samples]]
    if not selected_rows or len(selected_rows) != len(set(selected_rows)):
        raise ValueError("candidate rows must be non-empty and unique")
    missing = [row_index for row_index in selected_rows if row_index not in by_row]
    if missing:
        raise ValueError(f"requested rows are not static eligible candidates: {missing}")
    output_root.mkdir(parents=True, exist_ok=True)
    commit = resolve_clean_commit(repository_root)
    results = [
        generate_candidate(
            row=rows[row_index],
            candidate=by_row[row_index],
            output_root=output_root,
            commit=commit,
            timeout_seconds=timeout_seconds,
            docker_executable=docker_executable,
        )
        for row_index in selected_rows
    ]
    return OrderedDict(
        [
            ("task", config.TASK_PREFIX),
            ("pipeline_version", config.PIPELINE_VERSION),
            ("producing_commit", commit),
            ("source_rows", len(rows)),
            ("static_eligible_candidates", len(candidates)),
            ("requested_rows", selected_rows),
            ("results", results),
        ]
    )
