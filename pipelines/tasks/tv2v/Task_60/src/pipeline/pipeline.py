"""Deterministic TCOW Rubric MP4/mask conversion to canonical TV2V packages."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from core.base import (
    SampleExistsError,
    TaskSample,
    media_info,
    resolve_clean_commit,
    sample_fingerprint,
    validate_sample,
    write_sample,
)
from src.pipeline.config import (
    DATASET_DIRECTORY,
    MIN_INPUT_FRAMES,
    MIN_TARGET_FRAMES,
    OCCLUSION_BUFFER_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_URI_PREFIX,
    SOURCE_DATASET,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.semantics import (
    SemanticPrompt,
    load_semantic_manifest,
    metadata_semantics,
    render_prompt,
    semantic_from_metadata,
    validate_manifest_coverage,
)


MASK_PATTERN = re.compile(r"^(?P<stem>.+)_(?P<frame>\d+)_(?P<role>[^_]+)$")
OCCLUSION_ROLES = {"occl", "contoccl", "cont"}
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]


class SourceFormatError(ValueError):
    """Raised when a raw TCOW Rubric item cannot support the documented pair."""


@dataclass(frozen=True)
class MaskAnnotation:
    frame: int
    role: str
    relative_path: str


@dataclass(frozen=True)
class Candidate:
    source_path: Path
    source_relative_path: str
    source_uri: str
    scene: str
    source_id: str
    num_frames: int
    query_keyframe: int
    occlusion_keyframe: int
    reappearance_keyframe: int
    split_frame: int


@dataclass
class GenerationSummary:
    candidates: int = 0
    generated: int = 0
    skipped: int = 0
    failed: int = 0


def _parse_masks(video_path: Path, raw_root: Path) -> list[MaskAnnotation]:
    masks: list[MaskAnnotation] = []
    for mask_path in sorted(video_path.parent.glob(f"{video_path.stem}_*.png")):
        match = MASK_PATTERN.match(mask_path.stem)
        if not match or match.group("stem") != video_path.stem:
            continue
        masks.append(
            MaskAnnotation(
                frame=int(match.group("frame")),
                role=match.group("role").lower(),
                relative_path=mask_path.relative_to(raw_root).as_posix(),
            )
        )
    return masks


def _candidate_from_video(video_path: Path, raw_root: Path, raw_uri_prefix: str) -> Candidate | None:
    source_media = media_info(video_path)
    num_frames = source_media["num_frames"]
    masks = _parse_masks(video_path, raw_root)
    occlusion_frames = [mask.frame for mask in masks if mask.role in OCCLUSION_ROLES]
    if not occlusion_frames:
        return None
    last_occlusion = max(occlusion_frames)
    prior_query_frames = [mask.frame for mask in masks if mask.role == "query" and mask.frame < last_occlusion]
    if not prior_query_frames:
        return None
    last_prior_query = max(prior_query_frames)
    reappearance_frames = sorted(mask.frame for mask in masks if mask.role == "snitch" and mask.frame > last_occlusion)
    if not reappearance_frames:
        return None
    first_reappearance = reappearance_frames[0]
    split_frame = min(last_occlusion + OCCLUSION_BUFFER_FRAMES, first_reappearance - 1)
    if split_frame < MIN_INPUT_FRAMES or num_frames - split_frame < MIN_TARGET_FRAMES:
        return None
    if not (last_occlusion < split_frame < first_reappearance < num_frames):
        return None
    relative_path = video_path.relative_to(raw_root).as_posix()
    scene = video_path.parent.name
    return Candidate(
        source_path=video_path,
        source_relative_path=relative_path,
        source_uri=f"{raw_uri_prefix.rstrip('/')}/{relative_path}",
        scene=scene,
        source_id=f"{scene}/{video_path.stem}",
        num_frames=num_frames,
        query_keyframe=last_prior_query,
        occlusion_keyframe=last_occlusion,
        reappearance_keyframe=first_reappearance,
        split_frame=split_frame,
    )


def discover_candidates(raw_root: Path, *, raw_uri_prefix: str = RAW_URI_PREFIX) -> list[Candidate]:
    """Return the deterministic, positively mask-evidenced TCOW Rubric candidates."""

    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"TCOW Rubric raw root does not exist: {raw_root}")
    candidates: list[Candidate] = []
    for video_path in sorted(raw_root.rglob("*.mp4"), key=lambda path: path.relative_to(raw_root).as_posix()):
        candidate = _candidate_from_video(video_path, raw_root, raw_uri_prefix)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _encode_clip(source_path: Path, start_frame: int, end_frame: int, destination: Path) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source_path),
        "-map", "0:v:0", "-an",
        "-vf", (
            f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS,"
            "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range=tv,format=yuv420p"
        ),
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-color_range", "tv",
        "-movflags", "+faststart", str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg with libx264 is required on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed for {source_path.name}: {exc.stderr.decode().strip()}") from exc


def _declared_media(measured: Mapping[str, Any], file_name: str) -> dict[str, Any]:
    return {key: (file_name if key == "file" else measured[key]) for key in ("file", "width", "height", "fps", "num_frames")}


def _sample_metadata(
    candidate: Candidate,
    sample_id: str,
    input_media: Mapping[str, Any],
    target_media: Mapping[str, Any],
    semantic: SemanticPrompt,
    producing_commit: str,
) -> dict[str, Any]:
    optional = {
        "semantic_prompt": metadata_semantics(semantic),
        "temporal_split": {
            "source_total_frames": candidate.num_frames,
            "input_source_frame_range": [0, candidate.split_frame - 1],
            "target_source_frame_range": [candidate.split_frame, candidate.num_frames - 1],
        },
        "annotations": {
            "query_keyframe": candidate.query_keyframe,
            "occlusion_keyframe": candidate.occlusion_keyframe,
            "reappearance_keyframe": candidate.reappearance_keyframe,
        },
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": candidate.source_id,
            "uri": candidate.source_uri,
        },
        "media": {
            "input": _declared_media(input_media, "input_video.mp4"),
            "target": _declared_media(target_media, "target_video.mp4"),
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": producing_commit,
        },
        "optional": optional,
        "identity": {},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def _sample_id(position: int) -> str:
    return f"{DATASET_DIRECTORY}_{position:09d}"


def validate_task_sample(
    sample_directory: Path,
    *,
    expected_commit: str | None = None,
    expected_candidate: Candidate | None = None,
) -> None:
    """Validate the four-file contract and the Task_60 temporal evidence invariants."""

    measured = validate_sample(sample_directory, expected_commit=expected_commit)
    metadata = json.loads((Path(sample_directory) / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("task") != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise SourceFormatError(f"{sample_directory}: task identity is not Task_60")
    pipeline = metadata.get("pipeline", {})
    if pipeline.get("name") != PIPELINE_NAME or pipeline.get("version") != PIPELINE_VERSION:
        raise SourceFormatError(f"{sample_directory}: pipeline name/version is not current")
    source = metadata.get("source", {})
    if source.get("dataset") != SOURCE_DATASET or source.get("split") != SOURCE_SPLIT:
        raise SourceFormatError(f"{sample_directory}: source dataset/split is not current")
    try:
        semantic = semantic_from_metadata(metadata.get("optional", {}).get("semantic_prompt"))
    except ValueError as exc:
        raise SourceFormatError(f"{sample_directory}: missing or invalid semantic prompt metadata") from exc
    expected_semantic = load_semantic_manifest().get(semantic.source_relative_path)
    if expected_semantic != semantic:
        raise SourceFormatError(f"{sample_directory}: semantic prompt is not the committed source record")
    source_uri = source.get("uri")
    if not isinstance(source_uri, str) or not source_uri.rstrip("/").endswith(f"/{semantic.source_relative_path}"):
        raise SourceFormatError(f"{sample_directory}: semantic prompt source does not match metadata.source.uri")
    prompt = (Path(sample_directory) / "prompt.txt").read_text(encoding="utf-8").strip()
    if prompt != render_prompt(semantic):
        raise SourceFormatError(f"{sample_directory}: prompt does not match its semantic prompt metadata")
    split = metadata.get("optional", {}).get("temporal_split", {})
    annotations = metadata.get("optional", {}).get("annotations", {})
    try:
        total = int(split["source_total_frames"])
        input_range = split["input_source_frame_range"]
        target_range = split["target_source_frame_range"]
        occlusion = int(annotations["occlusion_keyframe"])
        query = int(annotations["query_keyframe"])
        reappearance = int(annotations["reappearance_keyframe"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SourceFormatError(f"{sample_directory}: missing Task_60 temporal metadata") from exc
    if input_range != [0, int(input_range[1])] or target_range != [int(target_range[0]), total - 1]:
        raise SourceFormatError(f"{sample_directory}: temporal ranges are malformed")
    split_frame = target_range[0]
    if input_range[1] + 1 != split_frame or split_frame + measured["target"]["num_frames"] != total:
        raise SourceFormatError(f"{sample_directory}: video counts do not agree with source temporal ranges")
    if measured["input"]["num_frames"] != split_frame:
        raise SourceFormatError(f"{sample_directory}: input frame count does not equal its source range")
    if not (0 <= query < occlusion < split_frame < reappearance < total):
        raise SourceFormatError(f"{sample_directory}: split is not between occlusion and reappearance evidence")
    if (measured["input"]["width"], measured["input"]["height"], measured["input"]["fps"]) != (
        measured["target"]["width"], measured["target"]["height"], measured["target"]["fps"],
    ):
        raise SourceFormatError(f"{sample_directory}: continuation clips must share geometry and frame rate")
    if expected_candidate is not None:
        expected_source = {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": expected_candidate.source_id,
            "uri": expected_candidate.source_uri,
        }
        expected_temporal = {
            "source_total_frames": expected_candidate.num_frames,
            "input_source_frame_range": [0, expected_candidate.split_frame - 1],
            "target_source_frame_range": [
                expected_candidate.split_frame,
                expected_candidate.num_frames - 1,
            ],
        }
        expected_annotations = {
            "query_keyframe": expected_candidate.query_keyframe,
            "occlusion_keyframe": expected_candidate.occlusion_keyframe,
            "reappearance_keyframe": expected_candidate.reappearance_keyframe,
        }
        if source != expected_source:
            raise SourceFormatError(
                f"{sample_directory}: resume source does not match its deterministic position"
            )
        if semantic.source_relative_path != expected_candidate.source_relative_path:
            raise SourceFormatError(
                f"{sample_directory}: resume semantics do not match its deterministic position"
            )
        if split != expected_temporal or annotations != expected_annotations:
            raise SourceFormatError(
                f"{sample_directory}: resume temporal facts do not match its deterministic position"
            )


def generate(
    raw_root: Path,
    output_root: Path,
    *,
    raw_uri_prefix: str = RAW_URI_PREFIX,
    num_samples: int | None = None,
    candidate_indices: Sequence[int] | None = None,
    fail_fast: bool = False,
    repository_root: Path = REPOSITORY_ROOT,
) -> GenerationSummary:
    """Build deterministic TCOW Rubric packages and safely resume valid output."""

    producing_commit = resolve_clean_commit(repository_root)
    candidates = discover_candidates(raw_root, raw_uri_prefix=raw_uri_prefix)
    semantic_prompts = load_semantic_manifest()
    validate_manifest_coverage(
        (candidate.source_relative_path for candidate in candidates), semantic_prompts
    )
    if num_samples is not None and candidate_indices is not None:
        raise ValueError("--num-samples and --candidate-indices cannot be used together")
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("--num-samples must be a positive integer")
        selected = list(enumerate(candidates[:num_samples], start=1))
    elif candidate_indices is not None:
        requested = list(candidate_indices)
        if not requested or any(index <= 0 for index in requested) or len(set(requested)) != len(requested):
            raise ValueError("--candidate-indices must be a non-empty list of unique positive indices")
        unavailable = [index for index in requested if index > len(candidates)]
        if unavailable:
            raise ValueError(f"candidate indices out of range 1..{len(candidates)}: {unavailable}")
        requested_set = set(requested)
        selected = [(position, candidate) for position, candidate in enumerate(candidates, start=1) if position in requested_set]
    else:
        selected = list(enumerate(candidates, start=1))
    dataset_root = Path(output_root) / DATASET_DIRECTORY
    summary = GenerationSummary(candidates=len(selected))
    for position, candidate in selected:
        sample_id = _sample_id(position)
        output_directory = dataset_root / sample_id
        if output_directory.exists():
            try:
                validate_task_sample(
                    output_directory,
                    expected_commit=producing_commit,
                    expected_candidate=candidate,
                )
            except Exception as exc:
                raise SampleExistsError(
                    "existing sample is invalid or belongs to another producing commit; "
                    f"refusing to overwrite it: {output_directory} ({exc})"
                ) from exc
            else:
                summary.skipped += 1
                continue
        try:
            with tempfile.TemporaryDirectory(prefix="task60-tcow-") as temporary_root:
                temporary_root_path = Path(temporary_root)
                input_path = temporary_root_path / "input_video.mp4"
                target_path = temporary_root_path / "target_video.mp4"
                _encode_clip(candidate.source_path, 0, candidate.split_frame, input_path)
                _encode_clip(candidate.source_path, candidate.split_frame, candidate.num_frames, target_path)
                semantic = semantic_prompts[candidate.source_relative_path]
                metadata = _sample_metadata(
                    candidate,
                    sample_id,
                    media_info(input_path),
                    media_info(target_path),
                    semantic,
                    producing_commit,
                )
                write_sample(
                    TaskSample(
                        prompt=render_prompt(semantic),
                        input_video=input_path,
                        target_video=target_path,
                        metadata=metadata,
                    ),
                    output_directory,
                )
            validate_task_sample(
                output_directory,
                expected_commit=producing_commit,
                expected_candidate=candidate,
            )
            summary.generated += 1
        except Exception:
            summary.failed += 1
            if fail_fast:
                raise
    return summary
