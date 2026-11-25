"""Deterministic complete-census ActivityNet Captions inventory."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Callable

from core.base import canonical_sha256

from .config import ANNOTATION_OBJECTS, DEFAULT_CONFIG, PipelineConfig
from .media import output_frame_count, probe_source
from .models import Candidate, SourceVideo

SPLITS = ("train", "val_1", "val_2")
AMBIGUOUS_SUBJECT = re.compile(
    r"^(?:he|she|they|it|we|you|this|that)\b", re.IGNORECASE,
)
VAGUE_EVENT = re.compile(
    r"\b(?:various|something|stuff|some things?|activities|an? tool|the tool)\b",
    re.IGNORECASE,
)
CAMERA_MOTION_EVENT = re.compile(
    r"\bcamera\b.{0,40}\b(?:pans?|moves?|zooms?|turns?|shifts?)\b", re.IGNORECASE,
)
NON_STANDALONE_EVENT = re.compile(
    r"^more\b|\b(?:then|next|afterwards|later|finally|again|continues?|while)\b"
    r"|\bfollowed by\b",
    re.IGNORECASE,
)
META_VISUAL_EVENT = re.compile(
    r"\b(?:is|are|was|were|can be)\s+(?:seen|shown)\b"
    r"|\b(?:video|screen|logo|credits?|subscribe|title slide)\b",
    re.IGNORECASE,
)
STATIC_STATE_EVENT = re.compile(
    r"^(?:there is|there are)\b"
    r"|\b(?:is|are)\s+(?:standing|sitting|seated|wearing|lying|laying|holding|dressed)\b"
    r"|\b(?:stands?|sits?|wears?|lies?)\b",
    re.IGNORECASE,
)
NON_VISUAL_SPEECH_EVENT = re.compile(
    r"\b(?:talks?|speaks?|explains?|says?|discusses?|narrates?)\b", re.IGNORECASE,
)


def file_sha256(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_sentence(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("annotation sentence must be text")
    normalized = unicodedata.normalize("NFKC", value)
    if any(unicodedata.category(character) in {"Cc", "Cf"}
           and not character.isspace() for character in normalized):
        raise ValueError("annotation sentence contains a control character")
    result = " ".join(normalized.split())
    if not result:
        raise ValueError("annotation sentence is empty after normalization")
    return result


def outward_frame_bounds(start: Decimal, stop: Decimal, fps: int) -> tuple[int, int]:
    if not start.is_finite() or not stop.is_finite() or start < 0 or stop <= start:
        raise ValueError("timestamp interval must be finite and increasing")
    return (
        int((start * fps).to_integral_value(rounding=ROUND_FLOOR)),
        int((stop * fps).to_integral_value(rounding=ROUND_CEILING)),
    )


def annotation_quality_reason(
    sentence: str,
    start: Decimal,
    stop: Decimal,
    annotation_duration: Decimal,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> str | None:
    """Reject captions or intervals that are not useful standalone grounding tasks."""
    target_duration = stop - start
    if target_duration < Decimal(str(config.minimum_target_duration_seconds)):
        return "target-duration-below-2-seconds"
    if target_duration > Decimal(str(config.maximum_target_duration_seconds)):
        return "target-duration-above-120-seconds"
    if target_duration / annotation_duration > Decimal(
        str(config.maximum_target_coverage_ratio)
    ):
        return "target-covers-over-85-percent-of-input"
    if AMBIGUOUS_SUBJECT.search(sentence):
        return "prompt-has-ambiguous-pronoun-subject"
    if VAGUE_EVENT.search(sentence):
        return "prompt-has-vague-event-language"
    if CAMERA_MOTION_EVENT.search(sentence):
        return "prompt-uses-ambiguous-camera-motion"
    if NON_STANDALONE_EVENT.search(sentence):
        return "prompt-depends-on-outside-temporal-context"
    if META_VISUAL_EVENT.search(sentence):
        return "prompt-describes-video-presentation-not-event"
    if STATIC_STATE_EVENT.search(sentence):
        return "prompt-describes-static-state-not-event"
    if NON_VISUAL_SPEECH_EVENT.search(sentence):
        return "prompt-depends-on-discarded-speech"
    return None


def _load_annotation(path: Path, expected_sha256: str) -> dict[str, Any]:
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"annotation hash differs from frozen Raw identity: {path}")
    value = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(value, dict):
        raise ValueError(f"annotation root must be an object: {path}")
    return value


def _source_paths(raw_root: Path) -> dict[str, tuple[Path, str]]:
    directory = raw_root / "Source_Quality_Videos"
    if not directory.is_dir():
        raise ValueError(f"missing staged Source_Quality_Videos directory: {directory}")
    result: dict[str, tuple[Path, str]] = {}
    for path in sorted(directory.iterdir(), key=lambda item: item.name.encode("utf-8")):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".mp4":
            continue
        if not path.stem.startswith("v_") or Path(path.stem).name != path.stem:
            raise ValueError(f"unsafe source name: {path.name}")
        if path.stem in result:
            raise ValueError(f"duplicate source video ID: {path.stem}")
        result[path.stem] = (path, f"Source_Quality_Videos/{path.name}")
    return result


def _source_reason(source: SourceVideo, config: PipelineConfig) -> str | None:
    if source.fps < config.minimum_source_fps:
        return "source-fps-below-12"
    if source.width % 2 or source.height % 2:
        return "source-geometry-not-even"
    if source.duration_seconds < config.minimum_source_duration_seconds:
        return "source-too-short-for-temporal-grounding"
    if source.duration_seconds > config.maximum_source_duration_seconds:
        return "source-too-long"
    return None


def build_inventory(
    annotation_root: str | Path, raw_root: str | Path, source_manifest: str | Path, *,
    config: PipelineConfig = DEFAULT_CONFIG,
    probe_fn: Callable[..., SourceVideo] = probe_source,
) -> dict[str, Any]:
    config.validate()
    manifest = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
    manifest_digest = manifest.get("manifest_sha256")
    if (
        manifest.get("schema_version") != "task345-source-quality-raw-manifest/1"
        or manifest.get("valid") is not True
        or manifest.get("upstream", {}).get("revision") != config.source_quality_revision
        or manifest.get("upstream", {}).get("metadata_sha256")
        != config.source_quality_metadata_sha256
        or manifest_digest != canonical_sha256({
            key: value for key, value in manifest.items() if key != "manifest_sha256"
        })
    ):
        raise ValueError("source-quality Raw manifest is invalid")
    source_bindings = {item["video_id"]: item for item in manifest["objects"]}
    if len(source_bindings) != manifest.get("object_count"):
        raise ValueError("source-quality Raw manifest contains duplicate video IDs")
    annotations: dict[str, dict[str, Any]] = {}
    for item in ANNOTATION_OBJECTS:
        annotations[Path(item.relative_name).stem] = _load_annotation(
            Path(annotation_root) / item.relative_name, item.sha256
        )
    row_count = 0
    annotated_ids: set[str] = set()
    for split in SPLITS:
        for video_id, record in annotations[split].items():
            if not isinstance(record, dict) or set(record) != {"duration", "timestamps", "sentences"}:
                raise ValueError(f"unexpected annotation fields: {split}:{video_id}")
            timestamps, sentences = record["timestamps"], record["sentences"]
            if not isinstance(timestamps, list) or not isinstance(sentences, list) or len(timestamps) != len(sentences):
                raise ValueError(f"unaligned annotation arrays: {split}:{video_id}")
            row_count += len(sentences)
            annotated_ids.add(video_id)
    if row_count != config.expected_annotation_rows or len(annotated_ids) != config.expected_annotated_videos:
        raise ValueError("annotation census differs from frozen Raw census")
    train_ids = set(annotations["train"])
    validation_ids = set(annotations["val_1"]) | set(annotations["val_2"])
    if train_ids & validation_ids:
        raise ValueError("official train and validation video partitions overlap")

    source_paths = _source_paths(Path(raw_root))
    unexpected_staged = sorted(set(source_paths) - annotated_ids)
    if unexpected_staged:
        raise ValueError(
            f"staged Raw contains {len(unexpected_staged)} unannotated videos"
        )
    if set(source_paths) != set(source_bindings):
        raise ValueError("staged source files differ from the source-quality Raw manifest")
    ordered_video_ids = sorted(source_paths, key=lambda item: item.encode("utf-8"))

    def probe_one(video_id: str) -> tuple[str, SourceVideo | None, str | None]:
        path, relative = source_paths[video_id]
        try:
            source = probe_fn(path, relative_path=relative)
            source.validate()
            reason = _source_reason(source, config)
            return video_id, source if reason is None else None, reason
        except Exception as error:
            return video_id, None, f"source-probe-failed:{type(error).__name__}"

    sources: dict[str, SourceVideo] = {}
    source_failures: dict[str, str] = {
        video_id: "source-quality-not-staged"
        for video_id in annotated_ids - set(source_paths)
    }
    with ThreadPoolExecutor(max_workers=config.inventory_workers) as executor:
        for video_id, source, reason in executor.map(probe_one, ordered_video_ids):
            if source is not None:
                sources[video_id] = source
            else:
                source_failures[video_id] = reason or "source-ineligible"

    accepted: list[Candidate] = []
    rejections: list[dict[str, Any]] = []
    annotation_hashes = {Path(item.relative_name).stem: item.sha256 for item in ANNOTATION_OBJECTS}
    for split in SPLITS:
        for video_id in sorted(annotations[split], key=lambda item: item.encode("utf-8")):
            record = annotations[split][video_id]
            duration = record["duration"]
            timestamps = record["timestamps"]
            sentences = record["sentences"]
            source = sources.get(video_id)
            for annotation_index, (timestamp, raw_sentence) in enumerate(zip(timestamps, sentences)):
                reason = source_failures.get(video_id)
                try:
                    annotation_duration = Decimal(str(duration)) if not isinstance(duration, Decimal) else duration
                    if not annotation_duration.is_finite() or annotation_duration <= 0:
                        raise ValueError("annotation-duration-invalid")
                    if source is not None and abs(float(annotation_duration) - source.duration_seconds) > config.duration_tolerance_seconds:
                        raise ValueError("annotation-source-duration-mismatch")
                    if not isinstance(timestamp, list) or len(timestamp) != 2:
                        raise ValueError("timestamp-shape-invalid")
                    start = timestamp[0] if isinstance(timestamp[0], Decimal) else Decimal(str(timestamp[0]))
                    stop = timestamp[1] if isinstance(timestamp[1], Decimal) else Decimal(str(timestamp[1]))
                    start_frame, stop_frame = outward_frame_bounds(start, stop, config.output_fps)
                    sentence = normalize_sentence(raw_sentence)
                    if stop > annotation_duration:
                        raise ValueError("timestamp-exceeds-annotation-duration")
                    if source is not None:
                        input_frames = output_frame_count(source, config.output_fps)
                        stop_frame = min(stop_frame, input_frames)
                        if start_frame >= input_frames:
                            raise ValueError("timestamp-start-exceeds-decoded-source")
                    if stop_frame - start_frame < config.minimum_target_frames:
                        raise ValueError("target-too-short")
                    quality_reason = annotation_quality_reason(
                        sentence, start, stop, annotation_duration, config=config,
                    )
                    if quality_reason is not None:
                        raise ValueError(quality_reason)
                    if reason is not None:
                        raise ValueError(reason)
                except (ArithmeticError, TypeError, ValueError) as error:
                    rejection_reason = reason or str(error) or type(error).__name__
                    rejections.append({"split": split, "video_id": video_id,
                                       "annotation_index": annotation_index,
                                       "reason": rejection_reason})
                    continue
                assert source is not None
                accepted.append(Candidate(
                    index=len(accepted), split=split, video_id=video_id,
                    annotation_index=annotation_index, sentence=sentence,
                    prompt=config.prompt_prefix + sentence,
                    annotation_start_seconds=float(start), annotation_stop_seconds=float(stop),
                    annotation_duration_seconds=float(annotation_duration),
                    start_frame=start_frame, stop_frame_exclusive=stop_frame,
                    annotation_file=f"{split}.json",
                    annotation_sha256=annotation_hashes[split], source=source,
                    source_s3_key=source_bindings[video_id]["key"],
                    source_s3_version_id=source_bindings[video_id]["version_id"],
                    source_upstream_url=source_bindings[video_id]["upstream_url"],
                    source_upstream_revision=config.source_quality_revision,
                ))
    payload: dict[str, Any] = {
        "schema_version": "task345-candidate-inventory/1",
        "task": {"id": config.task_id, "name": config.task_name, "modality": "v2v"},
        "config": config.manifest_dict(),
        "annotation_census": {"rows": row_count, "unique_videos": len(annotated_ids)},
        "source_census": {
            "source_quality_manifest_annotated_videos": (
                config.source_quality_available_annotated_videos
            ),
            "source_quality_manifest_missing_videos": (
                config.source_quality_missing_annotated_videos
            ),
            "staged_pilot_video_files": len(source_paths),
            "eligible_annotated_videos": len(sources),
            "rejected_annotated_videos": len(source_failures),
        },
        "source_quality_raw_manifest_sha256": manifest_digest,
        "candidate_count": len(accepted), "rejection_count": len(rejections),
        "sources": [sources[key].to_dict() for key in sorted(sources)],
        "rejections": rejections,
        "candidates": [candidate.to_dict() for candidate in accepted],
    }
    payload["candidate_inventory_sha256"] = canonical_sha256(payload)
    return payload


def write_inventory(path: str | Path, inventory: dict[str, Any]) -> None:
    destination = Path(path)
    payload = json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different inventory: {destination}")
    destination.write_text(payload, encoding="utf-8")


def load_inventory(path: str | Path) -> tuple[dict[str, Any], list[Candidate]]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = value.get("candidate_inventory_sha256")
    unsigned = {key: item for key, item in value.items() if key != "candidate_inventory_sha256"}
    if digest != canonical_sha256(unsigned):
        raise ValueError("candidate inventory digest mismatch")
    candidates = [Candidate.from_dict(item) for item in value.get("candidates", [])]
    if [candidate.index for candidate in candidates] != list(range(len(candidates))):
        raise ValueError("candidate inventory indexes are not contiguous")
    if value.get("candidate_count") != len(candidates):
        raise ValueError("candidate inventory count mismatch")
    return value, candidates
