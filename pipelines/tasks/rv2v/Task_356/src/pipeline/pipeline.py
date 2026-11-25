"""Five-part Task_356 RV2V generation, exact resume validation, and no-overwrite."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)
from core.git import resolve_clean_commit

from .annotations import load_candidates
from .config import (
    DATASET,
    GENERATION_AUDIT_SCHEMA,
    OUTPUT_FPS,
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_PATH,
    REFERENCE_SCHEMA,
    RELATION_PANEL_HEIGHT,
    TASK_ID,
    TASK_NAME,
    VIDEO_ARCHIVE_RELATIVE,
)
from .media import (
    encode_frames,
    extract_annotated_frames,
    extract_source_video,
    validate_media_pair,
    video_members,
)
from .models import Candidate
from .raw import materialize_raw, sha256_file
from .rendering import (
    CandidateExcluded,
    build_object_tracks_reference,
    object_tracks_reference_bytes,
    render_target,
)
from .tracking import track_candidate


EXPECTED_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}


def _repository_commit(repository_root: Path, formal: bool) -> str:
    if formal:
        return resolve_clean_commit(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if len(commit) != 40 or not set(commit) <= set("0123456789abcdef"):
        raise ValueError("repository HEAD is not a full lowercase commit")
    return commit


def _sequence_digest(frame_numbers: list[int], paths: list[Path]) -> str:
    if len(frame_numbers) != len(paths):
        raise ValueError("frame identity and path counts differ")
    digest = hashlib.sha256()
    for frame_number, path in zip(frame_numbers, paths):
        digest.update(f"{frame_number:09d}\0".encode("ascii"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _annotation_summary(
    candidate: Candidate, tracking: dict[str, Any]
) -> dict[str, Any]:
    all_objects = [item for frame in candidate.frames for item in frame.objects]
    referenced = [
        item
        for item in all_objects
        if item.visible and item.bbox is not None and item.has_relationship
    ]
    relation_counts = {
        "attention": sum(len(item.attention) for item in referenced),
        "spatial": sum(len(item.spatial) for item in referenced),
        "contact": sum(len(item.contact) for item in referenced),
    }
    return {
        "scope": "official_action_genome_frame_list_only",
        "frame_paths": [frame.frame_path for frame in candidate.frames],
        "frame_numbers": [frame.frame_number for frame in candidate.frames],
        "annotation_sha256": candidate.annotation_sha256,
        "object_annotation_count": len(all_objects),
        "referenced_visible_object_observation_count": len(referenced),
        "omitted_invisible_count": sum(not item.visible for item in all_objects),
        "omitted_missing_bbox_count": sum(
            item.visible and item.bbox is None for item in all_objects
        ),
        "omitted_no_relationship_count": sum(
            item.visible and item.bbox is not None and not item.has_relationship
            for item in all_objects
        ),
        "person_box_observation_count": sum(
            len(frame.person_boxes) for frame in candidate.frames
        ),
        "relationship_label_occurrences": relation_counts,
        "unannotated_frame_interpolation": False,
        "pseudo_relationship_labels": False,
        "tracking": tracking,
    }


def _metadata(
    candidate: Candidate,
    commit: str,
    media: dict[str, dict[str, Any]],
    tracking: dict[str, Any],
    source_frame_sha256: str,
    target_frame_sha256: str,
    input_path: Path,
    target_path: Path,
    reference_path: Path,
) -> dict[str, Any]:
    reference_sha256 = sha256_file(reference_path)
    optional = {
        "annotation": _annotation_summary(candidate, tracking),
        "reference_contract": {
            "schema_version": REFERENCE_SCHEMA,
            "path": REFERENCE_PATH,
            "display_track_count": int(tracking["track_count"]),
            "contains_object_classes": True,
            "contains_frame_local_bboxes": True,
            "contains_person_bboxes": True,
            "contains_display_colors": True,
            "contains_target_relations": False,
        },
        "rendering": {
            "input": "official_rgb_annotated_frame_sequence",
            "target": "bbox_annotated_source_below_separate_top_relation_panel",
            "normalized_display_fps": OUTPUT_FPS,
            "relation_panel_height": RELATION_PANEL_HEIGHT,
            "source_region_offset_xy": [0, RELATION_PANEL_HEIGHT],
            "source_frame_sequence_sha256": source_frame_sha256,
            "target_frame_sequence_sha256": target_frame_sha256,
            "source_geometry_preserved_before_encoding": True,
            "target_draws_bounding_boxes": True,
            "person_box_style": "white-outline",
            "object_box_style": "reference-color-outline-with-oxx-class-label",
        },
        "artifacts": {
            "input_video_sha256": sha256_file(input_path),
            "input_video_bytes": input_path.stat().st_size,
            "target_video_sha256": sha256_file(target_path),
            "target_video_bytes": target_path.stat().st_size,
            "object_tracks_reference_sha256": reference_sha256,
            "object_tracks_reference_bytes": reference_path.stat().st_size,
        },
    }
    value: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": DATASET,
            "split": candidate.split,
            "sample_id": candidate.video_id,
            "uri": candidate.source_uri,
        },
        "media": {
            role: {
                "file": f"{role}_video.mp4",
                "width": int(media[role]["width"]),
                "height": int(media[role]["height"]),
                "fps": float(media[role]["fps"]),
                "num_frames": int(media[role]["num_frames"]),
            }
            for role in ("input", "target")
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": REFERENCE_PATH,
                    "mime_type": "application/json",
                    "bytes": reference_path.stat().st_size,
                    "sha256": reference_sha256,
                    "properties": {},
                }
            ],
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(
        value,
        sample_id=candidate.sample_id,
        expected_commit=commit,
    )
    return value


def validate_packet(
    sample_dir: Path, *, candidate: Candidate, expected_commit: str
) -> dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory is missing: {sample_dir}")
    names = {path.name for path in sample_dir.iterdir()}
    if names != EXPECTED_ENTRIES:
        raise ValueError(f"sample has wrong file set: {sorted(names)}")
    validate_sample_directory(sample_dir, expected_commit=expected_commit)
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("Prompt does not match the frozen Task_356 RV2V Prompt")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}:
        raise ValueError("sample task identity is not canonical RV2V Task_356")
    if metadata["pipeline"] != {
        "name": TASK_NAME,
        "version": PIPELINE_VERSION,
        "commit": expected_commit,
    }:
        raise ValueError("sample pipeline identity disagrees with the frozen implementation")
    if metadata["source"] != {
        "dataset": DATASET,
        "split": candidate.split,
        "sample_id": candidate.video_id,
        "uri": candidate.source_uri,
    }:
        raise ValueError("sample source identity disagrees with the pinned candidate")
    optional = metadata["optional"]
    if set(optional) != {"annotation", "reference_contract", "rendering", "artifacts"}:
        raise ValueError("sample optional fields do not match the Task_356 RV2V contract")

    tracked_frames, expected_tracking = track_candidate(candidate)
    expected_annotation = _annotation_summary(candidate, expected_tracking)
    if optional["annotation"] != expected_annotation:
        raise ValueError("sample annotation/tracking audit disagrees with the pinned candidate")
    reference_contract = optional["reference_contract"]
    expected_reference_contract = {
        "schema_version": REFERENCE_SCHEMA,
        "path": REFERENCE_PATH,
        "display_track_count": int(expected_tracking["track_count"]),
        "contains_object_classes": True,
        "contains_frame_local_bboxes": True,
        "contains_person_bboxes": True,
        "contains_display_colors": True,
        "contains_target_relations": False,
    }
    if reference_contract != expected_reference_contract:
        raise ValueError("sample Reference contract disagrees with tracked source objects")

    reference_file = sample_dir / REFERENCE_PATH
    expected_reference = build_object_tracks_reference(
        tracked_frames,
        expected_tracking,
        width=int(metadata["media"]["input"]["width"]),
        height=int(metadata["media"]["input"]["height"]),
    )
    if reference_file.read_bytes() != object_tracks_reference_bytes(expected_reference):
        raise ValueError("object_tracks.json differs from deterministic tracked source boxes")

    rendering = optional["rendering"]
    expected_rendering_keys = {
        "input",
        "target",
        "normalized_display_fps",
        "relation_panel_height",
        "source_region_offset_xy",
        "source_frame_sequence_sha256",
        "target_frame_sequence_sha256",
        "source_geometry_preserved_before_encoding",
        "target_draws_bounding_boxes",
        "person_box_style",
        "object_box_style",
    }
    if not isinstance(rendering, dict) or set(rendering) != expected_rendering_keys:
        raise ValueError("sample rendering record has the wrong shape")
    if (
        rendering["input"] != "official_rgb_annotated_frame_sequence"
        or rendering["target"]
        != "bbox_annotated_source_below_separate_top_relation_panel"
        or rendering["normalized_display_fps"] != OUTPUT_FPS
        or rendering["relation_panel_height"] != RELATION_PANEL_HEIGHT
        or rendering["source_region_offset_xy"] != [0, RELATION_PANEL_HEIGHT]
        or rendering["source_geometry_preserved_before_encoding"] is not True
        or rendering["target_draws_bounding_boxes"] is not True
        or rendering["person_box_style"] != "white-outline"
        or rendering["object_box_style"]
        != "reference-color-outline-with-oxx-class-label"
    ):
        raise ValueError("sample rendering record disagrees with the frozen RV2V contract")
    for key in ("source_frame_sequence_sha256", "target_frame_sequence_sha256"):
        digest = rendering[key]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or not set(digest) <= set("0123456789abcdef")
        ):
            raise ValueError(f"sample rendering {key} is not a lowercase SHA-256")
    if rendering["source_frame_sequence_sha256"] == rendering["target_frame_sequence_sha256"]:
        raise ValueError("source and target rendered frame sequences are unexpectedly identical")

    media = validate_media_pair(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        len(candidate.frames),
    )
    for role in ("input", "target"):
        if metadata["media"][role] != {"file": f"{role}_video.mp4", **media[role]}:
            raise ValueError(f"sample {role} media disagrees with Metadata")

    input_sha256 = sha256_file(sample_dir / "input_video.mp4")
    target_sha256 = sha256_file(sample_dir / "target_video.mp4")
    reference_sha256 = sha256_file(reference_file)
    expected_artifacts = {
        "input_video_sha256": input_sha256,
        "input_video_bytes": (sample_dir / "input_video.mp4").stat().st_size,
        "target_video_sha256": target_sha256,
        "target_video_bytes": (sample_dir / "target_video.mp4").stat().st_size,
        "object_tracks_reference_sha256": reference_sha256,
        "object_tracks_reference_bytes": reference_file.stat().st_size,
    }
    if optional["artifacts"] != expected_artifacts:
        raise ValueError("sample artifact integrity record does not match exact files")
    if input_sha256 == target_sha256:
        raise ValueError("Input and Target videos are unexpectedly identical")
    return {
        "sample_id": candidate.sample_id,
        "status": "verified-existing",
        "input_sha256": input_sha256,
        "target_sha256": target_sha256,
        "reference_sha256": reference_sha256,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def _generate_one(
    *,
    candidate: Candidate,
    member_name: str,
    archive_path: Path,
    output_root: Path,
    commit: str,
) -> dict[str, Any]:
    final_dir = output_root / candidate.sample_id
    if final_dir.exists():
        return validate_packet(final_dir, candidate=candidate, expected_commit=commit)
    tracked_frames, tracking = track_candidate(candidate)
    if tracking["track_count"] == 0:
        raise CandidateExcluded("no visible bbox-backed official relationship in source video")
    output_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=".task356-rv2v.", dir=str(output_root))
    )
    temp_dir = staging_root / candidate.sample_id
    temp_dir.mkdir()
    try:
        source_video = temp_dir / "source.mp4"
        source_frames_dir = temp_dir / "source-frames"
        target_frames_dir = temp_dir / "target-frames"
        extract_source_video(archive_path, member_name, source_video)
        frame_numbers = [frame.frame_number for frame in candidate.frames]
        source_frames = extract_annotated_frames(source_video, frame_numbers, source_frames_dir)
        with Image.open(source_frames[0]) as first_frame:
            source_width, source_height = first_frame.size

        reference_root = temp_dir / "reference"
        reference_root.mkdir()
        reference_path = temp_dir / REFERENCE_PATH
        reference = build_object_tracks_reference(
            tracked_frames,
            tracking,
            width=source_width,
            height=source_height,
        )
        reference_path.write_bytes(object_tracks_reference_bytes(reference))

        target_frames: list[Path] = []
        visible_counts: list[int] = []
        for frame_index, (source_path, tracked_frame) in enumerate(
            zip(source_frames, tracked_frames)
        ):
            target_frame_path = target_frames_dir / f"{frame_index:06d}.png"
            report = render_target(source_path, tracked_frame, target_frame_path)
            if report["source_geometry_preserved"] is not True:
                raise ValueError("renderer did not preserve source geometry")
            if report["bounding_boxes_drawn"] is not True:
                raise ValueError("renderer did not draw the declared bounding boxes")
            target_frames.append(target_frame_path)
            visible_counts.append(int(report["visible_object_count"]))

        input_path = temp_dir / "input_video.mp4"
        target_path = temp_dir / "target_video.mp4"
        encode_frames(source_frames, input_path)
        encode_frames(target_frames, target_path)
        media = validate_media_pair(input_path, target_path, len(candidate.frames))
        metadata = _metadata(
            candidate,
            commit,
            media,
            tracking,
            _sequence_digest(frame_numbers, source_frames),
            _sequence_digest(frame_numbers, target_frames),
            input_path,
            target_path,
            reference_path,
        )
        (temp_dir / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        (temp_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        source_video.unlink()
        shutil.rmtree(source_frames_dir)
        shutil.rmtree(target_frames_dir)
        generated = validate_packet(temp_dir, candidate=candidate, expected_commit=commit)
        os.replace(temp_dir, final_dir)
        staging_root.rmdir()
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    return {
        **generated,
        "status": "generated",
        "annotated_frame_count": len(candidate.frames),
        "track_count": tracking["track_count"],
        "zero_visible_relation_frame_count": sum(count == 0 for count in visible_counts),
    }


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None,
    source_videos: list[str] | None,
) -> list[Candidate]:
    if num_samples is not None and source_videos:
        raise ValueError("use either --num-samples or --source-video, not both")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        return candidates[:num_samples]
    if source_videos:
        if len(source_videos) != len(set(source_videos)):
            raise ValueError("--source-video values must be unique")
        wanted = {item.removesuffix(".mp4") for item in source_videos}
        selected = [candidate for candidate in candidates if candidate.video_id in wanted]
        found = {candidate.video_id for candidate in selected}
        if found != wanted:
            raise ValueError(f"unknown source video IDs: {sorted(wanted - found)}")
        return selected
    return candidates


def generate(
    *,
    repository_root: Path,
    raw_root: Path,
    output_root: Path,
    download_raw: bool,
    formal: bool,
    num_samples: int | None = None,
    source_videos: list[str] | None = None,
    s3: Any | None = None,
) -> dict[str, Any]:
    commit = _repository_commit(repository_root, formal)
    raw_verification = materialize_raw(raw_root, download_missing=download_raw, s3=s3)
    inventory, candidates = load_candidates(raw_root)
    members = video_members(raw_root / VIDEO_ARCHIVE_RELATIVE)
    missing_videos = sorted(
        candidate.video_filename
        for candidate in candidates
        if candidate.video_filename not in members
    )
    if missing_videos:
        raise ValueError(
            f"annotated videos are absent from pinned Charades archive: {missing_videos[:10]}"
        )
    selected = select_candidates(
        candidates,
        num_samples=num_samples,
        source_videos=source_videos,
    )
    results: list[dict[str, Any]] = []
    for candidate in selected:
        try:
            result = _generate_one(
                candidate=candidate,
                member_name=members[candidate.video_filename],
                archive_path=raw_root / VIDEO_ARCHIVE_RELATIVE,
                output_root=output_root,
                commit=commit,
            )
        except CandidateExcluded as error:
            result = {
                "sample_id": candidate.sample_id,
                "source_video": candidate.video_id,
                "status": "excluded",
                "reason": str(error),
            }
        results.append(result)
    return {
        "schema_version": GENERATION_AUDIT_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": commit,
        "formal": formal,
        "raw": raw_verification,
        "candidate_inventory": inventory,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "generated_count": sum(item["status"] == "generated" for item in results),
        "verified_existing_count": sum(
            item["status"] == "verified-existing" for item in results
        ),
        "excluded_count": sum(item["status"] == "excluded" for item in results),
        "results": results,
        "status": "PASS",
    }
