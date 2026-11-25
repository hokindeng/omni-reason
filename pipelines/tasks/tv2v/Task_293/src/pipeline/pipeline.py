"""Task 293 candidate preparation, four-file generation, and resume audit."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from core.base import compute_sample_fingerprint, validate_metadata

from .config import CANONICAL_FILES, DEFAULT_CONFIG, PipelineConfig
from .manifests import Candidate, EpisodeSpec, SourceManifest
from .prompting import PromptRecord, build_prompt, validate_prompt_bytes
from .source import ConditioningRecord, SourceResolver, sha256_file
from .video import (
    VideoProbe,
    audit_synchronized_cameras,
    probe_video,
    render_mosaic_window,
    validate_output_probe,
)


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


CameraAuditor = Callable[..., tuple[VideoProbe, VideoProbe, VideoProbe]]
VideoRenderer = Callable[..., VideoProbe]
VideoProber = Callable[..., VideoProbe]


@dataclass(frozen=True)
class PreparedCandidate:
    candidate: Candidate
    episode: EpisodeSpec
    conditioning: ConditioningRecord
    prompt: PromptRecord
    camera_paths: tuple[Path, Path, Path]
    camera_probes: tuple[VideoProbe, VideoProbe, VideoProbe]
    timestamp_alignment: dict[str, Any]
    optional: dict[str, Any]


def _timestamp_alignment(
    conditioning: ConditioningRecord,
    candidate: Candidate,
    head_probe: VideoProbe,
    *,
    config: PipelineConfig,
) -> dict[str, Any]:
    input_start, input_end = candidate.input_range
    target_start, target_end = candidate.target_range
    source_seconds = (
        head_probe.frame_timestamps_seconds[input_start:input_end]
        + head_probe.frame_timestamps_seconds[target_start:target_end]
    )
    hdf5_values = conditioning.input_timestamps_ns + conditioning.target_timestamps_ns
    if len(source_seconds) != config.input_frames + config.target_frames:
        raise ValueError("camera timestamp audit window is incomplete")
    # Beta media and proprioception have the same complete source-frame count
    # and are aligned by that immutable index.  Native HDF5 wall-clock stamps
    # occasionally contain a single dropped capture interval; pretending the
    # encoded CFR video has the same wall-clock PTS would be false precision.
    hdf5_deltas = [
        float(right - left) for left, right in zip(hdf5_values, hdf5_values[1:])
    ]
    video_deltas = [
        float(right - left) * 1_000_000_000.0
        for left, right in zip(source_seconds, source_seconds[1:])
    ]
    if not hdf5_deltas or not video_deltas:
        raise ValueError("source-index timestamp audit window is incomplete")
    median_hdf5_delta_ns = float(sorted(hdf5_deltas)[len(hdf5_deltas) // 2])
    maximum_hdf5_delta_ns = max(hdf5_deltas)
    median_video_delta_ns = float(sorted(video_deltas)[len(video_deltas) // 2])
    if not all(
        math.isfinite(value) and value > 0
        for value in (
            median_hdf5_delta_ns,
            maximum_hdf5_delta_ns,
            median_video_delta_ns,
        )
    ):
        raise ValueError("source-index timestamps are not finite and monotonic")
    return {
        "alignment_mode": "exact-source-frame-index",
        "median_hdf5_delta_ns": median_hdf5_delta_ns,
        "maximum_hdf5_delta_ns": maximum_hdf5_delta_ns,
        "median_video_delta_ns": median_video_delta_ns,
        "input_timestamps_ns": list(conditioning.input_timestamps_ns),
        "target_timestamps_ns": list(conditioning.target_timestamps_ns),
        "action_timestamps_ns": list(conditioning.action_timestamps_ns),
    }


def _build_optional(
    candidate: Candidate,
    episode: EpisodeSpec,
    conditioning: ConditioningRecord,
    prompt: PromptRecord,
) -> dict[str, Any]:
    return {
        "episode": {
            "episode_id": episode.episode_id,
            "task_id": episode.task_id,
            "frame_count": episode.frame_count,
            "split": episode.split,
        },
        "candidate": {
            "index": candidate.index,
            "boundary_frame": candidate.boundary_frame,
            "selection_stratum": candidate.selection_stratum,
            "candidate_record_sha256": candidate.record_sha256,
        },
        "windows": {
            "state_frame": candidate.boundary_frame,
            "input_frame_range_end_exclusive": list(candidate.input_range),
            "action_frame_range_end_exclusive": list(candidate.action_range),
            "target_frame_range_end_exclusive": list(candidate.target_range),
        },
        "conditioning": {
            "instruction": conditioning.instruction,
            "instruction_provenance": conditioning.instruction_provenance,
            "prompt_sha256": prompt.sha256,
        },
        "publisher_joint_trajectory_audit": {
            "state_t": list(conditioning.state_t),
            "state_action_relationship_evidence_sha256": (
                episode.proprio.state_action_relationship_evidence_sha256
            ),
            "future_actions": [list(row) for row in conditioning.future_actions],
            "model_facing": False,
        },
        "views": {"source_files": conditioning.source_files["cameras"]},
        "unconditioned_control_audit": {
            "maximum_observed_deltas": conditioning.unconditioned_max_deltas,
        },
        "provenance": {
            "episode_record_sha256": episode.record_sha256,
            "task_catalog_record_sha256": episode.task_catalog_record_sha256,
            "task_info_record_sha256": episode.task_info_record_sha256,
            "task_info_file": conditioning.source_files["task_info"],
            "proprio_file": conditioning.source_files["proprio"],
        },
    }


def prepare_candidate(
    candidate: Candidate,
    *,
    source_manifest: SourceManifest,
    resolver: SourceResolver,
    ffprobe: str = "ffprobe",
    camera_auditor: CameraAuditor = audit_synchronized_cameras,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> PreparedCandidate:
    if (
        resolver.manifest.source_manifest_sha256
        != source_manifest.source_manifest_sha256
    ):
        raise ValueError("resolver/source manifest digest mismatch")
    if resolver.config != config:
        raise ValueError("resolver/pipeline configuration mismatch")
    episode = source_manifest.episode_map.get(candidate.episode_id)
    if episode is None:
        raise ValueError("candidate episode is absent from source manifest")
    conditioning = resolver.conditioning(candidate)
    camera_paths = resolver.camera_paths(episode)
    camera_probes = camera_auditor(
        camera_paths,
        episode,
        ffprobe=ffprobe,
        config=config,
    )
    resolver.verify_episode_files(episode)
    alignment = _timestamp_alignment(
        conditioning, candidate, camera_probes[0], config=config
    )
    alignment["source_timestamp_dataset"] = episode.proprio.timestamp_dataset
    alignment["source_timestamp_dtype"] = episode.proprio.timestamp_dtype
    alignment["source_timestamp_unit"] = episode.proprio.timestamp_unit
    prompt = build_prompt(
        task_language=conditioning.instruction,
        state_t=conditioning.state_t,
        future_actions=conditioning.future_actions,
        proprio=episode.proprio,
        config=config,
    )
    optional = _build_optional(
        candidate,
        episode,
        conditioning,
        prompt,
    )
    return PreparedCandidate(
        candidate=candidate,
        episode=episode,
        conditioning=conditioning,
        prompt=prompt,
        camera_paths=camera_paths,
        camera_probes=camera_probes,
        timestamp_alignment=alignment,
        optional=optional,
    )


def _build_metadata(
    prepared: PreparedCandidate,
    *,
    commit: str,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    allow_local_https_source: bool = False,
    config: PipelineConfig,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("generation commit must be a full lowercase Git SHA")
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": prepared.candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.source_dataset,
            "split": prepared.candidate.split,
            "sample_id": prepared.episode.episode_id,
            "uri": prepared.episode.source_uri,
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
        "optional": prepared.optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    _validate_metadata_for_mode(
        metadata,
        sample_id=prepared.candidate.sample_id,
        expected_commit=commit,
        allow_local_https_source=allow_local_https_source,
    )
    return metadata


def _validate_metadata_for_mode(
    metadata: dict[str, Any],
    *,
    sample_id: str,
    expected_commit: str,
    allow_local_https_source: bool,
) -> None:
    """Keep Formal strict while validating private HTTPS local preflight."""
    validation_value = metadata
    source_uri = metadata["source"]["uri"]
    if allow_local_https_source and source_uri.startswith("https://"):
        validation_value = {**metadata, "source": {**metadata["source"]}}
        validation_value["source"]["uri"] = "generator://task293-local-preflight"
        validation_value["identity"] = {**metadata["identity"]}
        validation_value["identity"]["sample_fingerprint"] = (
            compute_sample_fingerprint(validation_value)
        )
    validate_metadata(
        validation_value,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )


def _files_record(root: Path) -> dict[str, dict[str, int | str]]:
    return {
        name: {
            "bytes": (root / name).stat().st_size,
            "sha256": sha256_file(root / name),
        }
        for name in sorted(CANONICAL_FILES)
    }


def _load_metadata_bytes(value: bytes) -> dict[str, Any]:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"metadata.json contains duplicate key {key!r}")
            result[key] = item
        return result

    try:
        metadata = json.loads(value.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("metadata.json is not valid UTF-8 JSON") from error
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json root must be an object")
    return metadata


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    prepared: PreparedCandidate,
    expected_commit: str,
    ffprobe: str = "ffprobe",
    video_prober: VideoProber = probe_video,
    allow_local_https_source: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(sample_dir)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("sample directory is missing or is a symlink")
    observed_names = {item.name for item in root.iterdir()}
    if observed_names != CANONICAL_FILES:
        raise ValueError(
            f"sample must contain exactly {sorted(CANONICAL_FILES)}; "
            f"observed {sorted(observed_names)}"
        )
    for name in CANONICAL_FILES:
        item = root / name
        if not item.is_file() or item.is_symlink() or item.stat().st_size <= 0:
            raise ValueError(f"sample file is missing, empty, or a symlink: {name}")
    validate_prompt_bytes(
        (root / "prompt.txt").read_bytes(), expected=prepared.prompt, config=config
    )
    metadata_bytes = (root / "metadata.json").read_bytes()
    metadata = _load_metadata_bytes(metadata_bytes)
    _validate_metadata_for_mode(
        metadata,
        sample_id=prepared.candidate.sample_id,
        expected_commit=expected_commit,
        allow_local_https_source=allow_local_https_source,
    )
    input_probe = video_prober(root / "input_video.mp4", ffprobe=ffprobe)
    target_probe = video_prober(root / "target_video.mp4", ffprobe=ffprobe)
    tile = prepared.episode.camera_map[config.ordered_views[0]]
    validate_output_probe(
        input_probe,
        expected_frames=config.input_frames,
        tile_width=tile.width,
        tile_height=tile.height,
        role="Input",
        config=config,
    )
    validate_output_probe(
        target_probe,
        expected_frames=config.target_frames,
        tile_width=tile.width,
        tile_height=tile.height,
        role="Target",
        config=config,
    )
    expected_metadata = _build_metadata(
        prepared,
        commit=expected_commit,
        input_probe=input_probe,
        target_probe=target_probe,
        allow_local_https_source=allow_local_https_source,
        config=config,
    )
    if metadata != expected_metadata:
        raise ValueError(
            "metadata.json differs from independent source/media recomputation"
        )
    expected_metadata_bytes = (
        json.dumps(expected_metadata, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    if metadata_bytes != expected_metadata_bytes:
        raise ValueError("metadata.json bytes differ from the canonical write profile")
    if sha256_file(root / "input_video.mp4") == sha256_file(root / "target_video.mp4"):
        raise ValueError("Input and Target videos are unexpectedly byte-identical")
    return {
        "sample_id": prepared.candidate.sample_id,
        "candidate_index": prepared.candidate.index,
        "episode_id": prepared.episode.episode_id,
        "boundary_frame": prepared.candidate.boundary_frame,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "timestamp_alignment": prepared.timestamp_alignment,
        "files": _files_record(root),
        "valid": True,
    }


def _cleanup_private_temp(path: Path, output_root: Path, sample_id: str) -> None:
    try:
        path.resolve().relative_to(output_root.resolve())
    except ValueError as error:
        raise RuntimeError(
            "refusing to clean a temp path outside output root"
        ) from error
    if not path.name.startswith(f".{sample_id}.tmp-"):
        raise RuntimeError("refusing to clean an unexpected temp directory")
    if path.exists():
        shutil.rmtree(path)


def _rename_no_replace(source: Path, destination: Path) -> None:
    """Atomically publish one directory without replacing any existing entry."""
    library = ctypes.CDLL(None, use_errno=True)
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(library, "renamex_np"):
        rename = library.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(source_bytes, destination_bytes, 0x00000004)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        rename = library.renameat2
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        result = rename(
            -100, source_bytes, -100, destination_bytes, 0x00000001
        )  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(
            errno.ENOTSUP,
            "platform lacks an atomic no-replace directory publication primitive",
        )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(
            error_number,
            "refusing to replace an existing canonical sample",
            destination,
        )
    raise OSError(error_number, os.strerror(error_number), destination)


def generate_candidate(
    candidate: Candidate,
    *,
    source_manifest: SourceManifest,
    resolver: SourceResolver,
    output_root: str | Path,
    commit: str,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    camera_auditor: CameraAuditor = audit_synchronized_cameras,
    renderer: VideoRenderer = render_mosaic_window,
    video_prober: VideoProber = probe_video,
    allow_local_https_source: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    prepared = prepare_candidate(
        candidate,
        source_manifest=source_manifest,
        resolver=resolver,
        ffprobe=ffprobe,
        camera_auditor=camera_auditor,
        config=config,
    )
    requested_output_root = Path(output_root)
    if requested_output_root.is_symlink():
        raise ValueError("output root must not be a symlink")
    root = requested_output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("output root must be a real directory")
    final = root / candidate.sample_id
    lock = root / f".{candidate.sample_id}.lock"
    if lock.is_symlink():
        raise ValueError("sample lock path must not be a symlink")
    open_flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    descriptor = os.open(lock, open_flags, 0o600)
    lock_handle = os.fdopen(descriptor, "r+b", buffering=0)
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_handle.close()
        raise FileExistsError("another process is generating this sample") from error
    except BaseException:
        lock_handle.close()
        raise
    temporary: Path | None = None
    try:
        tile = prepared.episode.camera_map[config.ordered_views[0]]
        input_start, _ = candidate.input_range
        target_start, _ = candidate.target_range

        def render_pair(destination_root: Path) -> tuple[VideoProbe, VideoProbe]:
            input_value = renderer(
                prepared.camera_paths,
                destination_root / "input_video.mp4",
                start_frame=input_start,
                frame_count=config.input_frames,
                tile_width=tile.width,
                tile_height=tile.height,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                config=config,
            )
            target_value = renderer(
                prepared.camera_paths,
                destination_root / "target_video.mp4",
                start_frame=target_start,
                frame_count=config.target_frames,
                tile_width=tile.width,
                tile_height=tile.height,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                config=config,
            )
            resolver.verify_episode_files(prepared.episode)
            return input_value, target_value

        if final.exists() or final.is_symlink():
            audit = validate_sample_dir(
                final,
                prepared=prepared,
                expected_commit=commit,
                ffprobe=ffprobe,
                video_prober=video_prober,
                allow_local_https_source=allow_local_https_source,
                config=config,
            )
            temporary = Path(
                tempfile.mkdtemp(prefix=f".{candidate.sample_id}.tmp-", dir=root)
            )
            render_pair(temporary)
            for file_name in ("input_video.mp4", "target_video.mp4"):
                if sha256_file(temporary / file_name) != sha256_file(final / file_name):
                    raise ValueError(
                        f"existing {file_name} differs from deterministic source render"
                    )
            _cleanup_private_temp(temporary, root, candidate.sample_id)
            temporary = None
            return {"state": "verified-existing", **audit}

        temporary = Path(
            tempfile.mkdtemp(prefix=f".{candidate.sample_id}.tmp-", dir=root)
        )
        if final.exists() or final.is_symlink():
            raise FileExistsError("sample appeared after generation lock acquisition")
        input_probe, target_probe = render_pair(temporary)
        with (temporary / "prompt.txt").open("xb") as handle:
            handle.write(prepared.prompt.text.encode("utf-8"))
        metadata = _build_metadata(
            prepared,
            commit=commit,
            input_probe=input_probe,
            target_probe=target_probe,
            allow_local_https_source=allow_local_https_source,
            config=config,
        )
        metadata_bytes = (
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8")
        with (temporary / "metadata.json").open("xb") as handle:
            handle.write(metadata_bytes)
        audit = validate_sample_dir(
            temporary,
            prepared=prepared,
            expected_commit=commit,
            ffprobe=ffprobe,
            video_prober=video_prober,
            allow_local_https_source=allow_local_https_source,
            config=config,
        )
        _rename_no_replace(temporary, final)
        temporary = None
        return {"state": "generated", **audit}
    except BaseException:
        if temporary is not None:
            _cleanup_private_temp(temporary, root, candidate.sample_id)
        raise
    finally:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()
