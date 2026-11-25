"""End-to-end Task 30 candidate replay, packaging, and resume logic."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .contract import (
    PIPELINE_VERSION,
    action_order_signature,
    build_metadata,
    probe_video,
    prompt_for_orders,
    prompt_for_tasks,
    publish_staged_sample,
    validate_sample,
)

from .dataset import (
    Candidate,
    ScaledCandidate,
    compose_initial_state,
    compose_scaled_initial_state,
    load_actions,
)
from .replay import (
    CALVIN_ENV_COMMIT,
    CalvinRuntime,
    ReplayEngine,
    Runtime,
    validate_pair,
)


CALVIN_MAIN_COMMIT = "fa03f01f19c65920e18cf37398a9ce859274af76"


class InsufficientCandidatesError(RuntimeError):
    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__(
            f"only {report['accepted_count']} candidates passed out of requested "
            f"{report['requested_count']}"
        )


def encode_video(frames: Iterable[np.ndarray], path: str | Path, *, fps: int = 30) -> None:
    sequence = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    if not sequence:
        raise ValueError("cannot encode an empty video")
    height, width, channels = sequence[0].shape
    if channels != 3 or any(frame.shape != (height, width, 3) for frame in sequence):
        raise ValueError("all video frames must be same-size RGB arrays")
    destination = Path(path)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-threads",
        "1",
        "-g",
        str(fps),
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    payload = b"".join(np.ascontiguousarray(frame).tobytes() for frame in sequence)
    subprocess.run(command, input=payload, check=True)


def _source_segment_record(candidate: Candidate, role: str) -> dict[str, Any]:
    segment = candidate.segment_a if role == "a" else candidate.segment_b
    return {
        "role": role,
        "segment_id": segment.segment_id,
        "task": segment.task,
        "language": segment.language,
        "frame_range_inclusive": [segment.start, segment.end],
        "episode_range_inclusive": [segment.episode_start, segment.episode_end],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_candidate(
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    candidate: Candidate,
    runtime: Runtime,
    pipeline_commit: str,
    transition_frames: int = 45,
    settle_frames: int = 8,
    fps: int = 30,
    runtime_commit_verified: bool = True,
    max_source_gap_frames: int = 1500,
) -> Path:
    destination = Path(output_root) / candidate.sample_id
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {destination}")

    actions_a = load_actions(dataset_root, candidate.segment_a)
    actions_b = load_actions(dataset_root, candidate.segment_b)
    robot_obs, scene_obs, initial_state_audit = compose_initial_state(
        dataset_root, candidate
    )
    actions_by_task = {
        candidate.segment_a.task: actions_a,
        candidate.segment_b.task: actions_b,
    }
    engine = ReplayEngine(
        runtime, transition_frames=transition_frames, settle_frames=settle_frames
    )
    input_result = engine.render_branch(
        robot_obs=robot_obs,
        scene_obs=scene_obs,
        order=(candidate.segment_a.task, candidate.segment_b.task),
        actions_by_task=actions_by_task,
    )
    target_result = engine.render_branch(
        robot_obs=robot_obs,
        scene_obs=scene_obs,
        order=(candidate.segment_b.task, candidate.segment_a.task),
        actions_by_task=actions_by_task,
    )
    pair_audit = validate_pair(input_result, target_result)
    simulator_config = (
        Path(dataset_root)
        / candidate.segment_a.split
        / ".hydra"
        / "merged_config.yaml"
    )
    if not simulator_config.exists():
        raise FileNotFoundError(simulator_config)

    Path(output_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{candidate.sample_id}-", dir=Path(output_root)
    ) as temporary:
        staged = Path(temporary) / candidate.sample_id
        staged.mkdir()
        encode_video(input_result.frames, staged / "input_video.mp4", fps=fps)
        encode_video(target_result.frames, staged / "target_video.mp4", fps=fps)
        prompt = prompt_for_tasks(candidate.segment_a.task, candidate.segment_b.task)
        (staged / "prompt.txt").write_text(prompt, encoding="utf-8")
        input_probe = probe_video(staged / "input_video.mp4")
        target_probe = probe_video(staged / "target_video.mp4")
        optional = {
            "temporal_rewrite": {
                "source_order": [candidate.segment_a.task, candidate.segment_b.task],
                "target_order": [candidate.segment_b.task, candidate.segment_a.task],
                "relationship": candidate.relationship,
                "relationship_reason": candidate.relationship_reason,
                "source_segments": [
                    _source_segment_record(candidate, "a"),
                    _source_segment_record(candidate, "b"),
                ],
                "source_gap_frames": candidate.source_gap_frames,
                "initial_scene_l2": candidate.initial_scene_l2,
                "composed_initial_state": initial_state_audit,
                "transition_frames_per_primitive": transition_frames,
                "settle_frames": settle_frames,
                "oracle": pair_audit,
            },
            "simulator": {
                "name": "CALVIN PlayTableSimEnv / PyBullet",
                "calvin_main_reference_commit": CALVIN_MAIN_COMMIT,
                "calvin_env_runtime_commit": CALVIN_ENV_COMMIT,
                "calvin_env_led_button_reset_fix": "official 797142c verified; reset logical states cross-checked",
                "calvin_env_commit_verification": (
                    "required and passed"
                    if runtime_commit_verified
                    else "development bypass; output is not formal evidence"
                ),
                "dataset_merged_config_sha256": _sha256_file(simulator_config),
                "random_seed": 0,
            },
            "generator": {
                "candidate_index": candidate.index,
                "pipeline_version": PIPELINE_VERSION,
                "max_source_gap_frames": max_source_gap_frames,
                "reproducibility": (
                    "D0 identity deterministic; media repeatability not yet verified"
                ),
            },
        }
        metadata = build_metadata(
            sample_id=candidate.sample_id,
            source_split=candidate.segment_a.split,
            candidate_id=candidate.candidate_id,
            input_probe=input_probe,
            target_probe=target_probe,
            pipeline_commit=pipeline_commit,
            optional=optional,
        )
        (staged / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return publish_staged_sample(
            staged, output_root, expected_commit=pipeline_commit
        )


RuntimeFactory = Callable[[Path, bool, bool], Runtime]


def _scaled_source_segment_record(segment: Any, role_index: int) -> dict[str, Any]:
    return {
        "role_index": role_index,
        "segment_id": segment.segment_id,
        "task": segment.task,
        "language": segment.language,
        "frame_range_inclusive": [segment.start, segment.end],
        "episode_range_inclusive": [segment.episode_start, segment.episode_end],
    }


def generate_scaled_candidate(
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    candidate: ScaledCandidate,
    runtime: Runtime,
    pipeline_commit: str,
    transition_frames: int = 45,
    settle_frames: int = 8,
    fps: int = 30,
    runtime_commit_verified: bool = True,
    max_source_gap_frames: int = 1500,
) -> Path:
    destination = Path(output_root) / candidate.sample_id
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {destination}")

    actions_by_task = {
        segment.task: load_actions(dataset_root, segment)
        for segment in candidate.segments
    }
    if len(actions_by_task) != len(candidate.segments):
        raise ValueError("scaled candidate task labels must be distinct")
    robot_obs, scene_obs, initial_state_audit = compose_scaled_initial_state(
        dataset_root, candidate
    )
    engine = ReplayEngine(
        runtime, transition_frames=transition_frames, settle_frames=settle_frames
    )
    input_result = engine.render_branch(
        robot_obs=robot_obs,
        scene_obs=scene_obs,
        order=candidate.input_order,
        actions_by_task=actions_by_task,
    )
    target_result = engine.render_branch(
        robot_obs=robot_obs,
        scene_obs=scene_obs,
        order=candidate.target_order,
        actions_by_task=actions_by_task,
    )
    pair_audit = validate_pair(input_result, target_result)
    simulator_config = (
        Path(dataset_root) / candidate.split / ".hydra" / "merged_config.yaml"
    )
    if not simulator_config.exists():
        raise FileNotFoundError(simulator_config)

    Path(output_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{candidate.sample_id}-", dir=Path(output_root)
    ) as temporary:
        staged = Path(temporary) / candidate.sample_id
        staged.mkdir()
        encode_video(input_result.frames, staged / "input_video.mp4", fps=fps)
        encode_video(target_result.frames, staged / "target_video.mp4", fps=fps)
        prompt = prompt_for_orders(candidate.input_order, candidate.target_order)
        (staged / "prompt.txt").write_text(prompt, encoding="utf-8")
        input_probe = probe_video(staged / "input_video.mp4")
        target_probe = probe_video(staged / "target_video.mp4")
        optional = {
            "temporal_rewrite": {
                "source_order": list(candidate.input_order),
                "target_order": list(candidate.target_order),
                "chronological_source_order": list(candidate.source_order),
                "actions_per_video": len(candidate.segments),
                "relationship": candidate.relationship,
                "relationship_reason": candidate.relationship_reason,
                "source_segments": [
                    _scaled_source_segment_record(segment, index)
                    for index, segment in enumerate(candidate.segments)
                ],
                "source_span_frames": candidate.source_span_frames,
                "max_adjacent_gap_frames": candidate.max_adjacent_gap_frames,
                "initial_scene_l2_max": candidate.initial_scene_l2_max,
                "scene_variant_index": candidate.scene_variant_index,
                "input_order_variant_index": candidate.input_order_variant_index,
                "target_order_variant_index": candidate.target_order_variant_index,
                "scale_parameters": {
                    "actions_per_video": len(candidate.segments),
                    "scene_variants": candidate.scene_variants_requested,
                    "input_order_variants": candidate.input_order_variants_requested,
                    "target_order_variants": candidate.target_order_variants_requested,
                    "order_seed": candidate.order_seed,
                    "scene_seed": candidate.scene_seed,
                    "max_source_gap_frames": candidate.max_source_gap_frames,
                    "max_source_span_frames": candidate.max_source_span_frames,
                },
                "composed_initial_state": initial_state_audit,
                "transition_frames_per_primitive": transition_frames,
                "settle_frames": settle_frames,
                "oracle": pair_audit,
            },
            "simulator": {
                "name": "CALVIN PlayTableSimEnv / PyBullet",
                "calvin_main_reference_commit": CALVIN_MAIN_COMMIT,
                "calvin_env_runtime_commit": CALVIN_ENV_COMMIT,
                "calvin_env_led_button_reset_fix": "official 797142c verified; reset logical states cross-checked",
                "calvin_env_commit_verification": (
                    "required and passed"
                    if runtime_commit_verified
                    else "development bypass; output is not formal evidence"
                ),
                "dataset_merged_config_sha256": _sha256_file(simulator_config),
                "random_seed": 0,
            },
            "generator": {
                "candidate_index": candidate.index,
                "pipeline_version": PIPELINE_VERSION,
                "max_source_gap_frames": max_source_gap_frames,
                "reproducibility": (
                    "D0 identity deterministic; media repeatability not yet verified"
                ),
            },
        }
        metadata = build_metadata(
            sample_id=candidate.sample_id,
            source_split=candidate.split,
            candidate_id=candidate.candidate_id,
            input_probe=input_probe,
            target_probe=target_probe,
            pipeline_commit=pipeline_commit,
            optional=optional,
        )
        (staged / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return publish_staged_sample(
            staged, output_root, expected_commit=pipeline_commit
        )


def _default_runtime_factory(
    split_root: Path, use_egl: bool, verify_commit: bool
) -> Runtime:
    return CalvinRuntime(
        split_root,
        use_egl=use_egl,
        verify_commit=verify_commit,
    )


def _scaled_resume_parameters(candidate: ScaledCandidate) -> dict[str, object]:
    return {
        "actions_per_video": len(candidate.segments),
        "scene_variants": candidate.scene_variants_requested,
        "input_order_variants": candidate.input_order_variants_requested,
        "target_order_variants": candidate.target_order_variants_requested,
        "order_seed": candidate.order_seed,
        "scene_seed": candidate.scene_seed,
        "max_source_gap_frames": candidate.max_source_gap_frames,
        "max_source_span_frames": candidate.max_source_span_frames,
    }


def _candidate_semantic_signature(candidate: Candidate | ScaledCandidate) -> str:
    if isinstance(candidate, ScaledCandidate):
        source_order = candidate.input_order
        target_order = candidate.target_order
    else:
        source_order = (candidate.segment_a.task, candidate.segment_b.task)
        target_order = (candidate.segment_b.task, candidate.segment_a.task)
    return action_order_signature(source_order, target_order)


def _metadata_semantic_signature(metadata: dict[str, Any]) -> str:
    rewrite = metadata["optional"]["temporal_rewrite"]
    return action_order_signature(rewrite["source_order"], rewrite["target_order"])


def _existing_semantic_owners(
    output_root: Path, *, pipeline_commit: str
) -> dict[str, str]:
    """Validate existing output and map each accepted semantic key to its owner."""
    owners: dict[str, str] = {}
    if not output_root.exists():
        return owners
    for metadata_path in sorted(output_root.glob("*/metadata.json")):
        sample_dir = metadata_path.parent
        validate_sample(sample_dir, expected_commit=pipeline_commit)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        signature = _metadata_semantic_signature(metadata)
        sample_id = str(metadata["sample_id"])
        prior = owners.get(signature)
        if prior is not None and prior != sample_id:
            raise ValueError(
                "existing output contains duplicate action-order semantic signature: "
                f"{prior}, {sample_id}"
            )
        owners[signature] = sample_id
    return owners


def _resume_frontier(
    output_root: Path,
    *,
    pipeline_commit: str,
    scale_parameters: dict[str, object] | None,
    start_index: int,
) -> int | None:
    """Return the last accepted index already scanned for this invocation shape.

    A resumed scan must not retry gaps below an existing accepted candidate. Those
    gaps were previously rejected, and replaying them without replaying the
    intervening accepted candidates can change stateful simulator history.
    """
    indices: list[int] = []
    if not output_root.exists():
        return None
    for metadata_path in sorted(output_root.glob("*/metadata.json")):
        sample_dir = metadata_path.parent
        validate_sample(sample_dir, expected_commit=pipeline_commit)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        rewrite = metadata["optional"]["temporal_rewrite"]
        observed_parameters = rewrite.get("scale_parameters")
        if observed_parameters != scale_parameters:
            continue
        index = int(metadata["optional"]["generator"]["candidate_index"])
        if index >= start_index:
            indices.append(index)
    return max(indices) if indices else None


def generate_first_n(
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    candidates: Iterable[Candidate],
    count: int,
    pipeline_commit: str,
    start_index: int = 0,
    transition_frames: int = 45,
    settle_frames: int = 8,
    fps: int = 30,
    resume: bool = False,
    use_egl: bool = False,
    verify_runtime_commit: bool = True,
    max_source_gap_frames: int = 1500,
    runtime_factory: RuntimeFactory = _default_runtime_factory,
) -> dict[str, Any]:
    if count < 1 or start_index < 0:
        raise ValueError("count must be positive and start-index non-negative")
    root = Path(dataset_root)
    output = Path(output_root)
    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []
    resume_skipped: list[dict[str, Any]] = []
    semantic_duplicates_skipped: list[dict[str, Any]] = []
    semantic_owners = _existing_semantic_owners(
        output, pipeline_commit=pipeline_commit
    )
    runtime: Runtime | None = None
    resume_frontier = (
        _resume_frontier(
            output,
            pipeline_commit=pipeline_commit,
            scale_parameters=None,
            start_index=start_index,
        )
        if resume
        else None
    )
    try:
        for candidate in candidates:
            if candidate.index < start_index:
                continue
            semantic_signature = _candidate_semantic_signature(candidate)
            destination = output / candidate.sample_id
            if destination.exists():
                if not resume:
                    raise FileExistsError(
                        f"existing output requires --resume: {destination}"
                    )
                validate_sample(destination, expected_commit=pipeline_commit)
                metadata = json.loads(
                    (destination / "metadata.json").read_text(encoding="utf-8")
                )
                if metadata["source"]["sample_id"] != candidate.candidate_id:
                    raise ValueError(
                        f"resume identity mismatch for {candidate.sample_id}"
                    )
                if _metadata_semantic_signature(metadata) != semantic_signature:
                    raise ValueError(
                        f"resume semantic identity mismatch for {candidate.sample_id}"
                    )
                accepted.append(candidate.sample_id)
                if len(accepted) == count:
                    break
                continue

            if resume_frontier is not None and candidate.index < resume_frontier:
                resume_skipped.append(
                    {
                        "candidate_index": candidate.index,
                        "candidate_id": candidate.candidate_id,
                        "reason": "previously scanned gap below resume frontier",
                    }
                )
                continue

            existing_sample_id = semantic_owners.get(semantic_signature)
            if existing_sample_id is not None:
                semantic_duplicates_skipped.append(
                    {
                        "candidate_index": candidate.index,
                        "candidate_id": candidate.candidate_id,
                        "semantic_order_signature_sha256": semantic_signature,
                        "existing_sample_id": existing_sample_id,
                        "reason": (
                            "duplicate Input/Target action-order semantic signature"
                        ),
                    }
                )
                continue

            runtime = runtime_factory(
                root / candidate.segment_a.split,
                use_egl,
                verify_runtime_commit,
            )
            try:
                generated = generate_candidate(
                    dataset_root=root,
                    output_root=output,
                    candidate=candidate,
                    runtime=runtime,
                    pipeline_commit=pipeline_commit,
                    transition_frames=transition_frames,
                    settle_frames=settle_frames,
                    fps=fps,
                    runtime_commit_verified=verify_runtime_commit,
                    max_source_gap_frames=max_source_gap_frames,
                )
            except (ValueError, RuntimeError) as error:
                rejected.append(
                    {
                        "candidate_index": candidate.index,
                        "candidate_id": candidate.candidate_id,
                        "reason": str(error),
                    }
                )
                continue
            finally:
                runtime.close()
                runtime = None
            accepted.append(generated.name)
            semantic_owners[semantic_signature] = generated.name
            if len(accepted) == count:
                break
    finally:
        if runtime is not None:
            runtime.close()

    report = {
        "requested_count": count,
        "accepted": accepted,
        "accepted_count": len(accepted),
        "rejected": rejected,
        "rejected_count": len(rejected),
        "resume_skipped": resume_skipped,
        "resume_skipped_count": len(resume_skipped),
        "semantic_duplicates_skipped": semantic_duplicates_skipped,
        "semantic_duplicates_skipped_count": len(semantic_duplicates_skipped),
    }
    if len(accepted) != count:
        raise InsufficientCandidatesError(report)
    return report


def generate_scaled_first_n(
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    candidates: Iterable[ScaledCandidate],
    count: int,
    pipeline_commit: str,
    start_index: int = 0,
    transition_frames: int = 45,
    settle_frames: int = 8,
    fps: int = 30,
    resume: bool = False,
    use_egl: bool = False,
    verify_runtime_commit: bool = True,
    max_source_gap_frames: int = 1500,
    runtime_factory: RuntimeFactory = _default_runtime_factory,
) -> dict[str, Any]:
    """Generate accepted samples from an arbitrary-order scaled manifest."""
    if count < 1 or start_index < 0:
        raise ValueError("count must be positive and start-index non-negative")
    root = Path(dataset_root)
    output = Path(output_root)
    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []
    resume_skipped: list[dict[str, Any]] = []
    semantic_duplicates_skipped: list[dict[str, Any]] = []
    semantic_owners = _existing_semantic_owners(
        output, pipeline_commit=pipeline_commit
    )
    runtime: Runtime | None = None
    resume_frontier: int | None = None
    resume_frontier_initialized = False
    try:
        for candidate in candidates:
            if candidate.index < start_index:
                continue
            semantic_signature = _candidate_semantic_signature(candidate)
            if resume and not resume_frontier_initialized:
                resume_frontier = _resume_frontier(
                    output,
                    pipeline_commit=pipeline_commit,
                    scale_parameters=_scaled_resume_parameters(candidate),
                    start_index=start_index,
                )
                resume_frontier_initialized = True
            destination = output / candidate.sample_id
            if destination.exists():
                if not resume:
                    raise FileExistsError(
                        f"existing output requires --resume: {destination}"
                    )
                validate_sample(destination, expected_commit=pipeline_commit)
                metadata = json.loads(
                    (destination / "metadata.json").read_text(encoding="utf-8")
                )
                if metadata["source"]["sample_id"] != candidate.candidate_id:
                    raise ValueError(
                        f"resume identity mismatch for {candidate.sample_id}"
                    )
                if _metadata_semantic_signature(metadata) != semantic_signature:
                    raise ValueError(
                        f"resume semantic identity mismatch for {candidate.sample_id}"
                    )
                accepted.append(candidate.sample_id)
                if len(accepted) == count:
                    break
                continue

            if resume_frontier is not None and candidate.index < resume_frontier:
                resume_skipped.append(
                    {
                        "candidate_index": candidate.index,
                        "candidate_id": candidate.candidate_id,
                        "reason": "previously scanned gap below resume frontier",
                    }
                )
                continue

            existing_sample_id = semantic_owners.get(semantic_signature)
            if existing_sample_id is not None:
                semantic_duplicates_skipped.append(
                    {
                        "candidate_index": candidate.index,
                        "candidate_id": candidate.candidate_id,
                        "semantic_order_signature_sha256": semantic_signature,
                        "existing_sample_id": existing_sample_id,
                        "reason": (
                            "duplicate Input/Target action-order semantic signature"
                        ),
                    }
                )
                continue

            runtime = runtime_factory(
                root / candidate.split,
                use_egl,
                verify_runtime_commit,
            )
            try:
                generated = generate_scaled_candidate(
                    dataset_root=root,
                    output_root=output,
                    candidate=candidate,
                    runtime=runtime,
                    pipeline_commit=pipeline_commit,
                    transition_frames=transition_frames,
                    settle_frames=settle_frames,
                    fps=fps,
                    runtime_commit_verified=verify_runtime_commit,
                    max_source_gap_frames=max_source_gap_frames,
                )
            except (ValueError, RuntimeError) as error:
                rejected.append(
                    {
                        "candidate_index": candidate.index,
                        "candidate_id": candidate.candidate_id,
                        "reason": str(error),
                    }
                )
                continue
            finally:
                runtime.close()
                runtime = None
            accepted.append(generated.name)
            semantic_owners[semantic_signature] = generated.name
            if len(accepted) == count:
                break
    finally:
        if runtime is not None:
            runtime.close()

    report = {
        "requested_count": count,
        "accepted": accepted,
        "accepted_count": len(accepted),
        "rejected": rejected,
        "rejected_count": len(rejected),
        "resume_skipped": resume_skipped,
        "resume_skipped_count": len(resume_skipped),
        "semantic_duplicates_skipped": semantic_duplicates_skipped,
        "semantic_duplicates_skipped_count": len(semantic_duplicates_skipped),
    }
    if len(accepted) != count:
        raise InsufficientCandidatesError(report)
    return report
