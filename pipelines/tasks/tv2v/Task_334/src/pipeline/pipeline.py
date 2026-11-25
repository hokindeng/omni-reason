"""Task_334 deterministic single-view to multi-shot recinematography pipeline."""

from __future__ import annotations

import hashlib
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import TaskSample, validate_sample, write_sample

from .camera import build_prompt, build_shot_plan, load_extrinsics
from .candidates import Candidate, candidate_from_index, selected_candidates
from .composition import (
    IneligibleCandidateError,
    YoloXPersonDetector,
    select_target_cameras,
)
from .config import (
    CAMERAS,
    CAMERA_CONFIGURATION_FACTS,
    DATASET_DIRECTORY,
    EXPECTED_CANDIDATES,
    FPS,
    HEIGHT,
    NUM_FRAMES,
    PIPELINE_VERSION,
    RAW_S3_URI,
    SOURCE_DATASET,
    SOURCE_REVISION,
    SPLIT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .render import (
    render_input,
    render_target,
    validate_raw_video,
    validate_rendered_video,
)

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class PipelineConfig:
    source_root: Path
    output_root: Path
    pipeline_commit: str
    person_detector_model: Path
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None

    def validate(self) -> None:
        if not FULL_COMMIT.fullmatch(self.pipeline_commit):
            raise ValueError("pipeline_commit must be a full lowercase commit SHA")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None and (
            not self.candidate_indices
            or len(set(self.candidate_indices)) != len(self.candidate_indices)
            or any(
                index < 0 or index >= EXPECTED_CANDIDATES
                for index in self.candidate_indices
            )
        ):
            raise ValueError("candidate_indices are empty, duplicated, or out of range")


def _scene_directory(source_root: Path, candidate: Candidate) -> Path:
    return (
        source_root
        / DATASET_DIRECTORY
        / SPLIT
        / candidate.camera_configuration
        / candidate.scene_name
    )


def _source(candidate: Candidate) -> dict[str, str]:
    member = (
        f"{DATASET_DIRECTORY}/{candidate.scene_relative_path}/"
        f"videos/{candidate.source_camera}.mp4"
    )
    return {
        "dataset": SOURCE_DATASET,
        "split": SPLIT,
        "sample_id": candidate.source_id,
        "uri": f"{RAW_S3_URI}inventory.json#{member}",
    }


def _optional(candidate: Candidate, shot_plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "camera_configuration": dict(
            CAMERA_CONFIGURATION_FACTS[candidate.camera_configuration]
        ),
        "source_camera": candidate.source_camera,
        "shot_plan": shot_plan,
    }


def _sample_id(candidate: Candidate) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate.index + 1:09d}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_task_sample(
    directory: Path,
    *,
    expected_commit: str,
    expected_candidate: Candidate,
    expected_prompt: str,
    expected_shot_plan: dict[str, Any],
) -> None:
    metadata = validate_sample(directory, expected_commit=expected_commit)
    if metadata["sample_id"] != _sample_id(expected_candidate):
        raise ValueError("sample ID does not match the deterministic candidate index")
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("metadata task identity does not match Task_334")
    if metadata["source"] != _source(expected_candidate):
        raise ValueError("metadata source identity does not match the candidate")
    if metadata["pipeline"] != {
        "name": TASK_NAME,
        "version": PIPELINE_VERSION,
        "commit": expected_commit,
    }:
        raise ValueError("metadata pipeline identity is not exact")
    expected_optional = _optional(expected_candidate, expected_shot_plan)
    if metadata["optional"] != expected_optional:
        raise ValueError("metadata shot plan does not match the deterministic target")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != expected_prompt.rstrip() + "\n":
        raise ValueError("Prompt bytes do not describe the exact target shot plan")

    for role in ("input", "target"):
        media = metadata["media"][role]
        if (
            media["width"] != WIDTH
            or media["height"] != HEIGHT
            or media["num_frames"] != NUM_FRAMES
            or abs(float(media["fps"]) - FPS) > 1e-6
        ):
            raise ValueError(f"{role} media violates the frozen 81-frame contract")
        validate_rendered_video(directory / f"{role}_video.mp4")
    if _sha256(directory / "input_video.mp4") == _sha256(
        directory / "target_video.mp4"
    ):
        raise ValueError("target video is accidentally identical to input video")


def build_candidate_context(
    source_root: Path,
    candidate: Candidate,
    detector: YoloXPersonDetector,
) -> tuple[Path, Candidate, dict[str, Any], str]:
    scene = _scene_directory(source_root, candidate)
    videos = scene / "videos"
    extrinsics_path = scene / "cameras" / "camera_extrinsics.json"
    if not extrinsics_path.is_file():
        raise ValueError(f"missing camera extrinsics: {extrinsics_path}")
    for camera in CAMERAS:
        validate_raw_video(videos / f"{camera}.mp4")
    extrinsics = load_extrinsics(extrinsics_path)
    (
        resolved_candidate,
        input_compositions,
        compositions,
        selection_audit,
    ) = select_target_cameras(
        candidate=candidate,
        scene_videos=videos,
        extrinsics=extrinsics,
        detector=detector,
    )
    shot_plan = build_shot_plan(
        resolved_candidate,
        extrinsics,
        input_compositions,
        compositions,
        selection_audit,
    )
    prompt = build_prompt(shot_plan)
    return scene, resolved_candidate, shot_plan, prompt


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()
        self.detector = YoloXPersonDetector(config.person_detector_model)

    def _candidate_context(
        self, candidate: Candidate
    ) -> tuple[Path, Candidate, dict[str, Any], str]:
        return build_candidate_context(
            self.config.source_root, candidate, self.detector
        )

    def run(self) -> tuple[Path, ...]:
        if self.config.num_samples is not None:
            candidates = (
                candidate_from_index(index) for index in range(EXPECTED_CANDIDATES)
            )
        else:
            candidates = iter(
                selected_candidates(
                    num_samples=None,
                    candidate_indices=self.config.candidate_indices,
                )
            )
        results: list[Path] = []
        written = 0
        skipped = 0
        ineligible = 0
        scanned = 0
        for candidate in candidates:
            scanned += 1
            try:
                scene, candidate, shot_plan, prompt = self._candidate_context(candidate)
            except IneligibleCandidateError:
                if self.config.candidate_indices is not None:
                    raise
                ineligible += 1
                continue
            destination = self.config.output_root / _sample_id(candidate)
            if destination.exists():
                validate_task_sample(
                    destination,
                    expected_commit=self.config.pipeline_commit,
                    expected_candidate=candidate,
                    expected_prompt=prompt,
                    expected_shot_plan=shot_plan,
                )
                skipped += 1
                results.append(destination)
                if (
                    self.config.num_samples is not None
                    and len(results) >= self.config.num_samples
                ):
                    break
                continue

            with tempfile.TemporaryDirectory(prefix="task334-render-") as temporary:
                temporary_root = Path(temporary)
                input_video = temporary_root / "input_video.mp4"
                target_video = temporary_root / "target_video.mp4"
                render_input(
                    scene / "videos" / f"{candidate.source_camera}.mp4", input_video
                )
                render_target(scene / "videos", candidate.segments, target_video)
                validate_rendered_video(input_video)
                validate_rendered_video(target_video)
                state, path = write_sample(
                    TaskSample(
                        sample_id=_sample_id(candidate),
                        input_video=input_video,
                        target_video=target_video,
                        prompt=prompt,
                        task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                        source=_source(candidate),
                        pipeline={
                            "name": TASK_NAME,
                            "version": PIPELINE_VERSION,
                            "commit": self.config.pipeline_commit,
                        },
                        optional=_optional(candidate, shot_plan),
                    ),
                    self.config.output_root,
                )
            if state != "written":
                raise ValueError("new sample did not perform one atomic create")
            validate_task_sample(
                path,
                expected_commit=self.config.pipeline_commit,
                expected_candidate=candidate,
                expected_prompt=prompt,
                expected_shot_plan=shot_plan,
            )
            written += 1
            results.append(path)
            if (
                self.config.num_samples is not None
                and len(results) >= self.config.num_samples
            ):
                break
        if (
            self.config.num_samples is not None
            and len(results) != self.config.num_samples
        ):
            raise ValueError(
                f"only {len(results)} eligible samples exist; "
                f"requested {self.config.num_samples}"
            )
        print(
            f"Task_334 complete: scanned={scanned} eligible={len(results)} "
            f"ineligible={ineligible} written={written} skipped={skipped} "
            f"revision={SOURCE_REVISION}"
        )
        return tuple(results)


def candidate_for_sample_id(sample_id: str) -> Candidate:
    prefix = f"{TASK_ID}_{TASK_NAME}_"
    if not sample_id.startswith(prefix):
        raise ValueError("sample ID does not belong to Task_334")
    suffix = sample_id.removeprefix(prefix)
    if len(suffix) != 9 or not suffix.isdigit():
        raise ValueError("sample ID suffix must be nine digits")
    return candidate_from_index(int(suffix) - 1)
