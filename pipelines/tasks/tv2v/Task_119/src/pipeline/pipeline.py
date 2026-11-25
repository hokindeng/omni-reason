"""Deterministic Carla-RS + BS-RSC Task 119 pipeline with source preflight."""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from core import (
    TaskSample,
    compute_sample_fingerprint,
    validate_sample,
    video_metadata,
    write_sample,
)

from .config import (
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    TASK_ID,
    TASK_NAME,
)
from .sources import SceneSource, discover_scenes
from .video import decode_png, validate_round_trip, write_video_pair

EXPECTED_STRUCTURAL_CANDIDATES = {"Carla-RS": 251, "BS-RSC": 81}
EXPECTED_CANDIDATES = {"Carla-RS": 250, "BS-RSC": 81}
APPROVED_SOURCE_EXCLUSIONS = {
    "train/Carla_town01/seq_27": (("input", "0000"),),
}


@dataclass(frozen=True)
class WindowCandidate:
    """A five-frame, stride-one Carla-RS window; shares its source readers."""
    scene: SceneSource
    frame_ids: tuple[str, ...]

    @property
    def stable_key(self) -> str:
        return f"{self.scene.stable_key}/frames_{self.frame_ids[0]}_{self.frame_ids[-1]}"

    def __getattr__(self, name):
        return getattr(self.scene, name)


def build_window_candidates(scenes: list[SceneSource]) -> list[WindowCandidate]:
    return [
        WindowCandidate(scene, tuple(scene.frame_ids[start:start + 5]))
        for scene in scenes if scene.dataset == "Carla-RS"
        for start in range(len(scene.frame_ids) - 4)
    ]


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    source_filter: str | None = None
    mode: str = "scenes"

    def validate(self) -> None:
        if self.mode not in {"scenes", "carla-windows"}:
            raise ValueError("mode must be scenes or carla-windows")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None:
            minimum = 0 if self.mode == "carla-windows" else 1
            if not self.candidate_indices or any(index < minimum for index in self.candidate_indices):
                raise ValueError(f"candidate_indices must be unique integers starting at {minimum} for {self.mode}")
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate_indices must be unique")


def _media(file: str, observed: dict[str, int | float]) -> dict[str, str | int | float]:
    return {
        "file": file,
        "width": int(observed["width"]),
        "height": int(observed["height"]),
        "fps": float(observed["fps"]),
        "num_frames": int(observed["num_frames"]),
    }


def _metadata(sample_id: str, scene: SceneSource | WindowCandidate, input_video: Path, target_video: Path) -> dict:
    input_media = video_metadata(input_video)
    target_media = video_metadata(target_video)
    for role, media in (("input", input_media), ("target", target_media)):
        if (
            int(media["width"]), int(media["height"]), int(media["num_frames"])
        ) != (scene.width, scene.height, len(scene.frame_ids)) or (
            abs(float(media["fps"]) - scene.fps) > 0.01
        ):
            raise ValueError(
                f"{role} media violates {scene.dataset} Task 119 contract: {media}"
            )
    source_scene = scene.scene if isinstance(scene, WindowCandidate) else scene
    if scene.dataset == "Carla-RS":
        source_uri = (
            f"{RAW_S3_URI}{scene.archive_name}#{source_scene.stable_key}/"
            f"{scene.frame_ids[0]}_rs.png-{scene.frame_ids[-1]}_rs.png"
        )
    else:
        source_uri = (
            f"{RAW_S3_URI}{scene.archive_name}#"
            f"BS-RSC/{scene.stable_key}/RS/{scene.frame_ids[0]}.png-"
            f"BS-RSC/{scene.stable_key}/RS/{scene.frame_ids[-1]}.png;"
            f"BS-RSC/{scene.stable_key}/GS/{scene.frame_ids[0]}.png-"
            f"BS-RSC/{scene.stable_key}/GS/{scene.frame_ids[-1]}.png"
        )
    optional_window = {
        "scene": source_scene.scene,
        "first_frame_id": scene.frame_ids[0],
        "last_frame_id": scene.frame_ids[-1],
        "num_frames": len(scene.frame_ids),
    }
    if scene.town is not None:
        optional_window = {"town": scene.town, **optional_window}
    metadata = {
        "schema_version": "1.1",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": scene.dataset,
            "split": scene.split,
            "sample_id": scene.stable_key,
            "uri": source_uri,
        },
        "media": {
            "input": _media("input_video.mp4", input_media),
            "target": _media("target_video.mp4", target_media),
        },
        "pipeline": {"name": f"{TASK_ID}_{TASK_NAME}_data-pipeline", "version": "1.2.0-full-window-expansion" if isinstance(scene, WindowCandidate) else PIPELINE_VERSION},
        "optional": {"source_window": optional_window},
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _preflight_scenes(scenes: list[SceneSource]) -> list[SceneSource]:
    """Decode every required frame and admit only the approved Carla-RS exclusion."""
    failures: dict[str, list[tuple[str, str]]] = {}
    for scene in scenes:
        for role, reader in (("input", scene.read_input), ("target", scene.read_target)):
            for frame_id in scene.frame_ids:
                try:
                    frame = decode_png(
                        reader(frame_id),
                        f"{scene.stable_key}/{frame_id}_{'rs' if role == 'input' else 'gs_m'}.png",
                    )
                    if frame.shape != (scene.height, scene.width, 3):
                        raise ValueError(
                            f"expected {scene.width}x{scene.height} RGB, observed shape {frame.shape}"
                        )
                except Exception:
                    failures.setdefault(scene.stable_key, []).append((role, frame_id))

    observed = {
        key: tuple(sorted(items))
        for key, items in sorted(failures.items())
    }
    if observed != APPROVED_SOURCE_EXCLUSIONS:
        raise ValueError(
            "Source decode exclusions differ from the source contract: "
            f"expected={APPROVED_SOURCE_EXCLUSIONS}, observed={observed}"
        )
    return [scene for scene in scenes if scene.stable_key not in observed]


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        config.validate()

    def _select(self, indexed: list[tuple[int, SceneSource]]) -> list[tuple[int, SceneSource]]:
        if self.config.source_filter:
            token = self.config.source_filter.lower()
            indexed = [
                (index, scene)
                for index, scene in indexed
                if token in f"{scene.dataset}/{scene.stable_key}".lower()
            ]
            if not indexed:
                raise ValueError(f"source_filter matched no candidates: {self.config.source_filter}")
        if self.config.candidate_indices is not None:
            requested = set(self.config.candidate_indices)
            selected = [(index, scene) for index, scene in indexed if index in requested]
            missing = requested - {index for index, _ in selected}
            if missing:
                raise ValueError(f"candidate indices unavailable after filtering: {sorted(missing)}")
            return selected
        if self.config.num_samples is not None:
            return indexed[:self.config.num_samples]
        return indexed

    def run(self) -> list[Path]:
        all_scenes = discover_scenes(self.config.dataset_root)
        try:
            window_mode = self.config.mode == "carla-windows"
            source_scenes = [scene for scene in all_scenes if scene.dataset == "Carla-RS"] if window_mode else all_scenes
            expected_structural = {"Carla-RS": 251} if window_mode else EXPECTED_STRUCTURAL_CANDIDATES
            expected_usable = {"Carla-RS": 250} if window_mode else EXPECTED_CANDIDATES
            structural_counts = {
                dataset: sum(scene.dataset == dataset for scene in source_scenes)
                for dataset in expected_structural
            }
            if structural_counts != expected_structural:
                raise ValueError(
                    "Structural source counts differ from the source contract: "
                    f"expected={expected_structural}, observed={structural_counts}"
                )
            scenes = _preflight_scenes(source_scenes)
            usable_counts = {
                dataset: sum(scene.dataset == dataset for scene in scenes)
                for dataset in expected_usable
            }
            if usable_counts != expected_usable:
                raise ValueError(
                    "Usable source counts differ from the source contract: "
                    f"expected={expected_usable}, observed={usable_counts}"
                )
            candidates = build_window_candidates(scenes) if window_mode else scenes
            if window_mode and len(candidates) != 1500:
                raise ValueError(f"Expected 1500 Carla windows, found {len(candidates)}")
            selected = self._select(list(enumerate(candidates, start=0 if window_mode else 1)))
            output_root = Path(self.config.output_root).expanduser().resolve()
            outputs: list[Path] = []
            for existing_metadata in output_root.glob("*/metadata.json"):
                existing_version = json.loads(existing_metadata.read_text())["pipeline"]["version"]
                if (existing_version == "1.2.0-full-window-expansion") != window_mode:
                    raise FileExistsError("Use separate output directories for scenes and carla-windows")
            for candidate_index, scene in selected:
                sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
                destination = output_root / sample_id
                if destination.exists():
                    validate_sample(destination)
                    expected = _metadata(
                        sample_id, scene,
                        destination / "input_video.mp4", destination / "target_video.mp4",
                    )
                    existing = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
                    if existing["identity"]["sample_fingerprint"] != expected["identity"]["sample_fingerprint"]:
                        raise FileExistsError(
                            f"Existing sample identity differs and will not be overwritten: {destination}"
                        )
                    validate_round_trip(
                        destination / "input_video.mp4",
                        [scene.read_input(frame_id) for frame_id in scene.frame_ids], "input",
                    )
                    validate_round_trip(
                        destination / "target_video.mp4",
                        [scene.read_target(frame_id) for frame_id in scene.frame_ids], "target",
                    )
                    outputs.append(destination)
                    print(f"skipped valid existing {sample_id}")
                    continue
                with tempfile.TemporaryDirectory(prefix="task119-") as temporary:
                    temporary_root = Path(temporary)
                    input_video = temporary_root / "input_video.mp4"
                    target_video = temporary_root / "target_video.mp4"
                    pairs = [
                        (scene.read_input(frame_id), scene.read_target(frame_id), frame_id)
                        for frame_id in scene.frame_ids
                    ]
                    frame_count, width, height = write_video_pair(
                        pairs, input_video, target_video, scene.fps
                    )
                    if (frame_count, width, height) != (
                        len(scene.frame_ids), scene.width, scene.height
                    ):
                        raise ValueError(
                            f"Source media violates {scene.dataset} Task 119 contract "
                            f"for {scene.stable_key}: "
                            f"{frame_count} frames at {width}x{height}"
                        )
                    input_psnr = validate_round_trip(input_video, [pair[0] for pair in pairs], "input")
                    target_psnr = validate_round_trip(target_video, [pair[1] for pair in pairs], "target")
                    metadata = _metadata(sample_id, scene, input_video, target_video)
                    destination = write_sample(
                        TaskSample(sample_id, input_video, target_video, PROMPT, metadata), output_root
                    )
                validate_sample(destination)
                outputs.append(destination)
                print(
                    f"generated {sample_id} from {scene.stable_key}; "
                    f"round-trip min PSNR input={input_psnr:.2f} dB target={target_psnr:.2f} dB"
                )
        finally:
            for scene in all_scenes:
                scene.close()
        if not outputs:
            raise RuntimeError("No samples were generated or resumed")
        return outputs
