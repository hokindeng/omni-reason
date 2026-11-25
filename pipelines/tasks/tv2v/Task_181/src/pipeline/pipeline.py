"""Task 181 deterministic candidate selection, rendering, and validation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .config import (
    DATASET_NAME,
    EXPECTED_SAMPLE_FILES,
    FOCUS_FRAMES_PER_INSTANCE,
    MAX_RGB_COLOR_CONVERSION_ERROR,
    MIN_HIGHLIGHT_FRAMES,
    OUTPUT_FPS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
    PipelineConfig,
)
from .render import (
    RawVideoEncoder,
    decoder,
    probe_video,
    read_exact,
    render_target,
)
from .source import Candidate, YouTubeVISSource, decode_segmentation, read_image


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
SAMPLE_ID = re.compile(rf"^{TASK_ID}_{TASK_NAME}_[0-9]{{9}}$")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different file: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary output collision: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


@dataclass(frozen=True)
class CandidateFacts:
    first_appearance_by_instance: tuple[tuple[int, int], ...]
    reappearing_instance_ids: tuple[int, ...]
    max_simultaneous_target_instances: int

    @property
    def first_appearance(self) -> dict[int, int]:
        return dict(self.first_appearance_by_instance)


@dataclass(frozen=True)
class FocusSlot:
    instance_id: int
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class HighlightEvent:
    first_frame: int
    end_frame: int
    instance_ids: tuple[int, ...]
    focus_slots: tuple[FocusSlot, ...]


class Task181Pipeline:
    def __init__(self, config: PipelineConfig, source: YouTubeVISSource):
        config.validate()
        self.config = config
        self.source = source
        self.generation_commit = self._resolve_generation_commit()
        self.local_dirty = self._worktree_dirty()
        self._facts_cache: dict[str, CandidateFacts] = {}

    def _git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.config.repository_root), *arguments],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()

    def _worktree_dirty(self) -> bool:
        return bool(
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.config.repository_root),
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout
        )

    def _resolve_generation_commit(self) -> str:
        commit = (
            resolve_clean_commit(self.config.repository_root)
            if self.config.formal
            else self._git("rev-parse", "HEAD")
        )
        if not FULL_COMMIT.fullmatch(commit):
            raise ValueError("Unable to resolve a full lowercase generation commit")
        return commit

    @staticmethod
    def prompt(category_name: str) -> str:
        value = PROMPT_TEMPLATE.format(category=category_name)
        if value.encode("utf-8").decode("utf-8") != value:
            raise ValueError("Prompt is not stable UTF-8")
        return value

    def candidates(self) -> tuple[Candidate, ...]:
        return self.source.candidates()

    @staticmethod
    def select(
        candidates: tuple[Candidate, ...],
        *,
        num_samples: int | None = None,
        sample_indices: tuple[int, ...] | None = None,
        all_samples: bool = False,
    ) -> tuple[Candidate, ...]:
        selected_modes = sum(
            value is not None and value is not False
            for value in (num_samples, sample_indices, all_samples)
        )
        if selected_modes != 1:
            raise ValueError(
                "Select exactly one of num_samples, sample_indices, or all_samples"
            )
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("num_samples must be positive")
            if num_samples > len(candidates):
                raise ValueError(
                    f"Requested {num_samples}; only {len(candidates)} candidates exist"
                )
            return candidates[:num_samples]
        if sample_indices is not None:
            if (
                not sample_indices
                or min(sample_indices) < 0
                or len(sample_indices) != len(set(sample_indices))
            ):
                raise ValueError("sample_indices must be unique non-negative integers")
            by_index = {candidate.index: candidate for candidate in candidates}
            missing = sorted(set(sample_indices) - set(by_index))
            if missing:
                raise ValueError(f"Unknown sample indices: {missing}")
            return tuple(by_index[index] for index in sorted(sample_indices))
        return candidates

    def inventory_report(self) -> dict[str, Any]:
        report = self.source.inventory_report()
        report["candidate_order"] = (
            "numeric video_id, then numeric official category_id"
        )
        report["sample_id_start"] = 0
        report["prompt_template_sha256"] = hashlib.sha256(
            PROMPT_TEMPLATE.encode("utf-8")
        ).hexdigest()
        report["inventory_sha256"] = hashlib.sha256(
            _canonical_bytes(report)
        ).hexdigest()
        return report

    @staticmethod
    def write_report(path: Path, report: dict[str, Any]) -> None:
        _write_same_or_fail(
            path,
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
        )

    def _load_source_frame(self, candidate: Candidate, frame_index: int) -> np.ndarray:
        with self.source.open_frame(candidate.video.file_names[frame_index]) as stream:
            frame = read_image(stream)
        expected = (candidate.video.height, candidate.video.width, 3)
        if frame.shape != expected:
            raise ValueError(
                f"Source frame geometry changed in {candidate.stable_key}: "
                f"{frame.shape} != {expected}"
            )
        return frame

    @staticmethod
    def _visible_masks(
        candidate: Candidate,
        frame_index: int,
    ) -> dict[int, np.ndarray]:
        visible: dict[int, np.ndarray] = {}
        for instance in candidate.instances:
            mask = decode_segmentation(
                instance.segmentations[frame_index],
                height=candidate.video.height,
                width=candidate.video.width,
            )
            if np.any(mask):
                visible[instance.id] = mask
        return visible

    def facts(self, candidate: Candidate) -> CandidateFacts:
        if candidate.sample_id in self._facts_cache:
            return self._facts_cache[candidate.sample_id]
        visible_indices: dict[int, list[int]] = {
            instance.id: [] for instance in candidate.instances
        }
        max_simultaneous = 0
        for frame_index in range(len(candidate.video.file_names)):
            visible = self._visible_masks(candidate, frame_index)
            max_simultaneous = max(max_simultaneous, len(visible))
            for instance_id in visible:
                visible_indices[instance_id].append(frame_index)
        if any(not indices for indices in visible_indices.values()):
            missing = sorted(
                instance_id
                for instance_id, indices in visible_indices.items()
                if not indices
            )
            raise ValueError(
                f"Target annotations never produce a non-empty mask in "
                f"{candidate.stable_key}: {missing}"
            )
        first = tuple(
            (instance_id, indices[0])
            for instance_id, indices in sorted(visible_indices.items())
        )
        reappearing = tuple(
            instance_id
            for instance_id, indices in sorted(visible_indices.items())
            if any(right - left > 1 for left, right in zip(indices, indices[1:]))
        )
        facts = CandidateFacts(first, reappearing, max_simultaneous)
        self._facts_cache[candidate.sample_id] = facts
        return facts

    @staticmethod
    def highlight_events(facts: CandidateFacts) -> tuple[HighlightEvent, ...]:
        grouped: dict[int, list[int]] = {}
        for instance_id, first_frame in facts.first_appearance_by_instance:
            grouped.setdefault(first_frame, []).append(instance_id)
        events: list[HighlightEvent] = []
        next_focus_frame = 0
        for first_frame, instance_ids in sorted(grouped.items()):
            focus_frame = max(first_frame, next_focus_frame)
            focus_slots: list[FocusSlot] = []
            for instance_id in sorted(instance_ids):
                end_frame = focus_frame + FOCUS_FRAMES_PER_INSTANCE
                focus_slots.append(
                    FocusSlot(
                        instance_id=instance_id,
                        start_frame=focus_frame,
                        end_frame=end_frame,
                    )
                )
                focus_frame = end_frame
            next_focus_frame = focus_frame
            events.append(
                HighlightEvent(
                    first_frame=first_frame,
                    end_frame=max(
                        first_frame + MIN_HIGHLIGHT_FRAMES,
                        focus_frame,
                    ),
                    instance_ids=tuple(sorted(instance_ids)),
                    focus_slots=tuple(focus_slots),
                )
            )
        return tuple(events)

    def _expected_frames(
        self,
        candidate: Candidate,
        facts: CandidateFacts,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        first = facts.first_appearance
        events = self.highlight_events(facts)
        for frame_index in range(len(candidate.video.file_names)):
            source = self._load_source_frame(candidate, frame_index)
            visible = self._visible_masks(candidate, frame_index)
            count = sum(first_frame <= frame_index for first_frame in first.values())
            outline_masks = tuple(
                visible[instance_id]
                for event in events
                if event.first_frame <= frame_index < event.end_frame
                for instance_id in event.instance_ids
                if instance_id in visible
            )
            focus_masks = tuple(
                visible[slot.instance_id]
                for event in events
                for slot in event.focus_slots
                if (
                    slot.start_frame <= frame_index < slot.end_frame
                    and slot.instance_id in visible
                )
            )
            target, change_region = render_target(
                source,
                count=count,
                max_count=len(candidate.instances),
                outline_masks=outline_masks,
                focus_masks=focus_masks,
            )
            yield source, target, change_region

    def _encode_pair(
        self,
        candidate: Candidate,
        facts: CandidateFacts,
        input_path: Path,
        target_path: Path,
    ) -> None:
        input_encoder = RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=input_path,
            width=candidate.video.width,
            height=candidate.video.height,
        )
        target_encoder = RawVideoEncoder(
            ffmpeg=self.config.ffmpeg,
            destination=target_path,
            width=candidate.video.width,
            height=candidate.video.height,
        )
        try:
            for source, target, _ in self._expected_frames(candidate, facts):
                input_encoder.write(source)
                target_encoder.write(target)
            input_encoder.finish()
            target_encoder.finish()
        except Exception:
            input_encoder.terminate()
            target_encoder.terminate()
            raise

    def _metadata(
        self,
        candidate: Candidate,
        facts: CandidateFacts,
    ) -> dict[str, Any]:
        frame_names_digest = hashlib.sha256(
            _canonical_bytes(list(candidate.video.file_names))
        ).hexdigest()
        optional = {
            "video_id": candidate.video.id,
            "category_id": candidate.category.id,
            "category_name": candidate.category.name,
            "source_frame_count": len(candidate.video.file_names),
            "source_frame_names_sha256": frame_names_digest,
            "target_instance_ids": [instance.id for instance in candidate.instances],
            "target_instance_count": len(candidate.instances),
            "first_appearance_frame_by_instance": {
                str(instance_id): frame_index
                for instance_id, frame_index in facts.first_appearance_by_instance
            },
            "reappearing_instance_ids": list(facts.reappearing_instance_ids),
            "distractor_category_ids": list(candidate.distractor_category_ids),
            "max_simultaneous_target_instances": (
                facts.max_simultaneous_target_instances
            ),
        }
        metadata: dict[str, Any] = {
            "schema_version": "1.2",
            "sample_id": candidate.sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": TASK_MODALITY,
            },
            "source": {
                "dataset": DATASET_NAME,
                "split": "train",
                "sample_id": candidate.stable_key,
                "uri": f"{self.config.raw_s3_prefix.rstrip('/')}/",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": candidate.video.width,
                    "height": candidate.video.height,
                    "fps": OUTPUT_FPS,
                    "num_frames": len(candidate.video.file_names),
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": candidate.video.width,
                    "height": candidate.video.height,
                    "fps": OUTPUT_FPS,
                    "num_frames": len(candidate.video.file_names),
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.generation_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def _verify_pixels(
        self,
        candidate: Candidate,
        facts: CandidateFacts,
        input_path: Path,
        target_path: Path,
    ) -> None:
        width = candidate.video.width
        height = candidate.video.height
        frame_bytes = width * height * 3
        input_decoder = decoder(self.config.ffmpeg, input_path)
        target_decoder = decoder(self.config.ffmpeg, target_path)
        if (
            input_decoder.stdout is None
            or input_decoder.stderr is None
            or target_decoder.stdout is None
            or target_decoder.stderr is None
        ):
            raise RuntimeError("FFmpeg decoder pipes are unavailable")
        try:
            for frame_index, (source, expected_target, change_region) in enumerate(
                self._expected_frames(candidate, facts)
            ):
                input_bytes = read_exact(input_decoder.stdout, frame_bytes)
                target_bytes = read_exact(target_decoder.stdout, frame_bytes)
                if len(input_bytes) != frame_bytes or len(target_bytes) != frame_bytes:
                    raise ValueError(f"Short decoded frame at index {frame_index}")
                observed_input = np.frombuffer(input_bytes, dtype=np.uint8).reshape(
                    height, width, 3
                )
                observed_target = np.frombuffer(target_bytes, dtype=np.uint8).reshape(
                    height, width, 3
                )
                input_error = int(
                    np.max(
                        np.abs(
                            observed_input.astype(np.int16) - source.astype(np.int16)
                        )
                    )
                )
                target_error = int(
                    np.max(
                        np.abs(
                            observed_target.astype(np.int16)
                            - expected_target.astype(np.int16)
                        )
                    )
                )
                if input_error > MAX_RGB_COLOR_CONVERSION_ERROR:
                    raise ValueError(
                        f"Input color conversion error {input_error} at frame {frame_index}"
                    )
                if target_error > MAX_RGB_COLOR_CONVERSION_ERROR:
                    raise ValueError(
                        f"Target color conversion error {target_error} at frame {frame_index}"
                    )
                if np.any(
                    observed_input[~change_region] != observed_target[~change_region]
                ):
                    raise ValueError(
                        "Target changed decoded pixels outside the counter/highlight "
                        f"region at frame {frame_index}"
                    )
            if input_decoder.stdout.read(1) or target_decoder.stdout.read(1):
                raise ValueError("Output video contains unexpected extra frames")
            input_stderr = input_decoder.stderr.read().decode("utf-8", errors="replace")
            target_stderr = target_decoder.stderr.read().decode(
                "utf-8", errors="replace"
            )
            input_code = input_decoder.wait()
            target_code = target_decoder.wait()
            if input_code != 0 or target_code != 0:
                raise RuntimeError(
                    "FFmpeg decode failed: "
                    f"input={input_stderr.strip()} target={target_stderr.strip()}"
                )
        finally:
            for process in (input_decoder, target_decoder):
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                if process.stdout is not None and not process.stdout.closed:
                    process.stdout.close()
                if process.stderr is not None and not process.stderr.closed:
                    process.stderr.close()

    def validate_sample(self, candidate: Candidate, path: Path) -> None:
        if path.name != candidate.sample_id or not SAMPLE_ID.fullmatch(path.name):
            raise ValueError(f"Invalid Task 181 sample directory: {path}")
        files = {item.name for item in path.iterdir() if item.is_file()}
        if files != EXPECTED_SAMPLE_FILES:
            raise ValueError(f"Sample does not contain exactly four files: {path}")
        if any((path / name).stat().st_size <= 0 for name in files):
            raise ValueError(f"Sample contains an empty file: {path}")
        expected_prompt = self.prompt(candidate.category.name).encode("utf-8")
        if (path / "prompt.txt").read_bytes() != expected_prompt:
            raise ValueError(f"Prompt bytes do not match the frozen template: {path}")
        facts = self.facts(candidate)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=self.generation_commit,
            require_1_2=True,
        )
        if metadata != self._metadata(candidate, facts):
            raise ValueError(
                f"Metadata does not match the official source facts: {path}"
            )
        expected_encoding = {
            "codec_name": "h264",
            "profile": "High 4:4:4 Predictive",
            "pixel_format": "yuv444p",
            "color_range": "tv",
            "color_space": "bt709",
            "color_transfer": "bt709",
            "color_primaries": "bt709",
        }
        for role in ("input", "target"):
            observed = probe_video(self.config.ffprobe, path / f"{role}_video.mp4")
            for field, expected in expected_encoding.items():
                if observed[field] != expected:
                    raise ValueError(
                        f"{role} {field} is {observed[field]!r}, expected {expected!r}"
                    )
            declared = metadata["media"][role]
            for field in ("width", "height", "num_frames"):
                if observed[field] != declared[field]:
                    raise ValueError(f"{role} {field} disagrees with metadata")
            if abs(float(observed["fps"]) - float(declared["fps"])) > 1e-9:
                raise ValueError(f"{role} FPS disagrees with metadata")
        if metadata["media"]["input"] != {
            **metadata["media"]["target"],
            "file": "input_video.mp4",
        }:
            raise ValueError("Task 181 Input and Target must be frame-aligned")
        self._verify_pixels(
            candidate,
            facts,
            path / "input_video.mp4",
            path / "target_video.mp4",
        )

    def _generate_one(self, candidate: Candidate) -> tuple[Path, str]:
        destination = self.config.output_root / candidate.sample_id
        if destination.exists():
            self.validate_sample(candidate, destination)
            return destination, "skipped-valid-existing"
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        temporary_parent = Path(
            tempfile.mkdtemp(
                prefix=f".{candidate.sample_id}-",
                dir=self.config.output_root,
            )
        )
        temporary = temporary_parent / candidate.sample_id
        temporary.mkdir()
        try:
            facts = self.facts(candidate)
            self._encode_pair(
                candidate,
                facts,
                temporary / "input_video.mp4",
                temporary / "target_video.mp4",
            )
            (temporary / "prompt.txt").write_bytes(
                self.prompt(candidate.category.name).encode("utf-8")
            )
            (temporary / "metadata.json").write_text(
                json.dumps(
                    self._metadata(candidate, facts),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            self.validate_sample(candidate, temporary)
            temporary.rename(destination)
            temporary_parent.rmdir()
        except Exception:
            shutil.rmtree(temporary_parent, ignore_errors=True)
            raise
        return destination, "generated"

    def generate(self, candidates: Iterable[Candidate]) -> tuple[dict[str, Any], ...]:
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            destination, status = self._generate_one(candidate)
            results.append(
                {
                    "sample_id": candidate.sample_id,
                    "candidate_index": candidate.index,
                    "stable_key": candidate.stable_key,
                    "category": candidate.category.name,
                    "risk_strata": list(candidate.risk_strata),
                    "status": status,
                    "output": str(destination),
                }
            )
        return tuple(results)
