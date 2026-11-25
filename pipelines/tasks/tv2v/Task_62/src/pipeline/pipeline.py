"""Deterministic Sintel left-view to right-view sample pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, TypeVar

from core.base import (
    TaskSample,
    resolve_clean_commit,
    sample_fingerprint,
    validate_sample,
    write_sample,
)
from src.pipeline.dynamic_replica import (
    DynamicReplicaCandidate,
    FPS as DYNAMIC_REPLICA_FPS,
    HEIGHT as DYNAMIC_REPLICA_HEIGHT,
    PIPELINE_NAME as DYNAMIC_REPLICA_PIPELINE_NAME,
    PIPELINE_VERSION as DYNAMIC_REPLICA_PIPELINE_VERSION,
    PROMPT as DYNAMIC_REPLICA_PROMPT,
    WIDTH as DYNAMIC_REPLICA_WIDTH,
    candidates as dynamic_replica_candidates,
)
from src.pipeline.config import (
    BASELINE_CM,
    EXPECTED_CANDIDATES,
    FPS,
    HEIGHT,
    MAX_FRAMES,
    PASSES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_ROOT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)


FRAME_RE = re.compile(r"^frame_(\d{4})\.png$")
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class Candidate:
    index: int
    scene: str
    render_pass: str
    left_directory: Path
    right_directory: Path
    frame_numbers: tuple[int, ...]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"


def _frames(directory: Path) -> tuple[int, ...]:
    if not directory.is_dir():
        raise ValueError(f"missing source directory: {directory}")
    entries = sorted(directory.iterdir())
    unexpected = [path.name for path in entries if path.is_file() and not FRAME_RE.fullmatch(path.name)]
    if unexpected:
        raise ValueError(f"unexpected source files in {directory}: {unexpected[:3]}")
    paths = [path for path in entries if path.is_file() and FRAME_RE.fullmatch(path.name)]
    numbers = tuple(int(FRAME_RE.fullmatch(path.name).group(1)) for path in paths)
    if not numbers or numbers != tuple(range(1, len(numbers) + 1)):
        raise ValueError(f"frames must be contiguous from 1 in {directory}")
    if len(numbers) > MAX_FRAMES:
        raise ValueError(f"frame count exceeds {MAX_FRAMES} in {directory}")
    if any(path.stat().st_size == 0 for path in paths):
        raise ValueError(f"zero-byte source frame in {directory}")
    return numbers


def candidates(source_root: Path, *, expected_count: int = EXPECTED_CANDIDATES) -> list[Candidate]:
    roots = {
        (render_pass, view): source_root / "training" / f"{render_pass}_{view}"
        for render_pass in PASSES
        for view in ("left", "right")
    }
    for root in roots.values():
        if not root.is_dir():
            raise ValueError(f"missing Sintel source root: {root}")
    scene_sets = [
        {path.name for path in root.iterdir() if path.is_dir()} for root in roots.values()
    ]
    if not scene_sets or set.intersection(*scene_sets) != set.union(*scene_sets):
        raise ValueError("scene inventory differs across clean/final left/right roots")
    result: list[Candidate] = []
    for scene in sorted(set.intersection(*scene_sets)):
        for render_pass in PASSES:
            left = roots[(render_pass, "left")] / scene
            right = roots[(render_pass, "right")] / scene
            result.append(
                Candidate(len(result), scene, render_pass, left, right, ())
            )
    if len(result) != expected_count:
        raise ValueError(
            f"expected exactly {expected_count} Sintel candidates, found {len(result)}"
        )
    return result


class IndexedCandidate(Protocol):
    index: int

    @property
    def sample_id(self) -> str: ...


IndexedCandidateType = TypeVar(
    "IndexedCandidateType",
    Candidate,
    DynamicReplicaCandidate,
)


def discover_candidates(
    dataset: str,
    source_root: Path,
) -> list[Candidate] | list[DynamicReplicaCandidate]:
    if dataset == "sintel":
        return candidates(source_root)
    if dataset == "dynamic-replica":
        return dynamic_replica_candidates(source_root)
    raise ValueError(f"unsupported dataset: {dataset}")


def select_candidates(
    all_candidates: list[IndexedCandidateType],
    *,
    num_samples: int | None,
    candidate_indices: list[int],
) -> list[IndexedCandidateType]:
    if num_samples is not None and num_samples < 0:
        raise ValueError("--num-samples must be non-negative")
    if candidate_indices:
        if num_samples is not None:
            raise ValueError("--candidate-index and --num-samples are mutually exclusive")
        requested = sorted(set(candidate_indices))
        if requested != candidate_indices:
            raise ValueError("--candidate-index values must be unique and ascending")
        by_index = {candidate.index: candidate for candidate in all_candidates}
        missing = [index for index in requested if index not in by_index]
        if missing:
            raise ValueError(
                f"--candidate-index is outside the selected dataset range: {missing}"
            )
        return [by_index[index] for index in requested]
    return all_candidates[:num_samples] if num_samples is not None else all_candidates


def _print_discovery(
    dataset: str,
    selected: list[Candidate] | list[DynamicReplicaCandidate],
) -> None:
    for candidate in selected:
        record: dict[str, object] = {
            "dataset": dataset,
            "index": candidate.index,
            "sample_id": candidate.sample_id,
        }
        if isinstance(candidate, DynamicReplicaCandidate):
            record.update(
                {
                    "split": candidate.split,
                    "archive": candidate.archive_path.name,
                    "scene": candidate.scene,
                    "first_frame": candidate.first_frame,
                    "last_frame": candidate.last_frame,
                    "num_frames": len(candidate.frame_numbers),
                }
            )
        else:
            record.update(
                {
                    "split": "training",
                    "scene": candidate.scene,
                    "render_pass": candidate.render_pass,
                }
            )
        print(json.dumps(record, sort_keys=True))


def validate_candidate(candidate: Candidate) -> Candidate:
    left_frames = _frames(candidate.left_directory)
    right_frames = _frames(candidate.right_directory)
    if left_frames != right_frames:
        raise ValueError(
            f"left/right frame mismatch for {candidate.scene}/{candidate.render_pass}"
        )
    return replace(candidate, frame_numbers=left_frames)


def _sequence_digest(directory: Path, numbers: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    for number in numbers:
        with (directory / f"frame_{number:04d}.png").open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _encode(
    directory: Path,
    output: Path,
    frame_count: int,
    *,
    fps: int = FPS,
) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-framerate",
        str(fps),
        "-start_number",
        "1",
        "-i",
        str(directory / "frame_%04d.png"),
        "-frames:v",
        str(frame_count),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    subprocess.run(command, check=True)


def _metadata(candidate: Candidate) -> dict[str, object]:
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    source = {
        "dataset": "MPI Sintel Stereo",
        "split": "training",
        "sample_id": f"{candidate.scene}/{candidate.render_pass}",
        "uri": f"{RAW_ROOT}/{candidate.render_pass}_left/{candidate.scene}/",
    }
    optional = {
        "source_scene": candidate.scene,
        "render_pass": candidate.render_pass,
        "right_source_uri": f"{RAW_ROOT}/{candidate.render_pass}_right/{candidate.scene}/",
        "frame_start": candidate.frame_numbers[0],
        "frame_end_inclusive": candidate.frame_numbers[-1],
        "frame_count": len(candidate.frame_numbers),
        "baseline_cm": BASELINE_CM,
        "stereo_mapping": "left_to_right",
    }
    metadata: dict[str, object] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "num_frames": len(candidate.frame_numbers),
            },
            "target": {
                "file": "target_video.mp4",
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "num_frames": len(candidate.frame_numbers),
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": resolve_clean_commit(REPOSITORY_ROOT),
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def _dynamic_replica_metadata(
    candidate: DynamicReplicaCandidate,
) -> dict[str, object]:
    task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
    source = {
        "dataset": "Dynamic Replica",
        "split": candidate.split,
        "sample_id": (
            f"{candidate.scene}/frames_"
            f"{candidate.first_frame:04d}-{candidate.last_frame:04d}"
        ),
        "uri": candidate.archive_uri,
    }
    optional = {
        "archive_member_left": candidate.left_member_root,
        "archive_member_right": candidate.right_member_root,
        "source_scene": candidate.scene,
        "frame_start": candidate.first_frame,
        "frame_end_inclusive": candidate.last_frame,
        "frame_count": len(candidate.frame_numbers),
        "stereo_mapping": "left_to_right",
    }
    metadata: dict[str, object] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": DYNAMIC_REPLICA_WIDTH,
                "height": DYNAMIC_REPLICA_HEIGHT,
                "fps": float(DYNAMIC_REPLICA_FPS),
                "num_frames": len(candidate.frame_numbers),
            },
            "target": {
                "file": "target_video.mp4",
                "width": DYNAMIC_REPLICA_WIDTH,
                "height": DYNAMIC_REPLICA_HEIGHT,
                "fps": float(DYNAMIC_REPLICA_FPS),
                "num_frames": len(candidate.frame_numbers),
            },
        },
        "pipeline": {
            "name": DYNAMIC_REPLICA_PIPELINE_NAME,
            "version": DYNAMIC_REPLICA_PIPELINE_VERSION,
            "commit": resolve_clean_commit(REPOSITORY_ROOT),
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def _existing_is_valid(output: Path, candidate: Candidate) -> bool:
    validate_sample(output, expected_sample_id=candidate.sample_id)
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    if metadata != _metadata(candidate):
        raise ValueError(f"existing sample does not match candidate identity: {output}")
    if (output / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"existing sample prompt is stale: {output}")
    return True


def _dynamic_replica_existing_is_valid(
    output: Path,
    candidate: DynamicReplicaCandidate,
) -> bool:
    validate_sample(output, expected_sample_id=candidate.sample_id)
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    if metadata != _dynamic_replica_metadata(candidate):
        raise ValueError(
            f"existing sample does not match Dynamic Replica identity: {output}"
        )
    if (
        output / "prompt.txt"
    ).read_text(encoding="utf-8") != DYNAMIC_REPLICA_PROMPT + "\n":
        raise ValueError(f"existing sample prompt is stale: {output}")
    return True


def _extract_dynamic_replica_window(
    candidate: DynamicReplicaCandidate,
    temporary_path: Path,
) -> tuple[Path, Path]:
    left_directory = temporary_path / "left"
    right_directory = temporary_path / "right"
    left_directory.mkdir()
    right_directory.mkdir()
    with zipfile.ZipFile(candidate.archive_path) as archive:
        for view, destination in (
            ("left", left_directory),
            ("right", right_directory),
        ):
            for position, frame_number in enumerate(
                candidate.frame_numbers,
                start=1,
            ):
                member_name = candidate.member_name(view, frame_number)
                output = destination / f"frame_{position:04d}.png"
                try:
                    with archive.open(member_name) as source, output.open("xb") as target:
                        shutil.copyfileobj(source, target)
                except KeyError as error:
                    raise ValueError(
                        f"missing Dynamic Replica member: "
                        f"{candidate.archive_path}!{member_name}"
                    ) from error
                if output.stat().st_size == 0:
                    raise ValueError(
                        f"extracted zero-byte Dynamic Replica member: {member_name}"
                    )
    return left_directory, right_directory


def _generate_dynamic_replica(
    selected: list[DynamicReplicaCandidate],
    output_root: Path,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    for candidate in selected:
        output = output_root / candidate.sample_id
        if output.exists():
            _dynamic_replica_existing_is_valid(output, candidate)
            print(
                json.dumps(
                    {"sample_id": candidate.sample_id, "status": "skipped"},
                    sort_keys=True,
                )
            )
            continue
        with tempfile.TemporaryDirectory(
            prefix=f"{candidate.sample_id}-"
        ) as temporary:
            temporary_path = Path(temporary)
            left_directory, right_directory = _extract_dynamic_replica_window(
                candidate,
                temporary_path,
            )
            if _sequence_digest(
                left_directory,
                tuple(range(1, len(candidate.frame_numbers) + 1)),
            ) == _sequence_digest(
                right_directory,
                tuple(range(1, len(candidate.frame_numbers) + 1)),
            ):
                raise ValueError(
                    f"left/right sequences are unexpectedly identical: "
                    f"{candidate.sample_id}"
                )
            input_video = temporary_path / "input_video.mp4"
            target_video = temporary_path / "target_video.mp4"
            _encode(
                left_directory,
                input_video,
                len(candidate.frame_numbers),
                fps=DYNAMIC_REPLICA_FPS,
            )
            _encode(
                right_directory,
                target_video,
                len(candidate.frame_numbers),
                fps=DYNAMIC_REPLICA_FPS,
            )
            write_sample(
                TaskSample(
                    DYNAMIC_REPLICA_PROMPT,
                    input_video,
                    target_video,
                    _dynamic_replica_metadata(candidate),
                ),
                output,
            )
        print(
            json.dumps(
                {"sample_id": candidate.sample_id, "status": "created"},
                sort_keys=True,
            )
        )


def generate(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    all_candidates = discover_candidates(args.dataset, source_root)
    selected = select_candidates(
        all_candidates,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_index,
    )
    if args.discovery_only:
        _print_discovery(args.dataset, selected)
        return
    if args.dataset == "dynamic-replica":
        _generate_dynamic_replica(
            selected,
            output_root,
        )
        return
    output_root.mkdir(parents=True, exist_ok=True)
    for unvalidated_candidate in selected:
        candidate = validate_candidate(unvalidated_candidate)
        output = output_root / candidate.sample_id
        if output.exists():
            _existing_is_valid(output, candidate)
            print(json.dumps({"sample_id": candidate.sample_id, "status": "skipped"}, sort_keys=True))
            continue
        if _sequence_digest(candidate.left_directory, candidate.frame_numbers) == _sequence_digest(
            candidate.right_directory, candidate.frame_numbers
        ):
            raise ValueError(f"left/right sequences are unexpectedly identical: {candidate.sample_id}")
        with tempfile.TemporaryDirectory(prefix=f"{candidate.sample_id}-") as temporary:
            temporary_path = Path(temporary)
            input_video = temporary_path / "input_video.mp4"
            target_video = temporary_path / "target_video.mp4"
            _encode(candidate.left_directory, input_video, len(candidate.frame_numbers))
            _encode(candidate.right_directory, target_video, len(candidate.frame_numbers))
            write_sample(
                TaskSample(PROMPT, input_video, target_video, _metadata(candidate)),
                output,
            )
        print(json.dumps({"sample_id": candidate.sample_id, "status": "created"}, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sintel", "dynamic-replica"),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(os.environ.get("TASK62_SOURCE_ROOT", "source")),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("TASK62_OUTPUT_ROOT", "output")),
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--discovery-only",
        action="store_true",
        help="Discover and select candidates without creating output samples.",
    )
    parser.add_argument(
        "--candidate-index",
        action="append",
        type=int,
        default=[],
        help="Generate an explicit deterministic candidate index for representative validation.",
    )
    return parser
