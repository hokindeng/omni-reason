"""Deterministic PointOdyssey-to-TV2V generation for Task 639."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from core.base import compute_sample_fingerprint, publish_sample
from PIL import Image, ImageDraw

from . import config


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sequence: str
    start_frame: int


@dataclass(frozen=True)
class Selection:
    track_index: int
    visible_fraction: float
    displacement_pixels: float
    occlusion_transitions: int
    has_reacquisition: bool


def _frame_paths(sequence_dir: Path) -> list[Path]:
    paths = sorted((sequence_dir / "rgbs").glob("rgb_*.jpg"))
    if not paths:
        raise ValueError(f"no RGB frames found in {sequence_dir}")
    return paths


def discover_candidates(
    raw_root: Path, *, stride: int = config.STRIDE_FRAMES
) -> list[Candidate]:
    rows: list[Candidate] = []
    ordinal = 1
    for sequence_dir in sorted(item for item in raw_root.iterdir() if item.is_dir()):
        if not (sequence_dir / "anno.npz").is_file():
            continue
        count = len(_frame_paths(sequence_dir))
        with np.load(sequence_dir / "anno.npz") as annotations:
            trajectory_frames = int(annotations["trajs_2d"].shape[0])
            visibility_frames = int(annotations["visibs"].shape[0])
        if count != trajectory_frames or count != visibility_frames:
            raise ValueError(
                f"RGB/trajectory/visibility frame mismatch: {sequence_dir.name}"
            )
        for start in range(0, count - config.WINDOW_FRAMES + 1, stride):
            rows.append(
                Candidate(
                    ordinal=ordinal, sequence=sequence_dir.name, start_frame=start
                )
            )
            ordinal += 1
    if not rows:
        raise ValueError(f"no eligible PointOdyssey candidates under {raw_root}")
    return rows


def read_selection_file(path: Path, all_candidates: list[Candidate]) -> list[Candidate]:
    index = {(row.sequence, row.start_frame): row for row in all_candidates}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("selection file must contain a non-empty JSON list")
    chosen: list[Candidate] = []
    seen_sequences: set[str] = set()
    for item in payload:
        key = (str(item["sequence"]), int(item["start_frame"]))
        if key not in index:
            raise ValueError(f"selection is not a canonical candidate: {key}")
        if key[0] in seen_sequences:
            raise ValueError("Gate B selection must use distinct source sequences")
        chosen.append(index[key])
        seen_sequences.add(key[0])
    return chosen


def _select_track(
    trajectories: np.ndarray,
    visibilities: np.ndarray,
    validities: np.ndarray,
) -> Selection:
    if (
        trajectories.shape[:2] != visibilities.shape
        or visibilities.shape != validities.shape
    ):
        raise ValueError("PointOdyssey trajectory/visibility/validity arrays disagree")
    if trajectories.shape[0] != config.WINDOW_FRAMES:
        raise ValueError("candidate window does not have the frozen frame count")
    visible = visibilities.astype(bool) & validities.astype(bool)
    start_xy = trajectories[0]
    in_bounds = (
        (start_xy[:, 0] >= 16)
        & (start_xy[:, 0] < config.WIDTH - 16)
        & (start_xy[:, 1] >= 16)
        & (start_xy[:, 1] < config.HEIGHT - 16)
    )
    eligible_start = visible[0] & in_bounds & np.isfinite(start_xy).all(axis=1)
    visible_fraction = visible.mean(axis=0)
    with np.errstate(invalid="ignore"):
        delta = trajectories - start_xy[None, :, :]
        distance = np.linalg.norm(delta, axis=2)
    # A finite sentinel avoids NumPy's noisy all-NaN reduction for tracks that
    # are never visible in this window; those tracks become ineligible below.
    displacement = np.where(visible, distance, -np.inf).max(axis=0)
    displacement = np.nan_to_num(displacement, nan=0.0, posinf=0.0, neginf=0.0)
    transitions = ((~visible[:-1]) & visible[1:]).sum(axis=0)
    candidate_mask = (
        eligible_start
        & (visible_fraction >= config.MIN_VISIBLE_FRACTION)
        & (displacement >= config.MIN_MOTION_PIXELS)
    )
    if not candidate_mask.any():
        candidate_mask = (
            eligible_start & (visible_fraction >= 0.5) & (displacement >= 20.0)
        )
    if not candidate_mask.any():
        raise ValueError("window has no sufficiently visible, moving query point")
    indices = np.flatnonzero(candidate_mask)
    # Prefer meaningful motion and one recoverable occlusion, but never reward mostly-hidden tracks.
    score = (
        displacement[indices]
        + 24.0 * np.minimum(transitions[indices], 2)
        + 20.0 * visible_fraction[indices]
    )
    best = int(indices[int(np.argmax(score))])
    first_loss = np.flatnonzero(~visible[:, best])
    reacquisition = bool(first_loss.size and visible[first_loss[0] + 1 :, best].any())
    return Selection(
        track_index=best,
        visible_fraction=float(visible_fraction[best]),
        displacement_pixels=float(displacement[best]),
        occlusion_transitions=int(transitions[best]),
        has_reacquisition=reacquisition,
    )


def _draw_query(image: Image.Image, xy: tuple[float, float]) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    x, y = (round(xy[0]), round(xy[1]))
    cyan = (0, 230, 255)
    draw.ellipse((x - 11, y - 11, x + 11, y + 11), outline=(0, 0, 0), width=6)
    draw.ellipse((x - 11, y - 11, x + 11, y + 11), outline=cyan, width=3)
    draw.line((x - 15, y, x - 7, y), fill=cyan, width=3)
    draw.line((x + 7, y, x + 15, y), fill=cyan, width=3)
    draw.line((x, y - 15, x, y - 7), fill=cyan, width=3)
    draw.line((x, y + 7, x, y + 15), fill=cyan, width=3)
    return result


def _draw_target(
    image: Image.Image,
    trajectory: np.ndarray,
    visible: np.ndarray,
    frame_index: int,
) -> Image.Image:
    result = image.copy()
    if not bool(visible[frame_index]):
        return result
    draw = ImageDraw.Draw(result)
    trail_start = max(0, frame_index - config.TRAIL_FRAMES + 1)
    points: list[tuple[int, int]] = []
    for idx in range(trail_start, frame_index + 1):
        if not bool(visible[idx]):
            points = []
            continue
        x, y = trajectory[idx]
        if 0 <= x < config.WIDTH and 0 <= y < config.HEIGHT:
            points.append((round(float(x)), round(float(y))))
    if len(points) >= 2:
        draw.line(points, fill=(0, 0, 0), width=7, joint="curve")
        draw.line(points, fill=(0, 230, 255), width=4, joint="curve")
    x, y = (
        points[-1]
        if points
        else tuple(round(float(v)) for v in trajectory[frame_index])
    )
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(0, 0, 0))
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(0, 230, 255))
    return result


def _video_writer(path: Path):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (config.WIDTH, config.HEIGHT),
        fps=config.FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=2,
        output_params=[
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            "-an",
        ],
        ffmpeg_log_level="error",
    )
    writer.send(None)
    return writer


class PointTrajectoryPipeline:
    def __init__(
        self,
        *,
        raw_root: Path,
        output_root: Path,
        pipeline_commit: str,
        raw_s3_uri: str,
        split: str,
    ) -> None:
        self.raw_root = raw_root
        self.output_root = output_root
        self.pipeline_commit = pipeline_commit
        self.raw_s3_uri = raw_s3_uri.rstrip("/")
        self.split = split

    def candidates(self, selection_file: Path | None = None) -> list[Candidate]:
        all_candidates = discover_candidates(self.raw_root)
        if selection_file is None:
            return all_candidates
        return read_selection_file(selection_file, all_candidates)

    def generate(self, rows: Iterable[Candidate]) -> dict[str, int]:
        created = 0
        skipped = 0
        excluded = 0
        for candidate in rows:
            sample_id = f"{config.TASK_ID}_{config.TASK_NAME}_{candidate.ordinal:09d}"
            destination = self.output_root / sample_id
            if destination.exists():
                from core.base import validate_sample

                validate_sample(destination, expected_commit=self.pipeline_commit)
                skipped += 1
                continue
            try:
                self._generate_one(candidate, sample_id, destination)
                created += 1
            except ValueError as exc:
                print(
                    json.dumps(
                        {"candidate": candidate.__dict__, "excluded": str(exc)},
                        sort_keys=True,
                    )
                )
                excluded += 1
        return {"created": created, "skipped": skipped, "excluded": excluded}

    def _generate_one(
        self, candidate: Candidate, sample_id: str, destination: Path
    ) -> None:
        sequence_dir = self.raw_root / candidate.sequence
        frame_paths = _frame_paths(sequence_dir)[
            candidate.start_frame : candidate.start_frame + config.WINDOW_FRAMES
        ]
        if len(frame_paths) != config.WINDOW_FRAMES:
            raise ValueError("candidate RGB window is incomplete")
        with np.load(sequence_dir / "anno.npz") as annotation:
            end = candidate.start_frame + config.WINDOW_FRAMES
            trajectories = np.asarray(
                annotation["trajs_2d"][candidate.start_frame : end]
            )
            visibilities = np.asarray(annotation["visibs"][candidate.start_frame : end])
            validities = np.asarray(annotation["valids"][candidate.start_frame : end])
        selection = _select_track(trajectories, visibilities, validities)
        track = trajectories[:, selection.track_index]
        visible = visibilities[:, selection.track_index].astype(bool) & validities[
            :, selection.track_index
        ].astype(bool)
        with tempfile.TemporaryDirectory(prefix="task639-") as temporary:
            staging = Path(temporary) / sample_id
            staging.mkdir()
            input_writer = _video_writer(staging / "input_video.mp4")
            target_writer = _video_writer(staging / "target_video.mp4")
            try:
                for index, path in enumerate(frame_paths):
                    with Image.open(path) as source:
                        image = source.convert("RGB")
                    if image.size != (config.WIDTH, config.HEIGHT):
                        raise ValueError(
                            f"unexpected RGB dimensions: {path} {image.size}"
                        )
                    input_frame = (
                        _draw_query(image, tuple(track[0])) if index == 0 else image
                    )
                    target_frame = _draw_target(image, track, visible, index)
                    input_writer.send(np.asarray(input_frame, dtype=np.uint8).tobytes())
                    target_writer.send(
                        np.asarray(target_frame, dtype=np.uint8).tobytes()
                    )
            finally:
                input_writer.close()
                target_writer.close()
            (staging / "prompt.txt").write_text(config.PROMPT + "\n", encoding="utf-8")
            optional = {
                "sequence": candidate.sequence,
                "start_frame": candidate.start_frame,
                "end_frame_exclusive": candidate.start_frame + config.WINDOW_FRAMES,
                "query_track_index": selection.track_index,
                "encoding_fps": config.FPS,
                "trail_frames": config.TRAIL_FRAMES,
                "visible_fraction": round(selection.visible_fraction, 6),
                "max_displacement_pixels": round(selection.displacement_pixels, 3),
                "occlusion_transitions": selection.occlusion_transitions,
                "has_reacquisition": selection.has_reacquisition,
            }
            metadata: dict[str, object] = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {
                    "id": config.TASK_ID,
                    "name": config.TASK_NAME,
                    "modality": "v2v",
                },
                "source": {
                    "dataset": config.DATASET,
                    "split": self.split,
                    "sample_id": f"{candidate.sequence}:{candidate.start_frame:05d}",
                    "uri": f"{self.raw_s3_uri}/{self.split}.tar.gz",
                },
                "media": {
                    "input": {
                        "file": "input_video.mp4",
                        "width": config.WIDTH,
                        "height": config.HEIGHT,
                        "fps": config.FPS,
                        "num_frames": config.WINDOW_FRAMES,
                    },
                    "target": {
                        "file": "target_video.mp4",
                        "width": config.WIDTH,
                        "height": config.HEIGHT,
                        "fps": config.FPS,
                        "num_frames": config.WINDOW_FRAMES,
                    },
                },
                "pipeline": {
                    "name": config.TASK_NAME,
                    "version": config.PIPELINE_VERSION,
                    "commit": self.pipeline_commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
                metadata
            )  # type: ignore[index]
            (staging / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            status = publish_sample(
                staging, destination, expected_commit=self.pipeline_commit
            )
            if status != "created":
                raise RuntimeError(f"unexpected publish result: {status}")


def summarize_candidates(rows: Iterable[Candidate]) -> dict[str, int]:
    rows = list(rows)
    return {
        "candidate_count": len(rows),
        "sequence_count": len({row.sequence for row in rows}),
        "minimum_ordinal": min((row.ordinal for row in rows), default=0),
        "maximum_ordinal": max((row.ordinal for row in rows), default=0),
    }
