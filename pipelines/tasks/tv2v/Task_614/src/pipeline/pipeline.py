"""Deterministic AddBiomechanics B3D to Task 614 four-file samples.

This module has no download, upload, cloud, or publication capability. It reads
an immutable candidate manifest plus local B3D files and renders samples.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import TaskSample, sha256_file, validate_sample, write_sample

from .config import (
    CONTACT_BODIES,
    DATASET_NAME,
    DEFAULT_CONFIG,
    JOINT_NAMES,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    SKELETON_EDGES,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)

MANIFEST_SCHEMA = "task-614-candidate-inventory/1"
SELECTION_RULE_VERSION = "valid-grf-nonoverlap-2s-nearest-30fps-study-balanced-v1"
CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
RIGHT_COLOR = (255, 145, 60)
LEFT_COLOR = (65, 170, 255)
BACKGROUND = (14, 20, 30)
SKELETON_COLOR = (235, 241, 248)


class PipelineError(RuntimeError):
    pass


@dataclass(frozen=True)
class GenerateOptions:
    raw_root: Path
    output_root: Path
    expected_commit: str
    num_samples: int | None = None
    ordinals: tuple[int, ...] = ()
    formal: bool = False
    config: PipelineConfig = DEFAULT_CONFIG

    def __post_init__(self) -> None:
        if len(self.expected_commit) != 40 or any(
            character not in "0123456789abcdef" for character in self.expected_commit
        ):
            raise PipelineError("expected_commit must be a full lowercase Git SHA")
        if self.num_samples is not None and self.num_samples <= 0:
            raise PipelineError("num_samples must be positive")
        if self.num_samples is not None and self.ordinals:
            raise PipelineError("num_samples and ordinals are mutually exclusive")
        if len(set(self.ordinals)) != len(self.ordinals) or any(value < 0 for value in self.ordinals):
            raise PipelineError("ordinals must be unique non-negative integers")
        self.config.validate()


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != MANIFEST_SCHEMA:
        raise PipelineError(f"manifest must use {MANIFEST_SCHEMA}")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise PipelineError("manifest candidates must be a non-empty list")
    observed = [row.get("ordinal") for row in candidates]
    if observed != sorted(set(observed)) or any(
        not isinstance(value, int) or value < 0 for value in observed
    ):
        raise PipelineError("manifest ordinals must be unique non-negative integers in order")
    if payload.get("candidate_count") != len(candidates):
        raise PipelineError("manifest candidate_count mismatch")
    return payload


def _safe_source_path(raw_root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise PipelineError("unsafe source_relpath")
    root = Path(raw_root).resolve()
    path = (root / relative).resolve()
    if root not in path.parents or path.suffix.lower() != ".b3d":
        raise PipelineError(f"unsafe B3D source path: {relative!r}")
    return path


def _processing_index(types: Sequence[str], label: str) -> int:
    matches = [index for index, value in enumerate(types) if value.endswith(f".{label}")]
    if not matches:
        raise PipelineError(f"source has no {label} processing pass")
    return matches[0] if label == "KINEMATICS" else matches[-1]


def _font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


TITLE_FONT = _font(18)
VALUE_FONT = _font(17)
SMALL_FONT = _font(13)


def _projection(point: np.ndarray, root: np.ndarray, config: PipelineConfig) -> tuple[float, float]:
    centered = np.asarray(point, dtype=float) - np.asarray(root, dtype=float)
    angle = math.radians(config.projection_azimuth_degrees)
    horizontal = math.cos(angle) * centered[0] + math.sin(angle) * centered[2]
    x = config.width / 2.0 + config.projection_vertical_scale * horizontal
    y = 308.0 - config.projection_vertical_scale * centered[1]
    return float(x), float(y)


def _ground_line_y(cops: np.ndarray, root: np.ndarray, config: PipelineConfig) -> float:
    """Project the clip-initial measured ground height into the initial camera."""
    ground_point = np.asarray(root, dtype=float).copy()
    ground_point[1] = float(np.median(np.asarray(cops, dtype=float)[:, 1]))
    return _projection(ground_point, root, config)[1]


def _vertical_camera_reference(root: np.ndarray, initial_root: np.ndarray) -> np.ndarray:
    """Follow horizontal root motion while keeping the clip's initial vertical camera anchor."""
    camera_reference = np.asarray(root, dtype=float).copy()
    camera_reference[1] = float(np.asarray(initial_root, dtype=float)[1])
    return camera_reference


def _draw_header(draw: ImageDraw.ImageDraw, title: str, config: PipelineConfig) -> None:
    draw.rounded_rectangle((16, 14, config.width - 16, 52), 8, fill=(5, 9, 16), outline=(67, 82, 103), width=1)
    draw.text((30, 23), title, font=TITLE_FONT, fill=(244, 247, 251))


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
) -> None:
    draw.line((start, end), fill=color, width=6)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    wing = 12.0
    base_x, base_y = end[0] - ux * 17.0, end[1] - uy * 17.0
    draw.polygon(
        [end, (base_x + px * wing, base_y + py * wing), (base_x - px * wing, base_y - py * wing)],
        fill=color,
    )
    radius = 5
    draw.ellipse((start[0] - radius, start[1] - radius, start[0] + radius, start[1] + radius), fill=color)


def _render_frames(
    frames: Sequence[Any],
    source_indices: Sequence[int],
    kinematics_pass: int,
    dynamics_pass: int,
    body_weight_newtons: float,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if body_weight_newtons <= 0 or not math.isfinite(body_weight_newtons):
        raise PipelineError("body weight must be finite and positive")
    input_images: list[np.ndarray] = []
    target_images: list[np.ndarray] = []
    max_bw = 0.0
    contact_frames = [0, 0]
    initial_frame = frames[source_indices[0]]
    if max(kinematics_pass, dynamics_pass) >= len(initial_frame.processingPasses):
        raise PipelineError("initial selected frame does not contain required processing passes")
    initial_joints = np.asarray(
        initial_frame.processingPasses[kinematics_pass].jointCenters, dtype=float
    ).reshape((-1, 3))
    initial_cops = np.asarray(
        initial_frame.processingPasses[dynamics_pass].groundContactCenterOfPressure,
        dtype=float,
    ).reshape((-1, 3))
    if initial_joints.shape != (len(JOINT_NAMES), 3) or not np.isfinite(initial_joints).all():
        raise PipelineError("initial KINEMATICS joint centers violate the frozen No_Arm model")
    if initial_cops.shape != (2, 3) or not np.isfinite(initial_cops).all():
        raise PipelineError("initial DYNAMICS pass must contain two finite CoP vectors")
    initial_root = initial_joints[0].copy()
    ground_y = _ground_line_y(initial_cops, initial_root, config)
    for output_index, native_offset in enumerate(source_indices):
        frame = frames[native_offset]
        if not str(frame.missingGRFReason).endswith(".notMissingGRF"):
            raise PipelineError("selected native frame unexpectedly has missing GRF")
        if max(kinematics_pass, dynamics_pass) >= len(frame.processingPasses):
            raise PipelineError("selected frame does not contain required processing passes")
        joints = np.asarray(frame.processingPasses[kinematics_pass].jointCenters, dtype=float).reshape((-1, 3))
        if joints.shape != (len(JOINT_NAMES), 3) or not np.isfinite(joints).all():
            raise PipelineError("KINEMATICS joint centers violate the frozen No_Arm model")
        dynamics = frame.processingPasses[dynamics_pass]
        forces = np.asarray(dynamics.groundContactForce, dtype=float).reshape((-1, 3))
        cops = np.asarray(dynamics.groundContactCenterOfPressure, dtype=float).reshape((-1, 3))
        if forces.shape != (2, 3) or cops.shape != (2, 3):
            raise PipelineError("DYNAMICS pass must contain exactly two contact-body vectors")
        if not np.isfinite(forces).all() or not np.isfinite(cops).all():
            raise PipelineError("DYNAMICS GRF/CoP values must be finite")
        root = joints[0]
        camera_reference = _vertical_camera_reference(root, initial_root)
        base = Image.new("RGB", (config.width, config.height), BACKGROUND)
        base_draw = ImageDraw.Draw(base)
        base_draw.line((34, ground_y, config.width - 34, ground_y), fill=(73, 87, 105), width=2)
        projected = [_projection(point, camera_reference, config) for point in joints]
        for left, right in SKELETON_EDGES:
            base_draw.line((projected[left], projected[right]), fill=SKELETON_COLOR, width=6)
        for point in projected:
            base_draw.ellipse((point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5), fill=SKELETON_COLOR)
        torso = joints[11]
        head = torso + 0.85 * (torso - root)
        head_xy = _projection(head, camera_reference, config)
        base_draw.line((projected[11], head_xy), fill=SKELETON_COLOR, width=6)
        base_draw.ellipse((head_xy[0] - 13, head_xy[1] - 13, head_xy[0] + 13, head_xy[1] + 13), outline=SKELETON_COLOR, width=4)
        base_draw.text((20, config.height - 31), f"FRAME {output_index + 1:02d}/60", font=SMALL_FONT, fill=(149, 165, 184))
        input_image = base.copy()
        _draw_header(ImageDraw.Draw(input_image), "KINEMATICS INPUT", config)
        target_image = base.copy()
        target_draw = ImageDraw.Draw(target_image)
        _draw_header(target_draw, "GROUND REACTION FORCE", config)
        labels: list[str] = []
        for contact_index, (side, color) in enumerate((('R', RIGHT_COLOR), ('L', LEFT_COLOR))):
            force = forces[contact_index]
            magnitude_bw = float(np.linalg.norm(force) / body_weight_newtons)
            max_bw = max(max_bw, magnitude_bw)
            vertical_bw = float(force[1] / body_weight_newtons)
            active = vertical_bw >= config.contact_threshold_bw
            if active:
                contact_frames[contact_index] += 1
                display_force = force / body_weight_newtons
                if magnitude_bw > config.force_display_cap_bw:
                    display_force *= config.force_display_cap_bw / magnitude_bw
                endpoint = cops[contact_index] + display_force * config.force_scale_metres_per_bw
                _draw_arrow(
                    target_draw,
                    _projection(cops[contact_index], camera_reference, config),
                    _projection(endpoint, camera_reference, config),
                    color,
                )
            labels.append(f"{side} {magnitude_bw:.2f} BW" if active else f"{side} 0.00 BW")
        target_draw.rounded_rectangle((78, 62, 434, 93), 7, fill=(5, 9, 16), outline=(67, 82, 103), width=1)
        target_draw.text((94, 69), labels[0], font=VALUE_FONT, fill=RIGHT_COLOR)
        target_draw.text((278, 69), labels[1], font=VALUE_FONT, fill=LEFT_COLOR)
        input_images.append(np.asarray(input_image, dtype=np.uint8))
        target_images.append(np.asarray(target_image, dtype=np.uint8))
    return (
        np.stack(input_images),
        np.stack(target_images),
        {
            "max_force_bw": round(max_bw, 6),
            "right_contact_output_frames": contact_frames[0],
            "left_contact_output_frames": contact_frames[1],
            "ground_screen_y_pixels": round(float(ground_y), 6),
        },
    )


def encode_video(frames: np.ndarray, output: Path, config: PipelineConfig) -> None:
    import imageio_ffmpeg

    if frames.shape != (config.frame_count, config.height, config.width, 3):
        raise PipelineError(f"unexpected render tensor shape: {frames.shape}")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
        f"{config.width}x{config.height}", "-framerate", str(config.fps), "-i", "-",
        "-frames:v", str(config.frame_count), "-an", "-c:v", "libx264", "-preset",
        "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1", "-g",
        str(config.frame_count), "-keyint_min", str(config.frame_count), "-sc_threshold",
        "0", "-movflags", "+faststart", "-video_track_timescale", "90000",
        "-map_metadata", "-1", str(output),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True)


def _validate_candidate(row: Mapping[str, Any], formal: bool) -> None:
    required = {
        "ordinal", "split", "source_relpath", "source_size_bytes", "source_sha256",
        "source_s3_version_id", "source_s3_etag", "study", "trial_index", "trial_name",
        "native_start", "native_span_frames", "source_timestep_seconds",
        "sampled_native_offsets", "processing_pass_types", "public_review_eligible",
    }
    if set(row) != required:
        raise PipelineError(f"candidate fields mismatch: {sorted(set(row) ^ required)}")
    offsets = row["sampled_native_offsets"]
    if not isinstance(offsets, list) or len(offsets) != DEFAULT_CONFIG.frame_count:
        raise PipelineError("candidate must bind exactly 60 sampled native offsets")
    if offsets != sorted(set(offsets)) or offsets[0] != 0:
        raise PipelineError("sampled native offsets must be unique, sorted, and start at zero")
    if offsets[-1] >= row["native_span_frames"]:
        raise PipelineError("sampled native offsets exceed the bound native span")
    if row["split"] not in {"train", "test"}:
        raise PipelineError("candidate split must be train or test")
    if formal and (not row["source_s3_version_id"] or not row["source_s3_etag"]):
        raise PipelineError("formal generation requires immutable Raw VersionId and ETag")


def _render_candidate(row: Mapping[str, Any], options: GenerateOptions) -> tuple[TaskSample, dict[str, Any]]:
    import nimblephysics as nimble

    _validate_candidate(row, options.formal)
    source_path = _safe_source_path(options.raw_root, str(row["source_relpath"]))
    if not source_path.is_file():
        raise PipelineError(f"missing source B3D: {source_path}")
    if source_path.stat().st_size != row["source_size_bytes"] or sha256_file(source_path) != row["source_sha256"]:
        raise PipelineError(f"source identity mismatch: {row['source_relpath']}")
    subject = nimble.biomechanics.SubjectOnDisk(str(source_path))
    if list(subject.getGroundForceBodies()) != list(CONTACT_BODIES):
        raise PipelineError("contact-body order differs from frozen No_Arm contract")
    pass_types = [str(subject.getProcessingPassType(i)) for i in range(subject.getNumProcessingPasses())]
    if pass_types != row["processing_pass_types"]:
        raise PipelineError("processing pass types differ from candidate manifest")
    kinematics_pass = _processing_index(pass_types, "KINEMATICS")
    dynamics_pass = _processing_index(pass_types, "DYNAMICS")
    trial_index = int(row["trial_index"])
    if subject.getTrialName(trial_index) != row["trial_name"]:
        raise PipelineError("trial name differs from candidate manifest")
    timestep = float(subject.getTrialTimestep(trial_index))
    if abs(timestep - float(row["source_timestep_seconds"])) > 1e-12:
        raise PipelineError("trial timestep differs from candidate manifest")
    start = int(row["native_start"])
    span = int(row["native_span_frames"])
    frames = subject.readFrames(trial_index, start, span, True, True)
    if len(frames) != span:
        raise PipelineError("B3D returned fewer frames than the candidate span")
    mass = float(subject.getMassKg())
    input_frames, target_frames, force_profile = _render_frames(
        frames,
        [int(value) for value in row["sampled_native_offsets"]],
        kinematics_pass,
        dynamics_pass,
        mass * options.config.gravity_m_s2,
        options.config,
    )
    sample_id = f"{TASK_ID}_{TASK_NAME}_{int(row['ordinal']):09d}"
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.render."))
    input_path = temporary / "input_video.mp4"
    target_path = temporary / "target_video.mp4"
    encode_video(input_frames, input_path, options.config)
    encode_video(target_frames, target_path, options.config)
    source = {
        "dataset": DATASET_NAME,
        "split": str(row["split"]),
        "sample_id": f"{row['source_sha256']}:{trial_index}:{start}:{span}",
        "uri": RAW_PREFIX + str(row["source_relpath"]),
    }
    optional = {
        "source_identity": {
            "relative_path": row["source_relpath"],
            "size_bytes": row["source_size_bytes"],
            "sha256": row["source_sha256"],
            "s3_version_id": row["source_s3_version_id"],
            "s3_etag": row["source_s3_etag"],
        },
        "window": {
            "trial_index": trial_index,
            "trial_name": row["trial_name"],
            "native_start": start,
            "native_span_frames": span,
            "source_timestep_seconds": timestep,
            "sampled_native_offsets": row["sampled_native_offsets"],
            "selection_rule_version": SELECTION_RULE_VERSION,
        },
        "processing_passes": {
            "input_joint_centers": {"index": kinematics_pass, "type": pass_types[kinematics_pass]},
            "target_grf_and_cop": {"index": dynamics_pass, "type": pass_types[dynamics_pass]},
            "all_types": pass_types,
        },
        "render": {
            "projection": "horizontal-root-following-initial-vertical-anchor-isometric-y-up-v1",
            "ground_reference": "clip-initial-median-dynamics-cop-fixed-screen-y-v1",
            "ground_screen_y_pixels": force_profile["ground_screen_y_pixels"],
            "azimuth_degrees": options.config.projection_azimuth_degrees,
            "pixels_per_metre": options.config.projection_vertical_scale,
            "right_rgb": list(RIGHT_COLOR),
            "left_rgb": list(LEFT_COLOR),
            "gravity_m_s2": options.config.gravity_m_s2,
            "force_scale_metres_per_bw": options.config.force_scale_metres_per_bw,
            "force_display_cap_bw": options.config.force_display_cap_bw,
            "contact_threshold_bw": options.config.contact_threshold_bw,
            "contact_rule": "positive_world_y_force_component_at_or_above_threshold",
        },
        "force_profile": {
            "max_force_bw": force_profile["max_force_bw"],
            "right_contact_output_frames": force_profile["right_contact_output_frames"],
            "left_contact_output_frames": force_profile["left_contact_output_frames"],
        },
        "privacy": {
            "demographics_serialized": False,
            "exact_mass_serialized": False,
            "public_review_eligible": bool(row["public_review_eligible"]),
        },
        "output_sha256": {
            "input_video.mp4": sha256_file(input_path),
            "target_video.mp4": sha256_file(target_path),
            "prompt.txt": __import__("hashlib").sha256(PROMPT.encode("utf-8")).hexdigest(),
        },
    }
    sample = TaskSample(
        sample_id=sample_id,
        input_video=input_path,
        target_video=target_path,
        prompt=PROMPT,
        task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        source=source,
        pipeline={"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": options.expected_commit},
        optional=optional,
    )
    return sample, {"temporary": temporary, **force_profile}


def _selected_rows(candidates: Sequence[Mapping[str, Any]], options: GenerateOptions) -> list[Mapping[str, Any]]:
    if options.ordinals:
        wanted = set(options.ordinals)
        rows = [row for row in candidates if row["ordinal"] in wanted]
        if {row["ordinal"] for row in rows} != wanted:
            raise PipelineError("requested ordinals are absent from manifest")
        return rows
    return list(candidates[: options.num_samples]) if options.num_samples is not None else list(candidates)


def generate_dataset(manifest_path: Path, options: GenerateOptions) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    rows = _selected_rows(manifest["candidates"], options)
    if not rows:
        raise PipelineError("selection is empty")
    written = 0
    skipped = 0
    sample_ids: list[str] = []
    profiles: list[dict[str, Any]] = []
    for row in rows:
        sample, diagnostics = _render_candidate(row, options)
        temporary = Path(diagnostics.pop("temporary"))
        try:
            state, destination = write_sample(sample, options.output_root)
            validate_sample(destination, options.expected_commit, sample.sample_id)
        finally:
            import shutil

            shutil.rmtree(temporary, ignore_errors=True)
        written += state == "written"
        skipped += state == "skipped"
        sample_ids.append(sample.sample_id)
        profiles.append({"sample_id": sample.sample_id, **diagnostics})
    return {
        "schema": "task-614-generation-summary/1",
        "pipeline_commit": options.expected_commit,
        "manifest_sha256": sha256_file(Path(manifest_path)),
        "selected": len(rows),
        "written": written,
        "skipped": skipped,
        "sample_ids": sample_ids,
        "force_profiles": profiles,
    }
