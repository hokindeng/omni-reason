"""Deterministic CMU Mocap motion-to-contact/slip visualization pipeline."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
from typing import Any
import zipfile

import boto3
import cv2
import numpy as np

from core import TaskSample, compute_sample_fingerprint, validate_sample, video_metadata, write_sample
from . import config as defaults
from .asf_amc import Motion, Skeleton, forward_kinematics, parse_amc, parse_asf
from .s3_zip import reader_for_uri


FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def window_bounds(length: int, size: int = defaults.WINDOW_SIZE, stride: int = defaults.STRIDE) -> list[tuple[int, int]]:
    if size < defaults.MIN_FRAMES or stride < 1:
        raise ValueError("window size/stride violate the frozen candidate contract")
    return [
        (start, min(start + size, length))
        for start in range(0, length, stride)
        if min(start + size, length) - start >= defaults.MIN_FRAMES
    ]


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _require_joints(names: list[str]) -> dict[str, int]:
    aliases = {
        # The publisher warns that toe joints are noisy, so the primary contact
        # proxy intentionally uses the captured foot joints rather than toes.
        "left_foot": ("lfoot", "ltoes"),
        "right_foot": ("rfoot", "rtoes"),
        "hips": ("root", "lowerback"),
    }
    index = {name: i for i, name in enumerate(names)}
    missing = [key for key, candidates in aliases.items() if not any(name in index for name in candidates)]
    if missing:
        raise ValueError(f"required CMU ASF joints missing: {missing}")
    return {
        key: index[next(name for name in candidates if name in index)]
        for key, candidates in aliases.items()
    }


def contact_signals(names: list[str], positions: np.ndarray) -> dict[str, Any]:
    joints = _require_joints(names)
    foot_points = np.stack(
        [positions[:, joints["left_foot"]], positions[:, joints["right_foot"]]], axis=1
    )
    floor = float(np.percentile(foot_points[:, :, 1], 2))
    delta = np.diff(foot_points, axis=0, prepend=foot_points[[0]])
    skeleton_height = float(np.percentile(positions[:, :, 1], 99) - np.percentile(positions[:, :, 1], 1))
    if skeleton_height <= 0:
        raise ValueError("degenerate skeleton height")
    vertical_speed = np.abs(delta[:, :, 1]) * defaults.FPS / skeleton_height
    horizontal_speed = np.linalg.norm(delta[:, :, (0, 2)], axis=-1) * defaults.FPS / skeleton_height
    contact = (
        (foot_points[:, :, 1] <= floor + defaults.CONTACT_HEIGHT_FRACTION * skeleton_height)
        & (vertical_speed <= defaults.CONTACT_VERTICAL_SPEED_HEIGHTS_PER_SECOND)
    )
    contact_speeds = horizontal_speed[contact]
    if contact_speeds.size:
        median_contact_speed = float(np.median(contact_speeds))
        contact_speed_mad = float(np.median(np.abs(contact_speeds - median_contact_speed)))
    else:
        median_contact_speed = 0.0
        contact_speed_mad = 0.0
    slip_threshold = max(
        defaults.SLIP_SPEED_HEIGHTS_PER_SECOND,
        median_contact_speed + defaults.SLIP_SPEED_MAD_MULTIPLIER * contact_speed_mad,
    )
    slip = contact & (horizontal_speed > slip_threshold)
    return {
        "floor_height": floor,
        "contact": contact,
        "slip": slip,
        "horizontal_speed": horizontal_speed,
        "skeleton_height": skeleton_height,
        "slip_threshold": slip_threshold,
        "median_contact_speed": median_contact_speed,
        "contact_speed_mad": contact_speed_mad,
        "foot_indices": (joints["left_foot"], joints["right_foot"]),
        "hips_index": joints["hips"],
    }


def _projection(positions: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray, int]:
    # A fixed oblique ground-plane view keeps limbs legible even when a motion
    # travels almost entirely along X or Z.  A dominant-axis projection can
    # collapse an otherwise valid sequence into a narrow side silhouette.
    horizontal_basis = np.array([0.819152, 0.0, 0.573576], dtype=np.float64)
    horizontal = np.tensordot(positions, horizontal_basis, axes=([-1], [0]))
    points = np.stack([horizontal, -positions[:, :, 1]], axis=-1)
    low = np.percentile(points.reshape(-1, 2), 1, axis=0)
    high = np.percentile(points.reshape(-1, 2), 99, axis=0)
    span = np.maximum(high - low, 1.0)
    scale = min((defaults.WIDTH - 96) / span[0], (defaults.HEIGHT - 120) / span[1])
    center = (low + high) / 2
    projected = (points - center) * scale
    projected[:, :, 0] += defaults.WIDTH / 2
    projected[:, :, 1] += defaults.HEIGHT / 2 + 18
    projected[:, :, 0] = np.clip(projected[:, :, 0], 20, defaults.WIDTH - 20)
    projected[:, :, 1] = np.clip(projected[:, :, 1], 58, defaults.HEIGHT - 34)
    floor_y = int(round((-floor - center[1]) * scale + defaults.HEIGHT / 2 + 18))
    floor_y = int(np.clip(floor_y, 96, defaults.HEIGHT - 34))
    return projected.astype(np.int32), horizontal_basis, floor_y


def _draw_state_badge(
    frame: np.ndarray,
    center: tuple[int, int],
    color: tuple[int, int, int],
    *,
    is_contact: bool,
    is_slip: bool,
) -> None:
    """Draw a fixed-position state glyph that does not depend on readable text."""
    if is_contact:
        cv2.rectangle(
            frame,
            (center[0] - 12, center[1] - 7),
            (center[0] + 12, center[1] + 7),
            color,
            -1,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(frame, center, 10, color, 3, cv2.LINE_AA)
    if is_slip:
        cv2.line(
            frame,
            (center[0] - 17, center[1] + 13),
            (center[0] + 17, center[1] - 13),
            (35, 45, 245),
            4,
            cv2.LINE_AA,
        )


def _open_writer(path: Path) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), defaults.FPS, (defaults.WIDTH, defaults.HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {path}")
    return writer


def _encode_h264(source: Path, destination: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
            "-i", str(source), "-an", "-sn", "-dn", "-r", str(defaults.FPS),
            "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-tag:v", "avc1", "-movflags", "+faststart",
            "-map_metadata", "-1", "-y", str(destination),
        ],
        check=True,
    )


def render_pair(
    names: list[str], edges: list[tuple[int, int]], positions: np.ndarray, source_title: str,
    input_path: Path, target_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    signals = contact_signals(names, positions)
    points, horizontal_basis, floor_y = _projection(positions, signals["floor_height"])
    projected_horizontal = np.tensordot(positions, horizontal_basis, axes=([-1], [0]))
    scale_x = max(1.0, np.ptp(points[:, :, 0])) / max(1.0, np.ptp(projected_horizontal))
    scale_y = max(1.0, np.ptp(points[:, :, 1])) / max(1.0, np.ptp(positions[:, :, 1]))
    input_tmp = input_path.with_suffix(".intermediate.mp4")
    target_tmp = target_path.with_suffix(".intermediate.mp4")
    input_writer, target_writer = _open_writer(input_tmp), _open_writer(target_tmp)
    foot_indices = signals["foot_indices"]
    contact = signals["contact"]
    slip = signals["slip"]
    speed = signals["horizontal_speed"]
    side_colors = ((255, 220, 20), (0, 145, 255))  # BGR: cyan left, orange right.
    slip_trails: list[list[tuple[int, int]]] = [[], []]
    for frame_index, frame_points in enumerate(points):
        base = np.full((defaults.HEIGHT, defaults.WIDTH, 3), (22, 26, 32), dtype=np.uint8)
        cv2.putText(base, "Humanoid motion", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 245), 2, cv2.LINE_AA)
        cv2.putText(base, source_title[:42], (20, defaults.HEIGHT - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (145, 155, 170), 1, cv2.LINE_AA)
        for parent, child in edges:
            cv2.line(base, tuple(frame_points[parent]), tuple(frame_points[child]), (175, 185, 198), 3, cv2.LINE_AA)
        for point in frame_points:
            cv2.circle(base, tuple(point), 4, (220, 225, 232), -1, cv2.LINE_AA)
        input_writer.write(base)
        overlay = base.copy()
        cv2.putText(overlay, "Contact / support / slip", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 220, 255), 2, cv2.LINE_AA)
        cv2.rectangle(
            overlay,
            (0, floor_y),
            (defaults.WIDTH - 1, defaults.HEIGHT - 1),
            (35, 40, 47),
            -1,
        )
        cv2.line(
            overlay,
            (0, floor_y),
            (defaults.WIDTH - 1, floor_y),
            (68, 76, 86),
            5,
            cv2.LINE_AA,
        )
        for hatch_x in range(-defaults.HEIGHT, defaults.WIDTH, 36):
            cv2.line(
                overlay,
                (hatch_x, defaults.HEIGHT - 1),
                (hatch_x + defaults.HEIGHT - floor_y, floor_y),
                (48, 54, 62),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            overlay,
            "ESTIMATED GROUND",
            (20, min(defaults.HEIGHT - 12, floor_y + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (145, 155, 168),
            1,
            cv2.LINE_AA,
        )
        active: list[tuple[int, int]] = []
        foot_anchors = [
            (int(frame_points[joint_index][0]), floor_y)
            for joint_index in foot_indices
        ]
        for side, anchor in enumerate(foot_anchors):
            if contact[frame_index, side]:
                active.append(anchor)
        if len(active) == 2:
            left_x, right_x = sorted((active[0][0], active[1][0]))
            cv2.rectangle(
                overlay,
                (left_x, floor_y - 5),
                (right_x, floor_y + 7),
                (70, 210, 255),
                -1,
                cv2.LINE_AA,
            )
        elif len(active) == 1:
            cv2.circle(overlay, active[0], 20, (70, 210, 255), 3, cv2.LINE_AA)
        for side, joint_index in enumerate(foot_indices):
            p = tuple(int(v) for v in frame_points[joint_index])
            anchor = foot_anchors[side]
            color = side_colors[side]
            if contact[frame_index, side]:
                cv2.line(overlay, p, anchor, color, 1, cv2.LINE_AA)
                cv2.rectangle(
                    overlay,
                    (anchor[0] - 14, anchor[1] - 8),
                    (anchor[0] + 14, anchor[1] + 8),
                    color,
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(overlay, p, 7, color, -1, cv2.LINE_AA)
                if slip[frame_index, side]:
                    slip_trails[side].append(anchor)
                else:
                    slip_trails[side].clear()
            else:
                slip_trails[side].clear()
                cv2.circle(overlay, p, 11, color, 3, cv2.LINE_AA)
            slip_trails[side] = slip_trails[side][-defaults.TRAIL_FRAMES:]
            if len(slip_trails[side]) > 1:
                cv2.polylines(overlay, [np.array(slip_trails[side], np.int32)], False, (30, 60, 245), 2, cv2.LINE_AA)
        com3 = positions[frame_index].mean(axis=0)
        hips3 = positions[frame_index, signals["hips_index"]]
        # Use the visible hips-to-COM offset in the same affine projection.
        hips2 = frame_points[signals["hips_index"]]
        horizontal_delta = float(np.dot(com3 - hips3, horizontal_basis))
        vertical_delta = com3[1] - hips3[1]
        com2 = (int(hips2[0] + horizontal_delta * scale_x), int(hips2[1] - vertical_delta * scale_y))
        com2 = (int(np.clip(com2[0], 20, defaults.WIDTH - 20)), int(np.clip(com2[1], 58, defaults.HEIGHT - 34)))
        center_color = (220, 80, 255)
        ground_center = (com2[0], floor_y)
        cv2.drawMarker(overlay, com2, center_color, cv2.MARKER_DIAMOND, 18, 2, cv2.LINE_AA)
        cv2.line(overlay, com2, ground_center, center_color, 2, cv2.LINE_AA)
        cv2.drawMarker(overlay, ground_center, center_color, cv2.MARKER_CROSS, 24, 4, cv2.LINE_AA)
        cv2.putText(overlay, "CENTER PROXY", (com2[0] + 10, com2[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, center_color, 1, cv2.LINE_AA)
        state = f"L:{'SLIP' if slip[frame_index,0] else 'CONTACT' if contact[frame_index,0] else 'SWING'}  R:{'SLIP' if slip[frame_index,1] else 'CONTACT' if contact[frame_index,1] else 'SWING'}"
        cv2.putText(overlay, state, (defaults.WIDTH - 310, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 2, cv2.LINE_AA)
        _draw_state_badge(
            overlay,
            (defaults.WIDTH - 78, 61),
            side_colors[0],
            is_contact=bool(contact[frame_index, 0]),
            is_slip=bool(slip[frame_index, 0]),
        )
        _draw_state_badge(
            overlay,
            (defaults.WIDTH - 34, 61),
            side_colors[1],
            is_contact=bool(contact[frame_index, 1]),
            is_slip=bool(slip[frame_index, 1]),
        )
        target_writer.write(overlay)
    input_writer.release(); target_writer.release()
    _encode_h264(input_tmp, input_path); _encode_h264(target_tmp, target_path)
    input_tmp.unlink(); target_tmp.unlink()
    metrics = {
        "left_contact_frames": int(contact[:, 0].sum()),
        "right_contact_frames": int(contact[:, 1].sum()),
        "left_slip_frames": int(slip[:, 0].sum()),
        "right_slip_frames": int(slip[:, 1].sum()),
        "max_horizontal_foot_speed_heights_per_second": float(speed.max()),
        "skeleton_height_source_units": float(signals["skeleton_height"]),
        "slip_threshold_heights_per_second": float(signals["slip_threshold"]),
        "median_contact_speed_heights_per_second": float(signals["median_contact_speed"]),
        "contact_speed_mad_heights_per_second": float(signals["contact_speed_mad"]),
        "floor_height_source_units": float(signals["floor_height"]),
        "floor_line_pixel_y": floor_y,
        "projection": "fixed-oblique-xz-35deg",
    }
    return video_metadata(input_path), video_metadata(target_path), metrics


def enumerate_candidates(archive: zipfile.ZipFile) -> list[dict[str, Any]]:
    asf_members = sorted(
        info.filename for info in archive.infolist()
        if not info.is_dir() and info.filename.lower().endswith(".asf")
    )
    amc_members = sorted(
        info.filename for info in archive.infolist()
        if not info.is_dir() and info.filename.lower().endswith(".amc")
    )
    if defaults.EXPECTED_ASF_MEMBERS is not None and len(asf_members) != defaults.EXPECTED_ASF_MEMBERS:
        raise ValueError(f"expected {defaults.EXPECTED_ASF_MEMBERS} ASF members, found {len(asf_members)}")
    if defaults.EXPECTED_AMC_MEMBERS is not None and len(amc_members) != defaults.EXPECTED_AMC_MEMBERS:
        raise ValueError(f"expected {defaults.EXPECTED_AMC_MEMBERS} AMC members, found {len(amc_members)}")
    asf_by_directory_and_stem = {
        (str(PurePosixPath(member).parent), PurePosixPath(member).stem.lower()): member
        for member in asf_members
    }
    candidates: list[dict[str, Any]] = []
    for member in amc_members:
        path = PurePosixPath(member)
        subject = path.stem.split("_", 1)[0].lower()
        asf_member = asf_by_directory_and_stem.get((str(path.parent), subject))
        if asf_member is None:
            raise ValueError(f"no same-directory ASF skeleton for {member}")
        motion = parse_amc(archive.read(member).decode("utf-8", errors="strict"))
        for start, end in window_bounds(len(motion.frames)):
            candidates.append({
                "ordinal": len(candidates), "member": member, "asf_member": asf_member,
                "start": start, "end": end, "frames": end - start,
                "subject": subject, "is_tail": end - start < defaults.WINDOW_SIZE,
            })
    if defaults.EXPECTED_CANDIDATES is not None and len(candidates) != defaults.EXPECTED_CANDIDATES:
        raise ValueError(f"expected {defaults.EXPECTED_CANDIDATES} candidates, found {len(candidates)}")
    return candidates


def select_gate_b(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(candidates) < 8:
        raise ValueError("Gate B requires at least eight candidates")
    selected: list[dict[str, Any]] = []
    for tail in (False, True):
        pool = [row for row in candidates if row["is_tail"] == tail]
        if len(pool) >= 4:
            selected.extend(pool[round(index * (len(pool) - 1) / 3)] for index in range(4))
    for row in candidates:
        if len(selected) >= 8:
            break
        if row not in selected:
            selected.append(row)
    if len(selected) != 8:
        raise ValueError("could not select eight deterministic Gate B candidates")
    return selected


def _open_archive(s3_client: Any) -> zipfile.ZipFile:
    reader = reader_for_uri(
        s3_client,
        defaults.SOURCE_ARCHIVE_URI,
        version_id=defaults.SOURCE_ARCHIVE_VERSION,
    )
    if reader.size != defaults.SOURCE_ARCHIVE_BYTES:
        raise ValueError("canonical Raw archive byte count mismatch")
    return zipfile.ZipFile(reader)


class TaskPipeline:
    def __init__(self, config: dict[str, Any] | None = None):
        values = config or {}
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.stage = values.get("stage", "local")
        if self.stage not in {"local", "validation", "full"}:
            raise ValueError("stage must be local, validation, or full")
        self.limit = values.get("limit")
        self.producing_commit = values.get("producing_commit")
        self.s3 = values.get("s3_client") or boto3.client("s3", region_name="us-east-2")

    def _assert_formal_identity(self) -> None:
        if self.stage == "local":
            return
        if not isinstance(self.producing_commit, str) or not FULL_SHA.fullmatch(self.producing_commit):
            raise ValueError("formal generation requires a full producing commit SHA")
        repository = Path(__file__).resolve().parents[5]
        head = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repository), "status", "--porcelain=v1", "--untracked-files=all"], text=True
        )
        if head != self.producing_commit or status:
            raise ValueError("formal generation requires the exact clean producing commit")

    def run(self) -> dict[str, Any]:
        self._assert_formal_identity()
        self.output_root.mkdir(parents=True, exist_ok=True)
        with _open_archive(self.s3) as archive:
            candidates = enumerate_candidates(archive)
            selected = select_gate_b(candidates) if self.stage == "validation" else candidates
            if self.limit is not None:
                if self.stage != "local":
                    raise ValueError("sample limits are local-only")
                selected = selected[: int(self.limit)]
            rows: list[dict[str, Any]] = []
            cached_member = None
            cached_skeleton: Skeleton | None = None
            cached_motion: Motion | None = None
            for candidate in selected:
                sample_id = f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{candidate['ordinal'] + 1:09d}"
                destination = self.output_root / sample_id
                if destination.exists():
                    validate_sample(destination)
                    rows.append({"sample_id": sample_id, "status": "skipped", **candidate})
                    continue
                if cached_member != candidate["member"]:
                    cached_skeleton = parse_asf(archive.read(candidate["asf_member"]).decode("utf-8", errors="strict"))
                    cached_motion = parse_amc(archive.read(candidate["member"]).decode("utf-8", errors="strict"))
                    cached_member = candidate["member"]
                assert cached_skeleton is not None and cached_motion is not None
                names, edges, positions = forward_kinematics(
                    cached_skeleton, cached_motion, candidate["start"], candidate["end"]
                )
                temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=self.output_root))
                try:
                    input_path, target_path = temporary / "input.mp4", temporary / "target.mp4"
                    input_media, target_media, metrics = render_pair(
                        names, edges, positions, PurePosixPath(candidate["member"]).stem,
                        input_path, target_path,
                    )
                    if input_media != target_media or input_media["num_frames"] != candidate["frames"]:
                        raise ValueError("rendered Input/Target timing mismatch")
                    source = {
                        "dataset": defaults.DATASET_NAME, "split": "all",
                        "sample_id": f"{candidate['member']}:{candidate['start']}-{candidate['end'] - 1}",
                        "uri": defaults.SOURCE_ARCHIVE_URI,
                    }
                    optional = {
                        "archive_version_id": defaults.SOURCE_ARCHIVE_VERSION,
                        "archive_sha256": defaults.SOURCE_ARCHIVE_SHA256,
                        "archive_member": candidate["member"],
                        "window": {"start_frame": candidate["start"], "end_frame": candidate["end"] - 1, "num_frames": candidate["frames"]},
                        "source_frame_time_seconds": 1.0 / defaults.FPS,
                        "source_license": defaults.SOURCE_LICENSE,
                        "overlay_encoding": defaults.OVERLAY_ENCODING,
                        "contact_definition": {
                            "floor_percentile": 2,
                            "max_height_fraction_of_skeleton": defaults.CONTACT_HEIGHT_FRACTION,
                            "max_vertical_speed_heights_per_second": defaults.CONTACT_VERTICAL_SPEED_HEIGHTS_PER_SECOND,
                            "slip_min_horizontal_speed_heights_per_second": defaults.SLIP_SPEED_HEIGHTS_PER_SECOND,
                            "slip_contact_speed_mad_multiplier": defaults.SLIP_SPEED_MAD_MULTIPLIER,
                        },
                        "metrics": metrics,
                    }
                    metadata = {
                        "schema_version": "1.2", "sample_id": sample_id,
                        "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME, "modality": "v2v"},
                        "source": source,
                        "media": {
                            "input": {"file": "input_video.mp4", **input_media},
                            "target": {"file": "target_video.mp4", **target_media},
                        },
                        "pipeline": {"name": defaults.PIPELINE_NAME, "version": defaults.PIPELINE_VERSION, "commit": self.producing_commit},
                        "optional": optional,
                    }
                    metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
                    write_sample(TaskSample(sample_id, defaults.PROMPT, input_path, target_path, metadata), self.output_root)
                    shutil.rmtree(temporary, ignore_errors=True)
                except Exception:
                    shutil.rmtree(temporary, ignore_errors=True)
                    raise
                rows.append({"sample_id": sample_id, "status": "written", **candidate, "metrics": metrics})
        audit = {
            "schema_version": "task423-generation-audit/1", "stage": self.stage,
            "source": {
                "uri": defaults.SOURCE_ARCHIVE_URI, "version_id": defaults.SOURCE_ARCHIVE_VERSION,
                "bytes": defaults.SOURCE_ARCHIVE_BYTES, "sha256": defaults.SOURCE_ARCHIVE_SHA256,
                "inventory_uri": defaults.SOURCE_INVENTORY_URI,
                "inventory_version_id": defaults.SOURCE_INVENTORY_VERSION,
                "inventory_sha256": defaults.SOURCE_INVENTORY_SHA256,
            },
            "candidate_count": len(candidates), "selected_count": len(selected), "samples": rows,
        }
        audit["audit_sha256"] = canonical_sha256(audit)
        return audit
