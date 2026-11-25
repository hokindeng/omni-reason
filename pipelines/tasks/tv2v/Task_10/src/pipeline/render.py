"""Source-specific deterministic tracking_overlay_v3 renderers for Task 10."""

from __future__ import annotations

import bisect
import configparser
import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
import tarfile
import zipfile
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any

import ijson
from PIL import Image, ImageDraw

from .config import DEFAULT_CONFIG
from .render_spec import (
    BALL_BOX_RGB,
    BALL_BOX_WIDTH_PX,
    MOTION_HEAD_SIZE_PX,
    MOTION_LINE_WIDTH_PX,
    PLAYER_BOX_RGB,
    PLAYER_BOX_WIDTH_PX,
    RENDER_SPEC_VERSION,
    WIDE_CROP_HEIGHT,
    WIDE_CROP_WIDTH,
    WIDE_OUTPUT_HEIGHT,
    WIDE_OUTPUT_WIDTH,
    WIDE_SOURCE_HEIGHT,
    WIDE_SOURCE_WIDTH,
    canonical_label,
    motion_arrow_endpoint,
    prompt_for_source,
    render_spec_for_source,
)
from .s3io import download_if_needed, open_s3_zip_reader
from .sources import Candidate, PlannedCandidate

IDENTITY_RULE = "first_observation_xy_trajectory_v1"


class IneligibleCandidateError(ValueError):
    """A stable source slot cannot produce the approved 120-frame Task 10 sample."""


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-800:]}")


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,duration",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise IneligibleCandidateError(f"expected one video stream, found {len(streams)}")
    stream = streams[0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
    duration = float(stream.get("duration") or 0.0)
    frame_text = stream.get("nb_frames")
    frame_count = int(frame_text) if frame_text not in (None, "N/A") else round(duration * fps)
    return {
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 6),
        "num_frames": frame_count,
        "duration_seconds": round(duration, 6),
    }


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
    width: int = MOTION_LINE_WIDTH_PX,
) -> None:
    draw.line((*start, *end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = MOTION_HEAD_SIZE_PX
    left = (end[0] - size * math.cos(angle - 0.55), end[1] - size * math.sin(angle - 0.55))
    right = (end[0] - size * math.cos(angle + 0.55), end[1] - size * math.sin(angle + 0.55))
    draw.polygon((end, left, right), fill=color)


def _encode_frames(frame_dir: Path, fps: float, output: Path) -> None:
    _run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.8f}",
        "-i", str(frame_dir / "%06d.png"), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ])


def _fraction(value: Decimal | int, denominator: Decimal | int = 1) -> Fraction:
    return Fraction(value) / Fraction(denominator)


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _canonicalize_tracks(
    frames: list[list[dict[str, Any]]],
    render_spec: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    trajectories: dict[str, list[list[int | str]]] = {}
    first_positions: dict[str, tuple[int, Fraction, Fraction]] = {}
    for frame_offset, records in enumerate(frames):
        seen: set[str] = set()
        for record in records:
            if record["is_ball"]:
                continue
            track_id = str(record["track_id"])
            if track_id in seen:
                raise IneligibleCandidateError(f"duplicate track within output frame {frame_offset}")
            seen.add(track_id)
            normalized = record["normalized"]
            center_x, center_y = normalized[:2]
            first_positions.setdefault(track_id, (frame_offset, center_x, center_y))
            trajectories.setdefault(track_id, []).append(
                [frame_offset, *(_fraction_text(value) for value in normalized)]
            )
    if not trajectories:
        raise IneligibleCandidateError("no non-ball tracks in the approved 120-frame window")

    sortable: list[tuple[tuple[Any, ...], str, str]] = []
    for track_id, trajectory in trajectories.items():
        serialized = json.dumps(trajectory, ensure_ascii=False, separators=(",", ":"))
        trajectory_digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        first_frame, center_x, center_y = first_positions[track_id]
        sortable.append(((first_frame, center_x, center_y, trajectory_digest), track_id, trajectory_digest))
    sortable.sort(key=lambda item: item[0])
    for previous, current in zip(sortable, sortable[1:]):
        if previous[0] == current[0]:
            raise IneligibleCandidateError("ambiguous tracks have identical observable ordering keys")

    labels: dict[str, str] = {}
    assignments: list[dict[str, str]] = []
    for label_index, (_, track_id, trajectory_digest) in enumerate(sortable, start=1):
        label = canonical_label(label_index, render_spec)
        labels[track_id] = label
        assignments.append({"label": label, "trajectory_sha256": trajectory_digest})
    assignment_json = json.dumps(assignments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    identity = {
        "rule": IDENTITY_RULE,
        "label_count": len(labels),
        "assignment_digest": hashlib.sha256(assignment_json.encode("utf-8")).hexdigest(),
    }
    return labels, identity


def _skillcorner_match_allowlist(archive: tarfile.TarFile, member_name: str) -> dict[str, Any]:
    handle = archive.extractfile(member_name)
    if handle is None:
        raise IneligibleCandidateError("missing SkillCorner match metadata")
    pitch_length = pitch_width = home_team_id = None
    team_by_player: dict[int, int | None] = {}
    current_id = current_team = None
    for prefix, event, value in ijson.parse(handle):
        if prefix == "pitch_length" and event in ("number", "string"):
            pitch_length = Decimal(str(value))
        elif prefix == "pitch_width" and event in ("number", "string"):
            pitch_width = Decimal(str(value))
        elif prefix == "home_team.id" and event in ("number", "string"):
            home_team_id = int(value)
        elif prefix == "players.item" and event == "start_map":
            current_id = current_team = None
        elif prefix == "players.item.id" and event in ("number", "string"):
            current_id = int(value)
        elif prefix == "players.item.team_id" and event in ("number", "string", "null"):
            current_team = None if value is None else int(value)
        elif prefix == "players.item" and event == "end_map" and current_id is not None:
            team_by_player[current_id] = current_team
    if pitch_length is None or pitch_width is None or home_team_id is None or not team_by_player:
        raise IneligibleCandidateError("SkillCorner allowlisted match fields are incomplete")
    return {
        "pitch_length": pitch_length,
        "pitch_width": pitch_width,
        "home_team_id": home_team_id,
        "team_by_player": team_by_player,
    }


def _skillcorner_tracking_window(handle) -> list[dict[str, Any]]:
    window: list[dict[str, Any]] = []
    previous_frame: int | None = None
    for line in handle:
        if not line.strip():
            continue
        raw = json.loads(line)
        frame_number = int(raw["frame"])
        players = []
        for player in raw.get("player_data") or []:
            if player.get("player_id") is None or player.get("x") is None or player.get("y") is None:
                continue
            players.append({
                "player_id": int(player["player_id"]),
                "x": Decimal(str(player["x"])),
                "y": Decimal(str(player["y"])),
            })
        ball_raw = raw.get("ball_data") or {}
        ball = {
            "x": None if ball_raw.get("x") is None else Decimal(str(ball_raw["x"])),
            "y": None if ball_raw.get("y") is None else Decimal(str(ball_raw["y"])),
        }
        if len(players) < 20 or (previous_frame is not None and frame_number != previous_frame + 1):
            window = []
        window.append({"frame": frame_number, "players": players, "ball": ball})
        previous_frame = frame_number
        if len(window) == DEFAULT_CONFIG.max_frames:
            return window
        if len(players) < 20:
            window = []
            previous_frame = None
    raise IneligibleCandidateError("no contiguous complete 120-frame SkillCorner window")


def _skillcorner_records(
    window: list[dict[str, Any]], pitch_length: Decimal, pitch_width: Decimal,
) -> list[list[dict[str, Any]]]:
    output: list[list[dict[str, Any]]] = []
    margin = Decimal(48)
    output_width = Decimal(DEFAULT_CONFIG.width)
    output_height = Decimal(640)
    visible_width = output_width - margin * 2
    visible_height = output_height - margin * 2
    for frame in window:
        records = []
        for player in frame["players"]:
            px = margin + (player["x"] + pitch_length / 2) / pitch_length * visible_width
            py = output_height - margin - (player["y"] + pitch_width / 2) / pitch_width * visible_height
            records.append({
                "track_id": str(player["player_id"]),
                "is_ball": False,
                "normalized": (_fraction(px, output_width), _fraction(py, output_height)),
            })
        output.append(records)
    return output


def _pitch_frame(
    pitch_length: Decimal,
    pitch_width: Decimal,
    players: list[dict[str, Any]],
    ball: dict[str, Any],
    team_by_player: dict[int, int | None],
    home_team_id: int,
    labels: dict[str, str],
    prior_positions: dict[str, tuple[float, float]],
    with_annotations: bool,
    render_spec: dict[str, Any],
) -> tuple[Image.Image, int, dict[str, tuple[float, float]]]:
    width, height = DEFAULT_CONFIG.width, 640
    margin = 48
    image = Image.new("RGB", (width, height), "#1f7a34")
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = margin, margin, width - margin, height - margin
    draw.rectangle((x0, y0, x1, y1), outline="white", width=3)
    draw.line((width / 2, y0, width / 2, y1), fill="white", width=2)
    radius = (height - 2 * margin) * 9.15 / float(pitch_width)
    draw.ellipse((width / 2 - radius, height / 2 - radius, width / 2 + radius, height / 2 + radius), outline="white", width=2)

    def project(x: Decimal, y: Decimal) -> tuple[float, float]:
        px = x0 + float((x + pitch_length / 2) / pitch_length) * (x1 - x0)
        py = y1 - float((y + pitch_width / 2) / pitch_width) * (y1 - y0)
        return px, py

    rendered = 0
    current_positions: dict[str, tuple[float, float]] = {}
    for player in players:
        player_id = int(player["player_id"])
        track_key = str(player_id)
        position = project(player["x"], player["y"])
        color = (76, 155, 232) if team_by_player.get(player_id) == home_team_id else (232, 86, 76)
        px, py = position
        current_positions[track_key] = position
        draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color, outline="black", width=2)
        if with_annotations:
            label_style = render_spec["label_style"]
            draw.text(
                (px + 8, py - 13),
                labels[track_key],
                fill=tuple(label_style["fill_rgb"]),
                stroke_width=int(label_style["outline_width_px"]),
                stroke_fill=tuple(label_style["outline_rgb"]),
            )
            endpoint = motion_arrow_endpoint(
                position, prior_positions.get(track_key), render_spec
            )
            if endpoint is not None:
                _draw_arrow(
                    draw,
                    position,
                    endpoint,
                    tuple(render_spec["motion_cue"]["color_rgb"]),
                )
            rendered += 1
    if ball.get("x") is not None and ball.get("y") is not None:
        px, py = project(ball["x"], ball["y"])
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill="white", outline="black", width=1)
    return image, rendered, current_positions


def render_skillcorner(client, candidate: Candidate, cache_dir: Path, work_dir: Path) -> dict[str, Any]:
    archive_path = download_if_needed(
        client, candidate.archive_uri, cache_dir / "skillcorner_opendata.tar.gz"
    )
    match_name = f"{candidate.member_prefix}/{candidate.unit_id}_match.json"
    tracking_name = f"{candidate.member_prefix}/{candidate.unit_id}_tracking_extrapolated.jsonl"
    with tarfile.open(archive_path, "r:gz") as archive:
        fields = _skillcorner_match_allowlist(archive, match_name)
        tracking_file = archive.extractfile(tracking_name)
        if tracking_file is None:
            raise IneligibleCandidateError("missing SkillCorner tracking member")
        window = _skillcorner_tracking_window(tracking_file)
    canonical_frames = _skillcorner_records(window, fields["pitch_length"], fields["pitch_width"])
    render_spec = render_spec_for_source(candidate.source, candidate.split)
    labels, identity = _canonicalize_tracks(canonical_frames, render_spec)

    input_frames = work_dir / "input_frames"
    target_frames = work_dir / "target_frames"
    input_frames.mkdir()
    target_frames.mkdir()
    position_history: list[dict[str, tuple[float, float]]] = []
    annotation_count = 0
    for frame_index, frame in enumerate(window):
        history_offset = int(render_spec["motion_history"])
        prior_positions = (
            position_history[frame_index - history_offset]
            if frame_index >= history_offset
            else {}
        )
        input_image, _, current_positions = _pitch_frame(
            fields["pitch_length"], fields["pitch_width"], frame["players"], frame["ball"],
            fields["team_by_player"], fields["home_team_id"], labels, {}, False, render_spec,
        )
        target_image, count, _ = _pitch_frame(
            fields["pitch_length"], fields["pitch_width"], frame["players"], frame["ball"],
            fields["team_by_player"], fields["home_team_id"], labels, prior_positions, True,
            render_spec,
        )
        position_history.append(current_positions)
        input_image.save(input_frames / f"{frame_index:06d}.png")
        target_image.save(target_frames / f"{frame_index:06d}.png")
        annotation_count += count
    input_video = work_dir / "input_video.mp4"
    target_video = work_dir / "target_video.mp4"
    _encode_frames(input_frames, DEFAULT_CONFIG.skillcorner_fps, input_video)
    _encode_frames(target_frames, DEFAULT_CONFIG.skillcorner_fps, target_video)
    return {
        "input_video": input_video,
        "target_video": target_video,
        "annotation_count": annotation_count,
        "window_start_frame": int(window[0]["frame"]),
        "source_geometry": {"width": DEFAULT_CONFIG.width, "height": 640},
        "identity_canonicalization": identity,
        "render_spec": render_spec,
        "prompt": prompt_for_source(candidate.source, candidate.split),
        "source_dataset": "SkillCorner Open Data",
        "source_license": "MIT repository license; attribution requested; underlying rights separate",
        "annotation_kind": "pitch_coordinates_with_persistent_tracks",
    }


def _extract_video_frames(
    source: Path,
    destination: Path,
    *,
    start_frame: int = 1,
    crop: dict[str, Any] | None = None,
) -> tuple[float, int, int]:
    source_media = probe_video(source)
    end_frame = start_frame + DEFAULT_CONFIG.max_frames - 1
    if start_frame <= 0 or int(source_media["num_frames"]) < end_frame:
        raise IneligibleCandidateError(
            f"source video has fewer than the required {end_frame} readable frames"
        )
    original_width = int(source_media["width"])
    original_height = int(source_media["height"])
    first_index = start_frame - 1
    last_index = end_frame - 1
    filters = [f"select='between(n,{first_index},{last_index})'"]
    if crop is not None:
        if (
            int(crop["left"]) < 0
            or int(crop["top"]) < 0
            or int(crop["width"]) <= 0
            or int(crop["height"]) <= 0
            or int(crop["left"]) + int(crop["width"]) > original_width
            or int(crop["top"]) + int(crop["height"]) > original_height
        ):
            raise IneligibleCandidateError("frozen crop lies outside the source video")
        filters.append(
            f"crop={int(crop['width'])}:{int(crop['height'])}:"
            f"{int(crop['left'])}:{int(crop['top'])}"
        )
        filters.append(
            f"scale={int(crop['output_width'])}:{int(crop['output_height'])}:flags=lanczos"
        )
    else:
        filters.append(f"scale={DEFAULT_CONFIG.width}:-2:flags=lanczos")
    filters.append("setpts=N/FRAME_RATE/TB")
    destination.mkdir()
    _run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vf",
            ",".join(filters),
            "-vsync",
            "0",
            "-frames:v",
            str(DEFAULT_CONFIG.max_frames),
            str(destination / "%06d.png"),
        ]
    )
    frames = sorted(destination.glob("*.png"))
    if len(frames) != DEFAULT_CONFIG.max_frames:
        raise IneligibleCandidateError(f"decoded {len(frames)} frames instead of 120")
    return float(source_media["fps"]), original_width, original_height


def _soccertrack_annotations(text: str) -> tuple[dict[int, list[dict[str, Any]]], int]:
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 5:
        raise IneligibleCandidateError("SoccerTrack annotation CSV is too short")
    team_row, player_row, attribute_row = rows[:3]
    groups: list[tuple[str, str, dict[str, int]]] = []
    column = 1
    while column + 3 < len(attribute_row):
        attributes = {attribute_row[column + offset]: column + offset for offset in range(4)}
        groups.append((team_row[column], player_row[column], attributes))
        column += 4
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in rows[4:]:
        if not row or not row[0].strip().isdigit():
            continue
        frame_index = int(row[0])
        if frame_index in by_frame:
            raise IneligibleCandidateError(f"duplicate SoccerTrack annotation frame {frame_index}")
        records: list[dict[str, Any]] = []
        for team_id, player_id, attributes in groups:
            try:
                x = Decimal(row[attributes["bb_left"]])
                y = Decimal(row[attributes["bb_top"]])
                width = Decimal(row[attributes["bb_width"]])
                height = Decimal(row[attributes["bb_height"]])
            except (KeyError, IndexError, InvalidOperation, ValueError):
                continue
            if width <= 0 or height <= 0:
                continue
            records.append({
                "track_id": f"{team_id}:{player_id}",
                "team_id": team_id,
                "bbox": (x, y, width, height),
                "is_ball": team_id == "BALL",
            })
        by_frame[frame_index] = records
    return by_frame, len(groups)


def _require_soccertrack_window(
    annotations: dict[int, list[dict[str, Any]]], start_frame: int,
) -> None:
    end_frame = start_frame + DEFAULT_CONFIG.max_frames - 1
    missing = [frame for frame in range(start_frame, end_frame + 1) if frame not in annotations]
    if missing:
        raise IneligibleCandidateError(
            f"SoccerTrack CSV lacks {len(missing)} frame rows in {start_frame}..{end_frame}"
        )
    player_count = sum(
        not record["is_ball"]
        for frame in range(start_frame, end_frame + 1)
        for record in annotations[frame]
    )
    if player_count <= 0:
        raise IneligibleCandidateError("SoccerTrack window has no positive player boxes")


def _record_center(record: dict[str, Any]) -> tuple[float, float]:
    x, y, width, height = (float(value) for value in record["bbox"])
    return x + width / 2, y + height / 2


def _choose_wide_crop(
    annotations: dict[int, list[dict[str, Any]]],
    start_frame: int,
    original_width: int,
    original_height: int,
) -> dict[str, Any]:
    if (original_width, original_height) != (WIDE_SOURCE_WIDTH, WIDE_SOURCE_HEIGHT):
        raise IneligibleCandidateError(
            f"wide source geometry must be {WIDE_SOURCE_WIDTH}x{WIDE_SOURCE_HEIGHT}, "
            f"found {original_width}x{original_height}"
        )
    records = [
        record
        for frame in range(start_frame, start_frame + DEFAULT_CONFIG.max_frames)
        for record in annotations[frame]
    ]
    player_centers = sorted(
        _record_center(record)[0] for record in records if not record["is_ball"]
    )
    ball_centers = sorted(
        _record_center(record)[0] for record in records if record["is_ball"]
    )
    if not player_centers:
        raise IneligibleCandidateError("wide window has no player centers for crop selection")
    max_left = original_width - WIDE_CROP_WIDTH
    candidate_lefts = {0, max_left}
    for record in records:
        center_x, _ = _record_center(record)
        for value in (
            center_x,
            center_x - WIDE_CROP_WIDTH,
            center_x - WIDE_CROP_WIDTH / 2,
        ):
            candidate_lefts.add(max(0, min(max_left, round(value))))

    def count_inside(values: list[float], left: int) -> int:
        return bisect.bisect_right(values, left + WIDE_CROP_WIDTH) - bisect.bisect_left(
            values, left
        )

    anchor = median(player_centers)
    left = max(
        candidate_lefts,
        key=lambda value: (
            count_inside(player_centers, value),
            count_inside(ball_centers, value),
            -abs((value + WIDE_CROP_WIDTH / 2) - anchor),
            -value,
        ),
    )
    players_inside = count_inside(player_centers, left)
    balls_inside = count_inside(ball_centers, left)
    return {
        "policy_version": RENDER_SPEC_VERSION,
        "left": left,
        "top": 0,
        "width": WIDE_CROP_WIDTH,
        "height": WIDE_CROP_HEIGHT,
        "output_width": WIDE_OUTPUT_WIDTH,
        "output_height": WIDE_OUTPUT_HEIGHT,
        "player_annotations_inside": players_inside,
        "player_annotations_total": len(player_centers),
        "player_coverage": round(players_inside / len(player_centers), 9),
        "ball_annotations_inside": balls_inside,
        "ball_annotations_total": len(ball_centers),
        "ball_coverage": (
            None if not ball_centers else round(balls_inside / len(ball_centers), 9)
        ),
    }


def _record_is_visible(record: dict[str, Any], crop: dict[str, Any] | None) -> bool:
    if crop is None:
        return True
    center_x, center_y = _record_center(record)
    return (
        float(crop["left"]) <= center_x <= float(crop["left"] + crop["width"])
        and float(crop["top"]) <= center_y <= float(crop["top"] + crop["height"])
    )


def _box_canonical_frames(
    annotations: dict[int, list[dict[str, Any]]],
    original_width: int,
    original_height: int,
    *,
    start_frame: int = 1,
    crop: dict[str, Any] | None = None,
) -> list[list[dict[str, Any]]]:
    normalizer_width = int(crop["width"]) if crop is not None else original_width
    normalizer_height = int(crop["height"]) if crop is not None else original_height
    left = int(crop["left"]) if crop is not None else 0
    top = int(crop["top"]) if crop is not None else 0
    frames: list[list[dict[str, Any]]] = []
    for frame_number in range(start_frame, start_frame + DEFAULT_CONFIG.max_frames):
        records = []
        for record in annotations.get(frame_number, []):
            if not _record_is_visible(record, crop):
                continue
            x, y, width, height = record["bbox"]
            records.append({
                **record,
                "normalized": (
                    _fraction(x + width / 2 - left, normalizer_width),
                    _fraction(y + height / 2 - top, normalizer_height),
                    _fraction(width, normalizer_width),
                    _fraction(height, normalizer_height),
                ),
            })
        frames.append(records)
    return frames


def _sportsmot_frame_number(name: str) -> int | None:
    path = Path(name)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not path.stem.isdigit():
        return None
    frame_number = int(path.stem)
    if not 1 <= frame_number <= DEFAULT_CONFIG.max_frames:
        return None
    return frame_number


def _render_box_sequence(
    input_frames: Path,
    target_frames: Path,
    annotations: dict[int, list[dict[str, Any]]],
    labels: dict[str, str],
    original_width: int,
    original_height: int,
    render_spec: dict[str, Any],
    *,
    start_frame: int = 1,
    crop: dict[str, Any] | None = None,
) -> int:
    target_frames.mkdir()
    frame_paths = sorted(input_frames.glob("*.png"))
    if len(frame_paths) != DEFAULT_CONFIG.max_frames:
        raise IneligibleCandidateError("box renderer requires exactly 120 input frames")
    rendered = 0
    if render_spec["player_geometry"] not in {
        "bounding_box",
        "bounding_box_center_inside_crop",
    }:
        raise ValueError("box renderer received an unsupported player geometry")
    if render_spec["color_policy"] != "fixed_cyan_player_box":
        raise ValueError("box renderer requires fixed_cyan_player_box color policy")
    position_history: list[dict[str, tuple[float, float]]] = []
    for output_index, frame_path in enumerate(frame_paths):
        image = Image.open(frame_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        visible_width = int(crop["width"]) if crop is not None else original_width
        visible_height = int(crop["height"]) if crop is not None else original_height
        left = int(crop["left"]) if crop is not None else 0
        top = int(crop["top"]) if crop is not None else 0
        scale_x = image.width / visible_width
        scale_y = image.height / visible_height
        source_frame = start_frame + output_index
        history_offset = int(render_spec["motion_history"])
        prior_positions = (
            position_history[output_index - history_offset]
            if output_index >= history_offset
            else {}
        )
        current_positions: dict[str, tuple[float, float]] = {}
        for record in annotations.get(source_frame, []):
            if not _record_is_visible(record, crop):
                continue
            x, y, width, height = (float(value) for value in record["bbox"])
            x, width = (x - left) * scale_x, width * scale_x
            y, height = (y - top) * scale_y, height * scale_y
            x0 = max(0.0, x)
            y0 = max(0.0, y)
            x1 = min(float(image.width - 1), x + width)
            y1 = min(float(image.height - 1), y + height)
            if x1 <= x0 or y1 <= y0:
                continue
            track_key = str(record["track_id"])
            if record["is_ball"]:
                if render_spec["ball_policy"] == "none":
                    continue
                if render_spec["ball_policy"] not in {
                    "white_ball_box_when_visible",
                    "white_ball_box_when_center_inside_crop",
                }:
                    raise ValueError("box renderer received an unsupported ball policy")
                draw.rectangle(
                    (x0, y0, x1, y1),
                    outline=BALL_BOX_RGB,
                    width=BALL_BOX_WIDTH_PX,
                )
                continue
            label = labels[track_key]
            draw.rectangle(
                (x0, y0, x1, y1),
                outline=PLAYER_BOX_RGB,
                width=PLAYER_BOX_WIDTH_PX,
            )
            label_style = render_spec["label_style"]
            draw.text(
                (x0 + 2, max(0, y0 - 15)),
                label,
                fill=tuple(label_style["fill_rgb"]),
                stroke_width=int(label_style["outline_width_px"]),
                stroke_fill=tuple(label_style["outline_rgb"]),
            )
            center = (x + width / 2, y + height / 2)
            current_positions[track_key] = center
            endpoint = motion_arrow_endpoint(
                center, prior_positions.get(track_key), render_spec
            )
            if endpoint is not None:
                _draw_arrow(
                    draw,
                    center,
                    endpoint,
                    tuple(render_spec["motion_cue"]["color_rgb"]),
                )
            rendered += 1
        position_history.append(current_positions)
        image.save(target_frames / frame_path.name)
    return rendered


def _soccertrack_source(
    client,
    candidate: PlannedCandidate | Candidate,
    cache_dir: Path,
) -> tuple[Path, str]:
    reader = open_s3_zip_reader(client, candidate.archive_uri)
    source_root = cache_dir / "soccertrack" / candidate.split
    source_root.mkdir(parents=True, exist_ok=True)
    source_video = source_root / f"{candidate.unit_id}.mp4"
    annotation_path = source_root / f"{candidate.unit_id}.csv"
    try:
        with zipfile.ZipFile(reader) as archive:
            video_member = f"{candidate.split}/videos/{candidate.unit_id}.mp4"
            annotation_member = f"{candidate.split}/annotations/{candidate.unit_id}.csv"
            for member, destination in (
                (video_member, source_video),
                (annotation_member, annotation_path),
            ):
                info = archive.getinfo(member)
                if destination.exists() and destination.stat().st_size != info.file_size:
                    raise IneligibleCandidateError(
                        f"cached SoccerTrack member has wrong size: {destination}"
                    )
                if not destination.exists():
                    temporary = destination.with_suffix(destination.suffix + ".partial")
                    if temporary.exists():
                        raise IneligibleCandidateError(
                            f"partial SoccerTrack cache member requires inspection: {temporary}"
                        )
                    with archive.open(member) as source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    if temporary.stat().st_size != info.file_size:
                        raise IneligibleCandidateError("cached SoccerTrack member size mismatch")
                    temporary.replace(destination)
    except (KeyError, zipfile.BadZipFile) as error:
        raise IneligibleCandidateError("missing or unreadable SoccerTrack source pair") from error
    finally:
        reader.close()
    return source_video, annotation_path.read_text(encoding="utf-8-sig")


def render_soccertrack(
    client,
    candidate: PlannedCandidate | Candidate,
    cache_dir: Path,
    work_dir: Path,
) -> dict[str, Any]:
    source_video, annotation_text = _soccertrack_source(client, candidate, cache_dir)
    annotations, _ = _soccertrack_annotations(annotation_text)
    if candidate.window_start is None or candidate.window_end is None:
        raise IneligibleCandidateError("SoccerTrack candidate lacks a frozen frame window")
    _require_soccertrack_window(annotations, candidate.window_start)
    source_media = probe_video(source_video)
    original_width = int(source_media["width"])
    original_height = int(source_media["height"])
    crop = None
    if candidate.split == "wide_view":
        crop = _choose_wide_crop(
            annotations, candidate.window_start, original_width, original_height
        )
        frozen_crop = getattr(candidate, "crop", None)
        if frozen_crop is not None and crop != frozen_crop:
            raise IneligibleCandidateError("recomputed wide crop disagrees with frozen manifest")
    elif candidate.split != "top_view":
        raise IneligibleCandidateError(f"unsupported SoccerTrack split: {candidate.split}")
    input_frames = work_dir / "input_frames"
    target_frames = work_dir / "target_frames"
    fps, decoded_width, decoded_height = _extract_video_frames(
        source_video,
        input_frames,
        start_frame=candidate.window_start,
        crop=crop,
    )
    if (decoded_width, decoded_height) != (original_width, original_height):
        raise IneligibleCandidateError("SoccerTrack source geometry changed during decode")
    canonical_frames = _box_canonical_frames(
        annotations,
        original_width,
        original_height,
        start_frame=candidate.window_start,
        crop=crop,
    )
    render_spec = render_spec_for_source(candidate.source, candidate.split)
    labels, identity = _canonicalize_tracks(canonical_frames, render_spec)
    annotation_count = _render_box_sequence(
        input_frames,
        target_frames,
        annotations,
        labels,
        original_width,
        original_height,
        render_spec,
        start_frame=candidate.window_start,
        crop=crop,
    )
    input_video = work_dir / "input_video.mp4"
    target_video = work_dir / "target_video.mp4"
    _encode_frames(input_frames, fps, input_video)
    _encode_frames(target_frames, fps, target_video)
    return {
        "input_video": input_video,
        "target_video": target_video,
        "annotation_count": annotation_count,
        "window_start_frame": candidate.window_start,
        "window_index": (candidate.window_start - 1) // DEFAULT_CONFIG.max_frames,
        "source_geometry": {"width": original_width, "height": original_height},
        "crop": crop,
        "identity_canonicalization": identity,
        "render_spec": render_spec,
        "prompt": prompt_for_source(candidate.source, candidate.split),
        "source_dataset": "SoccerTrack",
        "source_license": "GNU Lesser General Public License 3.0",
        "annotation_kind": "pixel_bounding_boxes_with_persistent_tracks",
    }


def _sportsmot_source(
    client, candidate: Candidate, cache_dir: Path,
) -> tuple[tarfile.TarFile, list[tarfile.TarInfo], tarfile.TarInfo, tarfile.TarInfo]:
    archive_path = download_if_needed(
        client, candidate.archive_uri, cache_dir / f"sportsmot_{candidate.split}.tar"
    )
    try:
        archive = tarfile.open(archive_path, mode="r:")
        frame_members: list[tarfile.TarInfo] = []
        gt_member = info_member = None
        gt_name = f"{candidate.member_prefix}/gt/gt.txt"
        info_name = f"{candidate.member_prefix}/seqinfo.ini"
        image_prefix = f"{candidate.member_prefix}/img1/"
        for member in archive:
            if member.name == gt_name:
                gt_member = member
            elif member.name == info_name:
                info_member = member
            elif (
                member.isfile()
                and member.name.startswith(image_prefix)
                and _sportsmot_frame_number(member.name) is not None
                and len(frame_members) < DEFAULT_CONFIG.max_frames
            ):
                frame_members.append(member)
            if (
                gt_member is not None
                and info_member is not None
                and len(frame_members) == DEFAULT_CONFIG.max_frames
            ):
                break
        selected = sorted(frame_members, key=lambda member: _sportsmot_frame_number(member.name) or 0)
        expected = list(range(1, DEFAULT_CONFIG.max_frames + 1))
        if len(selected) != DEFAULT_CONFIG.max_frames or [int(Path(m.name).stem) for m in selected] != expected:
            raise IneligibleCandidateError("SportsMOT source lacks contiguous images 1..120")
        if gt_member is None or info_member is None:
            raise IneligibleCandidateError("missing SportsMOT GT or seqinfo")
        return archive, selected, gt_member, info_member
    except Exception:
        if "archive" in locals():
            archive.close()
        raise


def render_sportsmot(client, candidate: Candidate, cache_dir: Path, work_dir: Path) -> dict[str, Any]:
    archive, frame_members, gt_member, info_member = _sportsmot_source(
        client, candidate, cache_dir
    )
    try:
        gt_file = archive.extractfile(gt_member)
        info_file = archive.extractfile(info_member)
        if gt_file is None or info_file is None:
            raise IneligibleCandidateError("missing SportsMOT GT or seqinfo")
        parser = configparser.ConfigParser()
        parser.read_string(info_file.read().decode("utf-8"))
        sequence = parser["Sequence"]
        if int(sequence["seqLength"]) < DEFAULT_CONFIG.max_frames:
            raise IneligibleCandidateError("SportsMOT seqLength is shorter than 120")
        fps = float(sequence["frameRate"])
        original_width = int(sequence["imWidth"])
        original_height = int(sequence["imHeight"])
        annotations: dict[int, list[dict[str, Any]]] = {}
        for line in gt_file.read().decode("utf-8").splitlines():
            fields = line.split(",")
            if len(fields) < 6:
                continue
            frame_index, track_id = int(fields[0]), fields[1]
            if not 1 <= frame_index <= DEFAULT_CONFIG.max_frames:
                continue
            x, y, width, height = (Decimal(value) for value in fields[2:6])
            annotations.setdefault(frame_index, []).append({
                "track_id": track_id,
                "team_id": "sportsmot",
                "bbox": (x, y, width, height),
                "is_ball": False,
            })
        if any(frame not in annotations for frame in range(1, DEFAULT_CONFIG.max_frames + 1)):
            raise IneligibleCandidateError("SportsMOT GT lacks one or more of frames 1..120")
        input_frames = work_dir / "input_frames"
        input_frames.mkdir()
        for output_index, member in enumerate(frame_members):
            extracted = archive.extractfile(member)
            if extracted is None:
                raise IneligibleCandidateError("unreadable SportsMOT image member")
            with Image.open(extracted) as source_image:
                image = source_image.convert("RGB")
                image.load()
            if image.width != original_width or image.height != original_height:
                raise IneligibleCandidateError("SportsMOT seqinfo geometry disagrees with image")
            height = round(image.height * DEFAULT_CONFIG.width / image.width)
            height -= height % 2
            image.resize((DEFAULT_CONFIG.width, height), Image.Resampling.LANCZOS).save(
                input_frames / f"{output_index:06d}.png"
            )
    finally:
        archive.close()
    canonical_frames = _box_canonical_frames(annotations, original_width, original_height)
    render_spec = render_spec_for_source(candidate.source, candidate.split)
    labels, identity = _canonicalize_tracks(canonical_frames, render_spec)
    target_frames = work_dir / "target_frames"
    annotation_count = _render_box_sequence(
        input_frames, target_frames, annotations, labels, original_width, original_height,
        render_spec,
    )
    input_video = work_dir / "input_video.mp4"
    target_video = work_dir / "target_video.mp4"
    _encode_frames(input_frames, fps, input_video)
    _encode_frames(target_frames, fps, target_video)
    return {
        "input_video": input_video,
        "target_video": target_video,
        "annotation_count": annotation_count,
        "window_start_frame": 1,
        "source_geometry": {"width": original_width, "height": original_height},
        "identity_canonicalization": identity,
        "render_spec": render_spec,
        "prompt": prompt_for_source(candidate.source, candidate.split),
        "source_dataset": "SportsMOT",
        "source_license": "CC BY-NC 4.0",
        "annotation_kind": "motchallenge_player_boxes_and_persistent_tracks",
    }


def render_candidate(client, candidate: Candidate, cache_dir: Path, work_dir: Path) -> dict[str, Any]:
    if candidate.source == "skillcorner":
        return render_skillcorner(client, candidate, cache_dir, work_dir)
    if candidate.source == "soccertrack":
        return render_soccertrack(client, candidate, cache_dir, work_dir)
    if candidate.source == "sportsmot":
        return render_sportsmot(client, candidate, cache_dir, work_dir)
    raise IneligibleCandidateError(f"unsupported source: {candidate.source}")
