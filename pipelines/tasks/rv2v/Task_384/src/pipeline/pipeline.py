"""Deterministic five-part RV2V Task 384 generation and validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import certifi
from PIL import Image, ImageDraw, ImageFont

from core.base import (
    EXPECTED_ROOT_ENTRIES,
    REFERENCE_PATH,
    compute_sample_fingerprint,
    image_metadata,
    resolve_clean_commit,
    validate_metadata,
    validate_sample_directory,
)
from .config import (
    CODEC,
    CONTACT_RESPONSE_PERCENTILE,
    CONTACT_RESPONSE_WINDOW_FRAMES,
    CRF,
    DATASET,
    ENTER_THRESHOLD,
    FPS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    ONSET_CONFIRMATION_FRAMES,
    ONSET_DISPLAY_FRAMES,
    PANEL_HEIGHT,
    PIXEL_FORMAT,
    PRESET,
    PRECONTACT_BASELINE_PERCENTILE,
    PROMPT,
    REFERENCE_HEIGHT,
    REFERENCE_FRAMES,
    REFERENCE_VERSION,
    REFERENCE_WIDTH,
    RELEASE_CONFIRMATION_FRAMES,
    RELEASE_RESPONSE_FRACTION,
    SOURCE_SPLIT,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    TASK222_GATE_B_RUN_ID,
    TASK_ID,
    TASK_NAME,
    TOUCH_AUDIT_HEIGHT,
    TOUCH_AUDIT_WIDTH,
    PIPELINE_VERSION,
)
from .reference_card import render_reference_card



@dataclass(frozen=True)
class SourcePair:
    output_ordinal: int
    source_candidate_ordinal: int
    source_sample_id: str
    split: str
    object_group: str
    record: str
    frame_count: int
    source_uri: str
    vision_sequence_sha256: str
    touch_sequence_sha256: str
    rgb: dict[str, Any]
    touch: dict[str, Any]
    strata: tuple[str, ...]
    selection_reason: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.output_ordinal:09d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe(path: Path) -> dict[str, Any]:
    value = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,codec_tag_string,width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt",
                "-show_entries",
                "format=duration,size",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    if len(value.get("streams", [])) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = value["streams"][0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    return {
        "codec_name": stream["codec_name"],
        "codec_tag_string": stream.get("codec_tag_string"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": int(stream["nb_frames"]),
        "pix_fmt": stream["pix_fmt"],
        "duration": float(value["format"]["duration"]),
        "bytes": int(value["format"]["size"]),
    }


def _decode_fully(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[SourcePair], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    value = json.loads(raw)
    if value.get("schema_version") != "task384-source-pairs/1":
        raise ValueError("source manifest schema is not task384-source-pairs/1")
    rows = value.get("sources")
    if not isinstance(rows, list) or not rows:
        raise ValueError("source manifest has no sources")
    pairs: list[SourcePair] = []
    for index, row in enumerate(rows):
        if row.get("output_ordinal") != index:
            raise ValueError("source manifest output ordinals must be continuous")
        pair = SourcePair(
            output_ordinal=index,
            source_candidate_ordinal=int(row["source_candidate_ordinal"]),
            source_sample_id=row["source_sample_id"],
            split=row["split"],
            object_group=str(row["object_group"]),
            record=row["record"],
            frame_count=int(row["frame_count"]),
            source_uri=row["source_uri"],
            vision_sequence_sha256=row["vision_sequence_sha256"],
            touch_sequence_sha256=row["touch_sequence_sha256"],
            rgb=dict(row["rgb"]),
            touch=dict(row["touch"]),
            strata=tuple(row["strata"]),
            selection_reason=row["selection_reason"],
        )
        if pair.source_candidate_ordinal < 0 or pair.frame_count <= REFERENCE_FRAMES:
            raise ValueError("source ordinal/frame count is invalid")
        for role, media in (("rgb", pair.rgb), ("touch", pair.touch)):
            if not media["url"].startswith("https://"):
                raise ValueError(f"{role} review source must use HTTPS")
            if len(media["sha256"]) != 64 or int(media["bytes"]) <= 0:
                raise ValueError(f"{role} identity is invalid")
            if int(media["num_frames"]) != pair.frame_count or float(media["fps"]) != FPS:
                raise ValueError(f"{role} temporal identity disagrees with source")
        pairs.append(pair)
    ordinals = [item.source_candidate_ordinal for item in pairs]
    if ordinals != sorted(set(ordinals)):
        raise ValueError("source candidate ordinals must be unique and increasing")
    return value, pairs, digest


def _select(
    pairs: list[SourcePair], num_samples: int | None, sample_indexes: list[int] | None
) -> list[SourcePair]:
    if num_samples is not None and sample_indexes:
        raise ValueError("use either num_samples or sample_indexes")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        return pairs[:num_samples]
    if sample_indexes:
        if len(sample_indexes) != len(set(sample_indexes)):
            raise ValueError("sample indexes must be unique")
        if min(sample_indexes) < 0 or max(sample_indexes) >= len(pairs):
            raise ValueError("sample index is out of range")
        return [pairs[index] for index in sample_indexes]
    return pairs


def _verified_download(media: dict[str, Any], cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    final = cache / f"{media['sha256']}.mp4"
    if final.exists():
        if final.stat().st_size == int(media["bytes"]) and sha256_file(final) == media["sha256"]:
            return final
        raise ValueError(f"cached source identity mismatch: {final}")
    handle, temporary_name = tempfile.mkstemp(prefix=".download.", dir=cache)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        tls_context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(
            media["url"], timeout=120, context=tls_context
        ) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if temporary.stat().st_size != int(media["bytes"]):
            raise ValueError("downloaded source byte count mismatch")
        if sha256_file(temporary) != media["sha256"]:
            raise ValueError("downloaded source SHA-256 mismatch")
        os.replace(temporary, final)
    finally:
        temporary.unlink(missing_ok=True)
    return final


def _decode_touch(path: Path, expected_frames: int) -> np.ndarray:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"scale={TOUCH_AUDIT_WIDTH}:{TOUCH_AUDIT_HEIGHT}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(command)
    frame_bytes = TOUCH_AUDIT_WIDTH * TOUCH_AUDIT_HEIGHT * 3
    if len(raw) % frame_bytes:
        raise ValueError("GelSight decode returned a partial frame")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(
        -1, TOUCH_AUDIT_HEIGHT, TOUCH_AUDIT_WIDTH, 3
    )
    if len(frames) != expected_frames:
        raise ValueError("GelSight frame count disagrees with source manifest")
    return frames


def _first_stable_run(mask: np.ndarray, length: int, start: int = 0) -> int | None:
    run = 0
    for index in range(start, len(mask)):
        run = run + 1 if bool(mask[index]) else 0
        if run >= length:
            return index - length + 1
    return None


def _detect_contact_from_residuals(
    raw_residual: np.ndarray, centered_residual: np.ndarray
) -> dict[str, Any]:
    if raw_residual.shape != centered_residual.shape or raw_residual.ndim != 1:
        raise ValueError("raw and centered residual arrays must be aligned one-dimensional data")
    onset = _first_stable_run(
        raw_residual >= ENTER_THRESHOLD, ONSET_CONFIRMATION_FRAMES
    )
    if onset is None:
        raise ValueError("no stable contact onset satisfies the detector")
    if onset < REFERENCE_FRAMES:
        raise ValueError("stable contact overlaps the no-contact reference window")
    precontact = centered_residual[REFERENCE_FRAMES:onset]
    if not len(precontact):
        precontact = centered_residual[:onset]
    precontact_baseline = float(
        np.percentile(precontact, PRECONTACT_BASELINE_PERCENTILE)
    )
    response_end = min(len(centered_residual), onset + CONTACT_RESPONSE_WINDOW_FRAMES)
    contact_response_residual = float(
        np.percentile(
            centered_residual[onset:response_end], CONTACT_RESPONSE_PERCENTILE
        )
    )
    if contact_response_residual <= precontact_baseline:
        raise ValueError("centered contact response does not exceed the pre-contact baseline")
    release_threshold = precontact_baseline + RELEASE_RESPONSE_FRACTION * (
        contact_response_residual - precontact_baseline
    )
    release = _first_stable_run(
        centered_residual <= release_threshold,
        RELEASE_CONFIRMATION_FRAMES,
        start=onset + ONSET_CONFIRMATION_FRAMES,
    )
    return {
        "reference_start_frame": 0,
        "reference_end_frame_inclusive": REFERENCE_FRAMES - 1,
        "touch_decode_width": TOUCH_AUDIT_WIDTH,
        "touch_decode_height": TOUCH_AUDIT_HEIGHT,
        "onset_residual_definition": (
            "mean(abs(frame-median(reference_window)))/255 over RGB pixels"
        ),
        "release_residual_definition": (
            "mean(abs((frame-reference)-spatial_channel_median(frame-reference)))/255 "
            "over RGB pixels"
        ),
        "release_photometric_centering": (
            "subtract each frame's spatial median independently per RGB channel"
        ),
        "enter_threshold": ENTER_THRESHOLD,
        "onset_confirmation_frames": ONSET_CONFIRMATION_FRAMES,
        "release_confirmation_frames": RELEASE_CONFIRMATION_FRAMES,
        "precontact_baseline_percentile": PRECONTACT_BASELINE_PERCENTILE,
        "centered_precontact_baseline_residual": precontact_baseline,
        "contact_response_percentile": CONTACT_RESPONSE_PERCENTILE,
        "contact_response_window_frames": CONTACT_RESPONSE_WINDOW_FRAMES,
        "release_response_fraction": RELEASE_RESPONSE_FRACTION,
        "centered_contact_response_residual": contact_response_residual,
        "centered_release_threshold": release_threshold,
        "stable_contact_onset_frame": int(onset),
        "stable_contact_onset_seconds": onset / FPS,
        "stable_contact_release_frame": None if release is None else int(release),
        "stable_contact_release_seconds": None if release is None else release / FPS,
        "maximum_onset_residual": float(raw_residual.max()),
        "maximum_centered_release_residual": float(centered_residual.max()),
        "reference_window_maximum_onset_residual": float(
            raw_residual[:REFERENCE_FRAMES].max()
        ),
        "reference_window_maximum_centered_release_residual": float(
            centered_residual[:REFERENCE_FRAMES].max()
        ),
    }


def detect_contact(touch_path: Path, expected_frames: int) -> dict[str, Any]:
    frames = _decode_touch(touch_path, expected_frames)
    reference = np.median(frames[:REFERENCE_FRAMES].astype(np.float32), axis=0)
    difference = frames.astype(np.float32) - reference
    raw_residual = np.abs(difference).mean(axis=(1, 2, 3)) / 255.0
    spatial_channel_median = np.median(difference, axis=(1, 2), keepdims=True)
    centered_residual = (
        np.abs(difference - spatial_channel_median).mean(axis=(1, 2, 3)) / 255.0
    )
    return _detect_contact_from_residuals(raw_residual, centered_residual)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _state(
    frame_index: int, onset: int, release: int | None
) -> tuple[str, tuple[int, int, int]]:
    if frame_index < onset:
        return "PRE-CONTACT", (103, 120, 138)
    if frame_index < onset + ONSET_DISPLAY_FRAMES:
        return "CONTACT ONSET", (255, 181, 46)
    if release is not None and frame_index >= release:
        return "POST-CONTACT", (125, 146, 255)
    return "IN CONTACT", (36, 194, 119)


def _panel(
    frame_index: int, total_frames: int, onset: int, release: int | None
) -> Image.Image:
    colors = {
        "background": (5, 11, 18),
        "pre": (103, 120, 138),
        "onset": (255, 181, 46),
        "contact": (36, 194, 119),
        "post": (125, 146, 255),
        "white": (235, 243, 250),
        "muted": (163, 180, 194),
        "line": (38, 58, 75),
        "marker": (255, 91, 91),
    }
    image = Image.new("RGB", (INPUT_WIDTH, PANEL_HEIGHT), colors["background"])
    draw = ImageDraw.Draw(image)
    state, state_color = _state(frame_index, onset, release)
    draw.text((24, 4), state, font=_font(30), fill=state_color)
    draw.text(
        (302, 5),
        f"FIRST STABLE CONTACT  frame {onset}  t={onset / FPS:.2f}s",
        font=_font(15),
        fill=colors["white"],
    )
    draw.text(
        (302, 25),
        (
            "NO STABLE RELEASE IN CLIP"
            if release is None
            else f"STABLE RELEASE  frame {release}  t={release / FPS:.2f}s"
        ),
        font=_font(13),
        fill=colors["muted"],
    )
    draw.text(
        (24, 36),
        f"frame {frame_index}/{total_frames - 1}  t={frame_index / FPS:.2f}s",
        font=_font(11),
        fill=colors["muted"],
    )
    chips = [
        ("PRE-CONTACT", (24, 50, 184, 86), colors["pre"]),
        ("CONTACT ONSET", (196, 50, 391, 86), colors["onset"]),
        ("IN CONTACT", (403, 50, 556, 86), colors["contact"]),
        ("POST-CONTACT", (568, 50, 744, 86), colors["post"]),
    ]
    for label, box, color in chips:
        active = label == state
        draw.rounded_rectangle(
            box,
            radius=8,
            fill=color if active else (10, 20, 30),
            outline=color,
            width=2,
        )
        font = _font(19)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_x = box[0] + (box[2] - box[0] - (bbox[2] - bbox[0])) / 2
        text_y = box[1] + (box[3] - box[1] - (bbox[3] - bbox[1])) / 2 - bbox[1]
        draw.text(
            (text_x, text_y),
            label,
            font=font,
            fill=colors["background"] if active else color,
        )
    x0, x1, y0, y1 = 24, 744, 108, 136

    def xpos(index: int) -> int:
        return round(x0 + (x1 - x0) * index / max(1, total_frames - 1))

    onset_end = min(total_frames - 1, onset + ONSET_DISPLAY_FRAMES - 1)
    onset_x = xpos(onset)
    onset_end_x = xpos(onset_end)
    release_x = None if release is None else xpos(release)
    draw.rounded_rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), radius=5, fill=colors["line"])
    if onset_x > x0:
        draw.rectangle((x0, y0, onset_x - 1, y1), fill=colors["pre"])
    draw.rectangle((onset_x, y0, max(onset_x + 2, onset_end_x), y1), fill=colors["onset"])
    contact_end_x = x1 if release_x is None else max(onset_end_x, release_x - 1)
    if onset_end_x < contact_end_x:
        draw.rectangle((onset_end_x + 1, y0, contact_end_x, y1), fill=colors["contact"])
    if release_x is not None:
        draw.rectangle((release_x, y0, x1, y1), fill=colors["post"])
    draw.line((onset_x, 94, onset_x, 151), fill=colors["marker"], width=4)
    draw.polygon([(onset_x, 94), (onset_x - 7, 87), (onset_x + 7, 87)], fill=colors["marker"])
    if release_x is not None:
        draw.line((release_x, 94, release_x, 151), fill=colors["post"], width=4)
        draw.polygon(
            [(release_x, 94), (release_x - 7, 87), (release_x + 7, 87)],
            fill=colors["post"],
        )
    current_x = xpos(frame_index)
    draw.line((current_x, y0 - 7, current_x, y1 + 7), fill=colors["white"], width=3)
    draw.ellipse((current_x - 5, y0 + 9, current_x + 5, y0 + 19), fill=colors["white"])
    draw.text((x0, 139), "0.00s", font=_font(13), fill=colors["muted"])
    onset_label = f"{onset / FPS:.2f}s"
    draw.text((max(x0, min(x1 - 44, onset_x - 20)), 139), onset_label, font=_font(13), fill=colors["marker"])
    if release_x is not None:
        release_label = f"R {release / FPS:.2f}s"
        draw.text(
            (max(x0, min(x1 - 58, release_x - 22)), 139),
            release_label,
            font=_font(13),
            fill=colors["post"],
        )
    end_label = f"{total_frames / FPS:.2f}s"
    end_width = draw.textlength(end_label, font=_font(13))
    draw.text((x1 - end_width, 139), end_label, font=_font(13), fill=colors["muted"])
    return image


def _write(handle: BinaryIO | None, value: bytes) -> None:
    if handle is None:
        raise RuntimeError("ffmpeg panel stdin is unavailable")
    handle.write(value)


def _render_target(
    rgb_path: Path,
    target_path: Path,
    total_frames: int,
    onset: int,
    release: int | None,
) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(rgb_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{INPUT_WIDTH}x{PANEL_HEIGHT}",
        "-r",
        f"{FPS:.8f}",
        "-i",
        "pipe:0",
        "-filter_complex",
        "[0:v]setpts=PTS-STARTPTS[rgb];[1:v]setpts=PTS-STARTPTS[panel];[rgb][panel]vstack=inputs=2[out]",
        "-map",
        "[out]",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        CODEC,
        "-preset",
        PRESET,
        "-crf",
        str(CRF),
        "-pix_fmt",
        PIXEL_FORMAT,
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        "-frames:v",
        str(total_frames),
        str(target_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame_index in range(total_frames):
            _write(
                process.stdin,
                _panel(frame_index, total_frames, onset, release).tobytes(),
            )
        if process.stdin is not None:
            process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if return_code:
            raise RuntimeError(stderr.decode("utf-8", errors="replace"))
    except BaseException:
        process.kill()
        process.wait()
        raise


def _validate_media_pair(input_path: Path, target_path: Path, expected_frames: int) -> dict[str, Any]:
    input_probe = _probe(input_path)
    target_probe = _probe(target_path)
    if (input_probe["width"], input_probe["height"]) != (INPUT_WIDTH, INPUT_HEIGHT):
        raise ValueError("Input geometry differs from the complete VisGel RGB source")
    if (target_probe["width"], target_probe["height"]) != (TARGET_WIDTH, TARGET_HEIGHT):
        raise ValueError("Target does not use the frozen non-obscuring panel geometry")
    if input_probe["num_frames"] != expected_frames or target_probe["num_frames"] != expected_frames:
        raise ValueError("Input/Target frame count does not preserve the complete sequence")
    if abs(input_probe["fps"] - FPS) > 1e-8 or abs(target_probe["fps"] - FPS) > 1e-8:
        raise ValueError("Input/Target FPS differs from the frozen 20 FPS encoding")
    if abs(input_probe["duration"] - target_probe["duration"]) > 0.001:
        raise ValueError("Input/Target durations disagree")
    if target_probe["codec_name"] != "h264" or target_probe["pix_fmt"] != PIXEL_FORMAT:
        raise ValueError("Target is not browser-compatible H.264 yuv420p")
    _decode_fully(input_path)
    _decode_fully(target_path)
    return {"input": input_probe, "target": target_probe}


def _metadata(
    pair: SourcePair,
    commit: str,
    media: dict[str, Any],
    detector: dict[str, Any],
    reference_path: Path,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": pair.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": pair.source_sample_id,
            "uri": pair.source_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": media["input"]["width"],
                "height": media["input"]["height"],
                "fps": media["input"]["fps"],
                "num_frames": media["input"]["num_frames"],
            },
            "target": {
                "file": "target_video.mp4",
                "width": media["target"]["width"],
                "height": media["target"]["height"],
                "fps": media["target"]["fps"],
                "num_frames": media["target"]["num_frames"],
            },
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": REFERENCE_PATH,
                    "mime_type": "image/png",
                    "bytes": reference_path.stat().st_size,
                    "sha256": sha256_file(reference_path),
                    "properties": image_metadata(reference_path),
                }
            ],
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "source_candidate_ordinal": pair.source_candidate_ordinal,
            "visgel_pair": {
                "split": pair.split,
                "object_group": pair.object_group,
                "record": pair.record,
                "frame_count": pair.frame_count,
                "vision_sequence_sha256": pair.vision_sequence_sha256,
                "touch_sequence_sha256": pair.touch_sequence_sha256,
                "task222_gate_b_run_id": TASK222_GATE_B_RUN_ID,
                "rgb_review_mp4_sha256": pair.rgb["sha256"],
                "touch_review_mp4_sha256": pair.touch["sha256"],
            },
            "offline_contact_detection": detector,
            "reference_version": REFERENCE_VERSION,
            "reference_controls": [
                "annotation_layout",
                "phase_color_palette",
                "phase_label_typography",
                "progress_bar_visual_style",
            ],
            "reference_does_not_control": [
                "source_video_identity",
                "contact_onset_frame",
                "contact_onset_seconds",
                "contact_release_frame",
                "contact_release_seconds",
                "phase_segment_lengths",
                "current_frame_cursor_position",
            ],
            "reference_contains_query_rgb": False,
            "reference_contains_query_answer": False,
            "reference_placeholder_positions_are_labels": False,
            "visualization": {
                "panel_position": "below-original-rgb",
                "panel_height": PANEL_HEIGHT,
                "original_rgb_region": [0, 0, INPUT_WIDTH, INPUT_HEIGHT],
                "phases": [
                    "PRE-CONTACT",
                    "CONTACT ONSET",
                    "IN CONTACT",
                    "POST-CONTACT",
                ],
                "contact_onset_display_frames": ONSET_DISPLAY_FRAMES,
                "in_contact_semantics": (
                    "active stable contact after the onset display and before stable release"
                ),
                "post_contact_semantics": (
                    "stable release detected; used only when a release exists in the clip"
                ),
                "gelsight_in_model_input": False,
            },
        },
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(value, sample_id=pair.sample_id, expected_commit=commit)
    return value


def validate_packet(sample_dir: Path, pair: SourcePair, expected_commit: str) -> dict[str, Any]:
    if not sample_dir.is_dir() or {item.name for item in sample_dir.iterdir()} != EXPECTED_ROOT_ENTRIES:
        raise ValueError(f"sample does not contain the canonical five-part RV2V unit: {sample_dir}")
    validate_sample_directory(sample_dir, expected_commit=expected_commit)
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
        raise ValueError("Prompt bytes differ from the frozen Task contract")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=pair.sample_id, expected_commit=expected_commit)
    if metadata["source"]["sample_id"] != pair.source_sample_id:
        raise ValueError("Metadata/source pair identity mismatch")
    assets = metadata["reference"]["assets"]
    if len(assets) != 1 or assets[0]["path"] != REFERENCE_PATH:
        raise ValueError("Task 384 requires exactly one canonical UI Reference")
    reference_path = sample_dir / REFERENCE_PATH
    if assets[0]["mime_type"] != "image/png" or assets[0]["properties"] != image_metadata(reference_path):
        raise ValueError("Reference type or geometry differs from Metadata")
    if image_metadata(reference_path) != {
        "width": REFERENCE_WIDTH,
        "height": REFERENCE_HEIGHT,
    }:
        raise ValueError("Reference geometry differs from the frozen layout")
    with tempfile.TemporaryDirectory(prefix="task384-reference-check-") as name:
        expected_reference = Path(name) / "annotation_layout.png"
        render_reference_card(expected_reference)
        if sha256_file(expected_reference) != sha256_file(reference_path):
            raise ValueError("Reference bytes differ from the deterministic answer-free card")
    optional = metadata["optional"]
    if optional.get("reference_contains_query_rgb") is not False:
        raise ValueError("Reference must not contain query RGB")
    if optional.get("reference_contains_query_answer") is not False:
        raise ValueError("Reference must be answer-free")
    if optional.get("reference_placeholder_positions_are_labels") is not False:
        raise ValueError("Reference placeholder positions must not be labels")
    detector = metadata["optional"]["offline_contact_detection"]
    media = _validate_media_pair(
        sample_dir / "input_video.mp4", sample_dir / "target_video.mp4", pair.frame_count
    )
    for role in ("input", "target"):
        expected = {key: media[role][key] for key in ("width", "height", "fps", "num_frames")}
        observed = {key: metadata["media"][role][key] for key in expected}
        if observed != expected:
            raise ValueError(f"Metadata media.{role} disagrees with the file")
    reference_sha256 = sha256_file(reference_path)
    if reference_sha256 in {
        sha256_file(sample_dir / "input_video.mp4"),
        sha256_file(sample_dir / "target_video.mp4"),
    }:
        raise ValueError("Reference must be distinct from Input and Target")
    return {
        "sample_id": pair.sample_id,
        "status": "verified-existing",
        "source_candidate_ordinal": pair.source_candidate_ordinal,
        "onset_frame": detector["stable_contact_onset_frame"],
        "onset_seconds": detector["stable_contact_onset_seconds"],
        "release_frame": detector["stable_contact_release_frame"],
        "release_seconds": detector["stable_contact_release_seconds"],
        "reference_sha256": reference_sha256,
    }


def _generate_one(pair: SourcePair, commit: str, source_cache: Path, output_root: Path) -> dict[str, Any]:
    final_dir = output_root / pair.sample_id
    if final_dir.exists():
        return validate_packet(final_dir, pair, commit)
    rgb_path = _verified_download(pair.rgb, source_cache)
    touch_path = _verified_download(pair.touch, source_cache)
    rgb_probe = _probe(rgb_path)
    touch_probe = _probe(touch_path)
    for role, probe in (("RGB", rgb_probe), ("GelSight", touch_probe)):
        if probe["num_frames"] != pair.frame_count or abs(probe["fps"] - FPS) > 1e-8:
            raise ValueError(f"{role} source media disagrees with the manifest")
    detector = detect_contact(touch_path, pair.frame_count)
    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{pair.sample_id}.", dir=output_root)
    )
    temporary = temporary_parent / pair.sample_id
    temporary.mkdir()
    try:
        shutil.copyfile(rgb_path, temporary / "input_video.mp4")
        _render_target(
            temporary / "input_video.mp4",
            temporary / "target_video.mp4",
            pair.frame_count,
            detector["stable_contact_onset_frame"],
            detector["stable_contact_release_frame"],
        )
        reference_path = temporary / REFERENCE_PATH
        render_reference_card(reference_path)
        (temporary / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        media = _validate_media_pair(
            temporary / "input_video.mp4", temporary / "target_video.mp4", pair.frame_count
        )
        metadata = _metadata(pair, commit, media, detector, reference_path)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        validate_packet(temporary, pair, commit)
        os.replace(temporary, final_dir)
        temporary_parent.rmdir()
    except BaseException:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return {
        "sample_id": pair.sample_id,
        "status": "generated",
        "source_candidate_ordinal": pair.source_candidate_ordinal,
        "onset_frame": detector["stable_contact_onset_frame"],
        "onset_seconds": detector["stable_contact_onset_seconds"],
        "release_frame": detector["stable_contact_release_frame"],
        "release_seconds": detector["stable_contact_release_seconds"],
        "reference_sha256": sha256_file(final_dir / REFERENCE_PATH),
    }


def generate(
    *,
    repository_root: Path,
    source_manifest: Path,
    source_cache: Path,
    output_root: Path,
    num_samples: int | None,
    sample_indexes: list[int] | None,
    formal: bool,
    supplied_commit: str | None,
) -> dict[str, Any]:
    manifest, pairs, manifest_sha256 = _load_manifest(source_manifest)
    selected = _select(pairs, num_samples, sample_indexes)
    if formal:
        commit = resolve_clean_commit(repository_root)
        if supplied_commit and supplied_commit != commit:
            raise ValueError("--pipeline-commit differs from clean HEAD")
    else:
        if not supplied_commit:
            raise ValueError("--allow-dirty requires --pipeline-commit")
        commit = supplied_commit
    results = [
        _generate_one(pair, commit, source_cache, output_root) for pair in selected
    ]
    return {
        "schema_version": "task384-generation-audit/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": commit,
        "formal": formal,
        "source_inventory": manifest["identity"],
        "source_manifest_sha256": manifest_sha256,
        "selected_count": len(selected),
        "generated_count": sum(item["status"] == "generated" for item in results),
        "verified_existing_count": sum(
            item["status"] == "verified-existing" for item in results
        ),
        "results": results,
        "status": "PASS",
    }
