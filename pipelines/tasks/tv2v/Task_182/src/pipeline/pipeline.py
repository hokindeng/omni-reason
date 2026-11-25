"""Deterministic MOSEv2 RGB-to-single-object-overlay V2V conversion."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from core.base import TaskSample, validate_sample, write_sample
from PIL import Image, ImageFilter

from .config import (
    INGEST_COMPLETE_SHA256,
    MARKER_ALPHA,
    MARKER_OUTLINE_RADIUS,
    MARKER_RGB,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PRESENTATION_FPS,
    PROMPT,
    RAW_ROOT,
    SOURCE_DATASET,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from .source import (
    Candidate,
    load_candidates,
    load_candidates_from_inventory,
    sha256_file,
)

FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def _mask_path(candidate: Candidate, frame_name: str) -> Path:
    return candidate.mask_dir / Path(frame_name).with_suffix(".png").name


def _load_frame(candidate: Candidate, frame_name: str) -> tuple[np.ndarray, np.ndarray]:
    rgb_path = candidate.rgb_dir / frame_name
    mask_path = _mask_path(candidate, frame_name)
    if not rgb_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"missing aligned RGB/mask frame: {rgb_path} / {mask_path}")
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
    indexed = np.asarray(Image.open(mask_path))
    expected_shape = (candidate.native_height, candidate.native_width)
    if rgb.shape != (*expected_shape, 3) or indexed.shape != expected_shape:
        raise ValueError(f"source frame geometry mismatch: {candidate.video_id}/{frame_name}")
    return rgb, indexed


def _encoded_geometry(candidate: Candidate) -> tuple[int, int]:
    width = candidate.native_width + candidate.native_width % 2
    height = candidate.native_height + candidate.native_height % 2
    return width, height


def _pad_rgb(value: np.ndarray, width: int, height: int) -> np.ndarray:
    output = np.zeros((height, width, 3), dtype=np.uint8)
    output[: value.shape[0], : value.shape[1]] = value
    return output


def _pad_mask(value: np.ndarray, width: int, height: int) -> np.ndarray:
    output = np.zeros((height, width), dtype=bool)
    output[: value.shape[0], : value.shape[1]] = value
    return output


def _dilated(mask: np.ndarray) -> np.ndarray:
    size = MARKER_OUTLINE_RADIUS * 2 + 1
    return np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))
    ) > 0


def _marked_frame(source: np.ndarray, selected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    marker = np.asarray(MARKER_RGB, dtype=np.float64)
    result = source.copy()
    blended = np.rint(
        source[selected].astype(np.float64) * (1.0 - MARKER_ALPHA)
        + marker * MARKER_ALPHA
    ).clip(0, 255).astype(np.uint8)
    result[selected] = blended
    dilated = _dilated(selected)
    eroded = np.asarray(
        Image.fromarray(selected.astype(np.uint8) * 255).filter(
            ImageFilter.MinFilter(MARKER_OUTLINE_RADIUS * 2 + 1)
        )
    ) > 0
    outline = dilated & ~eroded
    result[outline] = np.asarray(MARKER_RGB, dtype=np.uint8)
    return result, dilated


def _analyze_candidate(candidate: Candidate) -> dict[str, Any]:
    visible_pixels: list[int] = []
    labels_seen: set[int] = set()
    for frame_name in candidate.frame_names:
        _, indexed = _load_frame(candidate, frame_name)
        labels_seen.update(int(value) for value in np.unique(indexed) if int(value) != 0)
        visible_pixels.append(int(np.count_nonzero(indexed == candidate.object_id)))
    if visible_pixels[0] <= 0:
        raise ValueError("selected object is absent from the first frame")
    positive = [value for value in visible_pixels if value > 0]
    if candidate.object_id not in labels_seen or not positive:
        raise ValueError("selected object has no visible target mask")
    if (
        len(positive) != candidate.window_visible_frames
        or visible_pixels[0] != candidate.marker_pixels
        or visible_pixels[0] < 1
    ):
        raise ValueError("candidate no longer satisfies the frozen near-81 eligibility rule")
    width, height = _encoded_geometry(candidate)
    return {
        "candidate_ordinal": candidate.ordinal,
        "source_object_ordinal": candidate.source_object_ordinal,
        "video_id": candidate.video_id,
        "selected_object_id": candidate.object_id,
        "track_segment_index": candidate.track_segment_index,
        "track_segment_count": candidate.track_segment_count,
        "source_frame_count": candidate.source_frame_count,
        "source_frame_names_sha256": candidate.source_frame_names_sha256,
        "window_start": candidate.window_start,
        "window_end_exclusive": candidate.window_start + len(candidate.frame_names),
        "nominal_window_start": candidate.nominal_window_start,
        "boundary_displacement": candidate.boundary_displacement,
        "frame_count": len(candidate.frame_names),
        "frame_names_sha256": candidate.frame_names_sha256,
        "native_width": candidate.native_width,
        "native_height": candidate.native_height,
        "encoded_width": width,
        "encoded_height": height,
        "right_padding_pixels": width - candidate.native_width,
        "bottom_padding_pixels": height - candidate.native_height,
        "first_frame_pixels": visible_pixels[0],
        "visible_frames": len(positive),
        "min_visible_pixels": min(positive),
        "median_visible_pixels": int(np.median(np.asarray(positive))),
        "max_visible_pixels": max(positive),
    }


def _encode_frames(frame_dir: Path, output: Path, *, lossless: bool) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(PRESENTATION_FPS), "-i", str(frame_dir / "%06d.png"),
        "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "0" if lossless else "10", "-pix_fmt", "yuv420p",
        "-threads", "1", "-g", str(PRESENTATION_FPS * 2),
        "-keyint_min", str(PRESENTATION_FPS * 2), "-sc_threshold", "0",
        "-map_metadata", "-1", "-movflags", "+faststart",
        "-video_track_timescale", "90000", str(output),
    ]
    subprocess.run(command, check=True)


def _render_candidate(
    candidate: Candidate, input_video: Path, target_video: Path
) -> dict[str, Any]:
    width, height = _encoded_geometry(candidate)
    with tempfile.TemporaryDirectory(prefix="task182-frames-") as temp_name:
        temp = Path(temp_name)
        input_frames = temp / "input"
        target_frames = temp / "target"
        input_frames.mkdir()
        target_frames.mkdir()
        for index, frame_name in enumerate(candidate.frame_names):
            source, indexed = _load_frame(candidate, frame_name)
            selected = indexed == candidate.object_id
            if index == 0:
                input_frame, _ = _marked_frame(source, selected)
            else:
                input_frame = source
            target, _ = _marked_frame(source, selected)
            Image.fromarray(_pad_rgb(input_frame, width, height)).save(
                input_frames / f"{index:06d}.png"
            )
            Image.fromarray(_pad_rgb(target, width, height)).save(
                target_frames / f"{index:06d}.png"
            )
        _encode_frames(input_frames, input_video, lossless=False)
        _encode_frames(target_frames, target_video, lossless=False)
    return _analyze_candidate(candidate)


def _stream_types(path: Path) -> list[str]:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                "-of", "json", str(path),
            ],
            text=True,
        )
    )
    return [str(item.get("codec_type")) for item in payload.get("streams", [])]


def _decoded_rgb_frames(path: Path, width: int, height: int) -> Iterator[np.ndarray]:
    process = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    frame_bytes = width * height * 3
    try:
        while True:
            payload = process.stdout.read(frame_bytes)
            if not payload:
                break
            if len(payload) != frame_bytes:
                raise ValueError(f"truncated decoded frame: {path}")
            yield np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
        return_code = process.wait()
        if return_code != 0:
            assert process.stderr is not None
            raise ValueError(process.stderr.read().decode("utf-8", errors="replace"))
    finally:
        if process.poll() is None:
            process.kill()


def _psnr(observed: np.ndarray, expected: np.ndarray) -> float:
    difference = observed.astype(np.float64) - expected.astype(np.float64)
    mse = float(np.mean(difference * difference))
    return math.inf if mse == 0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _expected_optional(candidate: Candidate, analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_revision": SOURCE_REVISION,
        "candidate_ordinal": candidate.ordinal,
        "source_object_ordinal": candidate.source_object_ordinal,
        "video_id": candidate.video_id,
        "selected_object_id": candidate.object_id,
        "track_segment_index": candidate.track_segment_index,
        "track_segment_count": candidate.track_segment_count,
        "source_frame_count": candidate.source_frame_count,
        "source_frame_names_sha256": candidate.source_frame_names_sha256,
        "window_start": candidate.window_start,
        "window_end_exclusive": candidate.window_start + len(candidate.frame_names),
        "nominal_window_start": candidate.nominal_window_start,
        "boundary_displacement": candidate.boundary_displacement,
        "window_frame_names_sha256": candidate.frame_names_sha256,
        "native_geometry": {
            "width": candidate.native_width,
            "height": candidate.native_height,
        },
        "encoded_geometry": {
            "width": analysis["encoded_width"],
            "height": analysis["encoded_height"],
            "right_padding_pixels": analysis["right_padding_pixels"],
            "bottom_padding_pixels": analysis["bottom_padding_pixels"],
        },
        "frame_count": len(candidate.frame_names),
        "first_frame_pixels": analysis["first_frame_pixels"],
        "visible_frames": analysis["visible_frames"],
        "min_visible_pixels": analysis["min_visible_pixels"],
        "median_visible_pixels": analysis["median_visible_pixels"],
        "max_visible_pixels": analysis["max_visible_pixels"],
    }


def validate_task_sample(
    directory: Path,
    candidate: Candidate,
    expected_commit: str,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    analysis = analysis or _analyze_candidate(candidate)
    metadata, probes = validate_sample(directory, expected_commit)
    expected_id = _sample_id(candidate.ordinal)
    if directory.name != expected_id or metadata["sample_id"] != expected_id:
        raise ValueError("sample ID does not match the deterministic candidate ordinal")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("Prompt bytes differ from the frozen task Prompt")
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("Task identity mismatch")
    if metadata["source"] != {
        "dataset": SOURCE_DATASET,
        "split": "train",
        "sample_id": (
            f"{candidate.video_id}:{candidate.object_id}:"
            f"frames-{candidate.window_start:05d}-"
            f"{candidate.window_start + len(candidate.frame_names) - 1:05d}"
        ),
        "uri": f"{RAW_ROOT}/source_snapshot/",
    }:
        raise ValueError("source identity mismatch")
    if metadata["optional"] != _expected_optional(candidate, analysis):
        raise ValueError("sample-varying Metadata facts differ from the source")
    width, height = _encoded_geometry(candidate)
    for role in ("input", "target"):
        probe = probes[role]
        if (
            probe["width"] != width
            or probe["height"] != height
            or probe["num_frames"] != len(candidate.frame_names)
            or abs(probe["fps"] - PRESENTATION_FPS) > 1e-9
            or probe["codec"] != "h264"
            or probe["pixel_format"] != "yuv420p"
        ):
            raise ValueError(f"{role} media contract mismatch")
        if _stream_types(directory / f"{role}_video.mp4") != ["video"]:
            raise ValueError(f"{role} must contain exactly one video stream and no audio")

    target_frames = _decoded_rgb_frames(directory / "target_video.mp4", width, height)
    target_psnr_min = math.inf
    target_overlay_band_mean_abs_error_max = 0.0
    target_outside_band_source_delta_max = 0.0
    target_absent_source_delta_max = 0.0
    target_visible_overlay_frames = 0
    target_first_frame: np.ndarray | None = None
    decoded_target_count = 0
    for frame_name, observed in zip(candidate.frame_names, target_frames, strict=True):
        if decoded_target_count == 0:
            target_first_frame = observed.copy()
        source, indexed = _load_frame(candidate, frame_name)
        selected = indexed == candidate.object_id
        expected_native, marker_band = _marked_frame(source, selected)
        expected = _pad_rgb(expected_native, width, height)
        padded_source = _pad_rgb(source, width, height)
        band_padded = _pad_mask(marker_band, width, height)
        target_psnr_min = min(target_psnr_min, _psnr(observed, expected))
        if np.any(selected):
            target_visible_overlay_frames += 1
            target_overlay_band_mean_abs_error_max = max(
                target_overlay_band_mean_abs_error_max,
                float(
                    np.mean(
                        np.abs(
                            observed[band_padded].astype(np.int16)
                            - expected[band_padded].astype(np.int16)
                        )
                    )
                ),
            )
            if np.any(~band_padded):
                target_outside_band_source_delta_max = max(
                    target_outside_band_source_delta_max,
                    float(
                        np.mean(
                            np.abs(
                                observed[~band_padded].astype(np.int16)
                                - padded_source[~band_padded].astype(np.int16)
                            )
                        )
                    ),
                )
        else:
            target_absent_source_delta_max = max(
                target_absent_source_delta_max,
                float(
                    np.mean(
                        np.abs(
                            observed.astype(np.int16)
                            - padded_source.astype(np.int16)
                        )
                    )
                ),
            )
        decoded_target_count += 1
    if decoded_target_count != len(candidate.frame_names):
        raise ValueError("Target decoded frame count mismatch")
    if target_visible_overlay_frames != analysis["visible_frames"]:
        raise ValueError("Target visible-overlay frame count mismatch")
    if (
        target_overlay_band_mean_abs_error_max > 24.0
        or target_outside_band_source_delta_max > 10.0
        or target_absent_source_delta_max > 10.0
    ):
        raise ValueError(
            "Target does not preserve the aligned RGB overlay contract: "
            f"psnr_min={target_psnr_min}, "
            f"overlay_band_error_max={target_overlay_band_mean_abs_error_max}, "
            f"outside_band_source_delta_max={target_outside_band_source_delta_max}, "
            f"absent_source_delta_max={target_absent_source_delta_max}"
        )

    input_frames = _decoded_rgb_frames(directory / "input_video.mp4", width, height)
    psnr_min = math.inf
    first_inside_delta = 0.0
    first_outside_delta = 0.0
    first_input_target_overlay_delta = 0.0
    later_source_delta_max = 0.0
    decoded_input_count = 0
    for index, (frame_name, observed) in enumerate(
        zip(candidate.frame_names, input_frames, strict=True)
    ):
        source, indexed = _load_frame(candidate, frame_name)
        selected = indexed == candidate.object_id
        padded_source = _pad_rgb(source, width, height)
        if index == 0:
            assert target_first_frame is not None
            first_input_target_overlay_delta = float(
                np.mean(
                    np.abs(
                        observed.astype(np.int16)
                        - target_first_frame.astype(np.int16)
                    )
                )
            )
            marked, marker_band = _marked_frame(source, selected)
            expected = _pad_rgb(marked, width, height)
            selected_padded = _pad_mask(selected, width, height)
            band_padded = _pad_mask(marker_band, width, height)
            first_inside_delta = float(
                np.mean(
                    np.abs(
                        observed[selected_padded].astype(np.int16)
                        - padded_source[selected_padded].astype(np.int16)
                    )
                )
            )
            if np.any(~band_padded):
                first_outside_delta = float(
                    np.mean(
                        np.abs(
                            observed[~band_padded].astype(np.int16)
                            - padded_source[~band_padded].astype(np.int16)
                        )
                    )
                )
        else:
            expected = padded_source
            source_delta = float(
                np.mean(np.abs(observed.astype(np.int16) - expected.astype(np.int16)))
            )
            later_source_delta_max = max(later_source_delta_max, source_delta)
        psnr_min = min(psnr_min, _psnr(observed, expected))
        decoded_input_count += 1
    if decoded_input_count != len(candidate.frame_names):
        raise ValueError("Input decoded frame count mismatch")
    if (
        psnr_min < 30.0
        or first_inside_delta < 20.0
        or first_outside_delta > 10.0
        or first_input_target_overlay_delta > 1.5
        or later_source_delta_max > 10.0
    ):
        raise ValueError(
            "Input marker/source preservation check failed: "
            f"psnr_min={psnr_min}, first_inside_delta={first_inside_delta}, "
            f"first_outside_delta={first_outside_delta}, "
            f"first_input_target_overlay_delta={first_input_target_overlay_delta}, "
            f"later_source_delta_max={later_source_delta_max}"
        )

    return {
        "target_psnr_min_db": target_psnr_min,
        "target_visible_overlay_frames": target_visible_overlay_frames,
        "target_overlay_band_mean_abs_error_max": (
            target_overlay_band_mean_abs_error_max
        ),
        "target_outside_band_source_mean_abs_delta_max": (
            target_outside_band_source_delta_max
        ),
        "target_absent_source_mean_abs_delta_max": target_absent_source_delta_max,
        "input_psnr_min_db": psnr_min,
        "first_marker_inside_mean_abs_delta": first_inside_delta,
        "first_marker_outside_band_mean_abs_delta": first_outside_delta,
        "first_input_target_overlay_mean_abs_delta": (
            first_input_target_overlay_delta
        ),
        "later_source_mean_abs_delta_max": later_source_delta_max,
    }


def _artifact_records(directory: Path) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "bytes": (directory / name).stat().st_size,
            "sha256": sha256_file(directory / name),
        }
        for name in FILES
    }


def _sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def _output_ordinals(output_root: Path, candidate_count: int) -> set[int]:
    if not output_root.exists():
        return set()
    if not output_root.is_dir():
        raise ValueError(f"output root is not a directory: {output_root}")
    prefix = f"{TASK_ID}_{TASK_NAME}_"
    observed: set[int] = set()
    for child in output_root.iterdir():
        if not child.is_dir():
            continue
        if not child.name.startswith(prefix):
            raise ValueError(f"unexpected directory in output root: {child.name}")
        suffix = child.name.removeprefix(prefix)
        if len(suffix) != 9 or not suffix.isdigit():
            raise ValueError(f"malformed sample directory ID: {child.name}")
        ordinal = int(suffix)
        if ordinal >= candidate_count:
            raise ValueError(f"sample directory is outside the frozen inventory: {child.name}")
        if ordinal in observed:
            raise ValueError(f"duplicate sample ordinal in output root: {ordinal}")
        observed.add(ordinal)
    return observed


def _selected_ordinals(
    total: int, num_samples: int | None, ordinals: list[int] | None
) -> list[int]:
    selected = (
        list(ordinals)
        if ordinals is not None
        else list(range(min(total, num_samples if num_samples is not None else total)))
    )
    if len(selected) != len(set(selected)):
        raise ValueError("candidate ordinals must be unique")
    if any(value < 0 or value >= total for value in selected):
        raise ValueError("candidate ordinal is outside the inventory")
    return selected


def generate(
    *,
    raw_root: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    require_full_source: bool = True,
    inventory_json: Path | None = None,
    source_inventory_json: Path | None = None,
    audit_only: bool = False,
) -> dict[str, Any]:
    if source_inventory_json is not None:
        if not require_full_source:
            raise ValueError("source inventory reuse requires the pinned full source")
        if audit_only:
            raise ValueError("audit-only must perform a fresh full-source census")
        candidates, inventory = load_candidates_from_inventory(
            raw_root, source_inventory_json
        )
    else:
        candidates, inventory = load_candidates(
            raw_root,
            require_full_source=require_full_source,
            require_frozen_eligible_count=require_full_source,
        )
    if inventory_json:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(
            json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if audit_only:
        return {
            "status": "SOURCE_INVENTORY_PASS",
            "source_inventory": {
                key: value for key, value in inventory.items() if key != "candidates"
            },
            "ingest_complete_sha256": INGEST_COMPLETE_SHA256,
        }

    preexisting_ordinals = _output_ordinals(output_root, len(candidates))
    selected = _selected_ordinals(len(candidates), num_samples, ordinals)
    results: list[dict[str, Any]] = []
    for ordinal in selected:
        candidate = candidates[ordinal]
        if candidate.ordinal != ordinal:
            raise ValueError("candidate inventory ordinal drift")
        sample_id = _sample_id(ordinal)
        destination = output_root / sample_id
        analysis = _analyze_candidate(candidate)
        if destination.exists():
            metrics = validate_task_sample(
                destination, candidate, commit, analysis=analysis
            )
            status = "skipped"
        else:
            with tempfile.TemporaryDirectory(prefix=f"task182-{ordinal:09d}-") as temp_name:
                temp = Path(temp_name)
                input_video = temp / "input_video.mp4"
                target_video = temp / "target_video.mp4"
                analysis = _render_candidate(candidate, input_video, target_video)
                task_sample = TaskSample(
                    sample_id=sample_id,
                    input_video=input_video,
                    target_video=target_video,
                    prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={
                        "dataset": SOURCE_DATASET,
                        "split": "train",
                        "sample_id": (
                            f"{candidate.video_id}:{candidate.object_id}:"
                            f"frames-{candidate.window_start:05d}-"
                            f"{candidate.window_start + len(candidate.frame_names) - 1:05d}"
                        ),
                        "uri": f"{RAW_ROOT}/source_snapshot/",
                    },
                    pipeline={
                        "name": PIPELINE_NAME,
                        "version": PIPELINE_VERSION,
                        "commit": commit,
                    },
                    optional=_expected_optional(candidate, analysis),
                )
                status, destination = write_sample(task_sample, output_root)
            metrics = validate_task_sample(
                destination, candidate, commit, analysis=analysis
            )
        results.append(
            {
                "ordinal": ordinal,
                "sample_id": sample_id,
                "status": status,
                "video_id": candidate.video_id,
                "object_id": candidate.object_id,
                "analysis": analysis,
                "metrics": metrics,
                "artifacts": _artifact_records(destination),
            }
        )

    completed_ordinals = _output_ordinals(output_root, len(candidates))
    missing_selected = sorted(set(selected) - completed_ordinals)
    if missing_selected:
        raise ValueError(f"selected sample IDs are missing after generation: {missing_selected}")
    full_requested = num_samples is None and ordinals is None
    expected_complete_ordinals = set(range(len(candidates)))
    if full_requested and completed_ordinals != expected_complete_ordinals:
        missing = sorted(expected_complete_ordinals - completed_ordinals)
        raise ValueError(f"complete Final inventory has ordinal gaps: {missing}")

    return {
        "status": "PASS",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_commit": commit,
        "source_revision": SOURCE_REVISION,
        "source_inventory_mode": (
            "reused-frozen" if source_inventory_json is not None else "fresh-census"
        ),
        "source_inventory_sha256": inventory["candidate_inventory_sha256"],
        "ingest_complete_sha256": INGEST_COMPLETE_SHA256,
        "candidate_count": len(candidates),
        "id_contract": {
            "assignment": "continuous zero-based eligible ordinal after all exclusions",
            "first_sample_id": _sample_id(0),
            "last_sample_id": _sample_id(len(candidates) - 1),
            "preexisting_sample_count": len(preexisting_ordinals),
            "completed_sample_count": len(completed_ordinals),
            "complete_inventory_requested": full_requested,
            "complete_inventory_continuous": (
                completed_ordinals == expected_complete_ordinals
            ),
        },
        "selected_ordinals": selected,
        "written": sum(item["status"] == "written" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "results": results,
    }
