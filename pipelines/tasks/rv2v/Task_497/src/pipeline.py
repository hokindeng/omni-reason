"""Create canonical RV2V samples from paired publisher skeleton/material renders."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from core.base import compute_sample_fingerprint, validate_sample_directory
from src.config import (
    ASSET_REVISION,
    LONG_CLIP_THRESHOLD,
    MIN_FRAMES,
    MOTION_DEPENDENCY_REVISION,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    REFERENCE_VIEWS,
    RENDER_REVISION,
    SOURCE_DATASET,
    TARGET_VIEW,
    TASK_ID,
    TASK_NAME,
    UNIML_REVISION,
    UNIMATE_RENDERER_REVISION,
)
from src.timeline import canonical_window


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: str | Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration",
        "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(command, text=True))
    if len(data.get("streams", [])) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    stream = data["streams"][0]
    frames = int(stream["nb_read_frames"])
    fps_fraction = Fraction(stream["avg_frame_rate"])
    if frames <= 0 or fps_fraction <= 0:
        raise ValueError(f"Invalid video timing: {path}")
    return {
        "codec": stream["codec_name"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(fps_fraction),
        "fps_rational": str(fps_fraction),
        "num_frames": frames,
        "duration": float(stream.get("duration", frames / float(fps_fraction))),
    }


def _extract_reference(video: Path, destination: Path, frame_index: int) -> None:
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video),
            "-vf", f"select=eq(n\\,{frame_index}),setpts=PTS-STARTPTS",
            "-frames:v", "1", "-compression_level", "9", str(destination),
        ],
        check=True,
    )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise ValueError(f"Reference extraction failed: {video}")


def _write_video_window(video: Path, destination: Path, start: int, frames: int) -> None:
    """Write an exact decoded-frame window without inheriting source timestamps."""
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video),
            "-vf", f"trim=start_frame={start}:end_frame={start + frames},setpts=PTS-STARTPTS",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "0",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
        ],
        check=True,
    )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise ValueError(f"Video window extraction failed: {video}")


def _read_image_size(path: Path) -> tuple[int, int]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", str(path),
    ]
    stream = json.loads(subprocess.check_output(command, text=True))["streams"][0]
    return int(stream["width"]), int(stream["height"])


def _record_digest(record: dict) -> str:
    selected = {
        key: record[key]
        for key in (
            "ordinal", "clip", "asset_id", "frames", "fps", "category", "caption",
            "uniml_video_path", "render_prefix", "split",
        )
    }
    selected.update({
        "source_frames": int(record.get("source_frames", record["frames"])),
        "source_window_start": int(record.get("source_window_start", 0)),
        "source_window_end_exclusive": int(
            record.get("source_window_end_exclusive", record["frames"])
        ),
        "frame_policy": record.get("frame_policy", "complete_source_action"),
        "segment_index": int(record.get("segment_index", 0)),
        "segment_count": int(record.get("segment_count", 1)),
        "asset_revision": record.get("asset_revision", ASSET_REVISION),
        "renderer_revision": record.get("renderer_revision", UNIMATE_RENDERER_REVISION),
    })
    return hashlib.sha256(
        json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _timeline_contract(record: dict) -> dict:
    source_frames = int(record.get("source_frames", record["frames"]))
    output_frames = int(record["frames"])
    start = int(record.get("source_window_start", 0))
    end = int(record.get("source_window_end_exclusive", start + output_frames))
    if start < 0 or end != start + output_frames or end > source_frames:
        raise ValueError("Candidate source window is invalid")
    expected = canonical_window(source_frames, start, end)
    expected_policy = expected["frame_policy"]
    if output_frames != expected["frames"]:
        raise ValueError("Candidate frame count disagrees with its canonical segment")
    if record.get("frame_policy", expected_policy) != expected_policy:
        raise ValueError("Candidate frame policy label disagrees with its timeline")
    if int(record.get("segment_index", expected["segment_index"])) != expected["segment_index"]:
        raise ValueError("Candidate segment index disagrees with its timeline")
    if int(record.get("segment_count", expected["segment_count"])) != expected["segment_count"]:
        raise ValueError("Candidate segment count disagrees with its timeline")
    return {
        "source_frames": source_frames,
        "output_frames": output_frames,
        "start": start,
        "end": end,
        "is_windowed": start != 0 or output_frames != source_frames,
        "frame_policy": expected_policy,
        "segment_index": expected["segment_index"],
        "segment_count": expected["segment_count"],
    }


def _required_raw_names(record: dict) -> list[str]:
    names = [
        "skeleton.mp4",
        *[f"{view}.mp4" for view in (TARGET_VIEW, *REFERENCE_VIEWS)],
        *[f"{view}.json" for view in (TARGET_VIEW, *REFERENCE_VIEWS)],
    ]
    if int(record.get("source_frames", record["frames"])) > LONG_CLIP_THRESHOLD:
        names.extend([
            "source.glb",
            "extended/provenance.json",
            *[f"extended/{view}.mp4" for view in (TARGET_VIEW, *REFERENCE_VIEWS)],
            *[f"extended/{view}.json" for view in (TARGET_VIEW, *REFERENCE_VIEWS)],
        ])
    return names


def _material_path(source_dir: Path, timeline: dict, name: str) -> Path:
    if timeline["source_frames"] > LONG_CLIP_THRESHOLD:
        return source_dir / "extended" / name
    return source_dir / name


def validate_task_sample(directory: str | Path, expected_commit: str | None = None) -> dict:
    directory = Path(directory)
    validate_sample_directory(directory, expected_commit=expected_commit)
    metadata = json.loads((directory / "metadata.json").read_text())
    expected_prompt = PROMPT_TEMPLATE.format(caption=metadata["optional"]["caption"])
    if (directory / "prompt.txt").read_text() != expected_prompt:
        raise ValueError("Prompt drift")
    for relative, digest in metadata["optional"]["payload_sha256"].items():
        if sha256_file(directory / relative) != digest:
            raise ValueError(f"Payload changed: {relative}")
    expected_revisions = {
        "uniml3d": UNIML_REVISION,
        "publisher_renders": RENDER_REVISION,
    }
    if metadata["optional"]["source_frame_count"] > LONG_CLIP_THRESHOLD:
        expected_revisions.update({
            "objaverse_assets": ASSET_REVISION,
            "unimate_renderer": UNIMATE_RENDERER_REVISION,
            "motion_dependency": MOTION_DEPENDENCY_REVISION,
        })
    if metadata["optional"]["source_revisions"] != expected_revisions:
        raise ValueError("Source revision drift")
    input_info = probe_video(directory / "input_video.mp4")
    target_info = probe_video(directory / "target_video.mp4")
    if (input_info["num_frames"], input_info["fps"]) != (
        target_info["num_frames"], target_info["fps"]
    ):
        raise ValueError("Input and Target timelines differ")
    source_frames = int(metadata["optional"]["source_frame_count"])
    output_frames = int(metadata["optional"]["output_frame_count"])
    if input_info["num_frames"] != output_frames or output_frames < MIN_FRAMES:
        raise ValueError("Output frame policy drift")
    window = metadata["optional"]["source_window"]
    expected = canonical_window(
        source_frames, int(window["start"]), int(window["end_exclusive"])
    )
    if output_frames != expected["frames"]:
        raise ValueError("Output frame count is not the canonical segment length")
    if int(metadata["optional"].get("segment_index", -1)) != expected["segment_index"]:
        raise ValueError("Metadata segment index drift")
    if int(metadata["optional"].get("segment_count", -1)) != expected["segment_count"]:
        raise ValueError("Metadata segment count drift")
    return metadata


def generate_one(
    record: dict,
    source_dir: str | Path,
    output_root: str | Path,
    commit: str,
    source_uri: str,
    raw_receipt: dict,
) -> dict:
    began = time.monotonic()
    source_dir, output_root = Path(source_dir), Path(output_root)
    sample_id = f"{TASK_ID}_{TASK_NAME}_{int(record['ordinal']):09d}"
    destination = output_root / sample_id
    if not source_uri.startswith("s3://"):
        raise ValueError("Formal source URI must identify versioned retained Raw S3")
    if record["uniml_revision"] != UNIML_REVISION or record["render_revision"] != RENDER_REVISION:
        raise ValueError("Candidate source revision drift")
    timeline = _timeline_contract(record)
    if timeline["source_frames"] > LONG_CLIP_THRESHOLD and (
        record.get("asset_revision") != ASSET_REVISION
        or record.get("renderer_revision") != UNIMATE_RENDERER_REVISION
    ):
        raise ValueError("Candidate extended-render revision drift")
    raw_names = _required_raw_names(record)
    observed_raw = {}
    retained_raw = {}
    for name in raw_names:
        path = source_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing Raw object: {name}")
        digest = sha256_file(path)
        observed_raw[name] = digest
        receipt = raw_receipt.get(name, {})
        if (
            receipt.get("sha256") != digest
            or receipt.get("bytes") != path.stat().st_size
            or not receipt.get("version_id")
            or not receipt.get("readback_verified")
            or not str(receipt.get("uri", "")).startswith(source_uri + "/")
        ):
            raise ValueError(f"Raw receipt/readback mismatch: {name}")
        retained_raw[name] = {
            key: receipt[key] for key in ("uri", "version_id", "sha256", "bytes")
        }
    if timeline["source_frames"] > LONG_CLIP_THRESHOLD:
        provenance = json.loads((source_dir / "extended" / "provenance.json").read_text())
        if (
            provenance.get("source_frames") != timeline["source_frames"]
            or provenance.get("asset_revision") != ASSET_REVISION
            or provenance.get("renderer_revision") != UNIMATE_RENDERER_REVISION
            or provenance.get("motion_dependency_revision") != MOTION_DEPENDENCY_REVISION
            or not provenance.get("publisher_prefix_comparison_complete")
        ):
            raise ValueError("Extended material-render provenance mismatch")
    if destination.exists():
        metadata = validate_task_sample(destination, commit)
        if metadata["optional"]["source_sha256"] != observed_raw:
            raise ValueError("Existing output Raw identity differs")
        if metadata["optional"]["candidate_record_sha256"] != _record_digest(record):
            raise ValueError("Existing output candidate identity differs")
        return {"sample_id": sample_id, "status": "verified-existing", "seconds": time.monotonic() - began}

    skeleton = probe_video(source_dir / "skeleton.mp4")
    views = {
        view: probe_video(_material_path(source_dir, timeline, f"{view}.mp4"))
        for view in (TARGET_VIEW, *REFERENCE_VIEWS)
    }
    expected_source_timeline = (timeline["source_frames"], float(record["fps"]))
    if (skeleton["num_frames"], skeleton["fps"]) != expected_source_timeline:
        raise ValueError("Skeleton video differs from the pinned clip timeline")
    camera_intervals = {}
    for view, info in views.items():
        if info["fps"] != float(record["fps"]):
            raise ValueError(f"Publisher render frame rate mismatch: {view}")
        if timeline["is_windowed"]:
            if info["num_frames"] < timeline["end"]:
                raise ValueError(f"Material render is too short for the selected source window: {view}")
        elif info["num_frames"] != timeline["source_frames"]:
            raise ValueError(f"Publisher render timeline mismatch: {view}")
        camera = json.loads(_material_path(source_dir, timeline, f"{view}.json").read_text())
        frame_start = camera.get("frame_start")
        frame_end = camera.get("frame_end")
        if (
            not isinstance(frame_start, int)
            or not isinstance(frame_end, int)
            or frame_end - frame_start + 1 != info["num_frames"]
        ):
            raise ValueError(f"Publisher camera interval mismatch: {view}")
        camera_intervals[view] = {
            "frame_start": frame_start,
            "frame_end": frame_end,
            "end_semantics": "inclusive",
            "interval_frame_count": frame_end - frame_start + 1,
            "selected_frame_start": frame_start + timeline["start"],
            "selected_frame_end": frame_start + timeline["end"] - 1,
            "selected_frame_count": timeline["output_frames"],
        }

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=sample_id + "-", dir=output_root) as temporary:
        sample = Path(temporary) / sample_id
        reference = sample / "reference"
        reference.mkdir(parents=True)
        if timeline["is_windowed"]:
            _write_video_window(
                source_dir / "skeleton.mp4",
                sample / "input_video.mp4",
                timeline["start"],
                timeline["output_frames"],
            )
            _write_video_window(
                _material_path(source_dir, timeline, f"{TARGET_VIEW}.mp4"),
                sample / "target_video.mp4",
                timeline["start"],
                timeline["output_frames"],
            )
        else:
            shutil.copyfile(source_dir / "skeleton.mp4", sample / "input_video.mp4")
            shutil.copyfile(
                _material_path(source_dir, timeline, f"{TARGET_VIEW}.mp4"),
                sample / "target_video.mp4",
            )
        assets = []
        view_names = {"v001": "back", "v002": "left", "v003": "right"}
        for view in REFERENCE_VIEWS:
            relative = f"reference/{view_names[view]}.png"
            path = sample / relative
            _extract_reference(
                _material_path(source_dir, timeline, f"{view}.mp4"),
                path,
                timeline["start"],
            )
            width, height = _read_image_size(path)
            assets.append({
                "path": relative,
                "mime_type": "image/png",
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "properties": {"width": width, "height": height},
            })
        assets.sort(key=lambda item: item["path"])
        prompt = PROMPT_TEMPLATE.format(caption=record["caption"])
        (sample / "prompt.txt").write_text(prompt)
        output_input = probe_video(sample / "input_video.mp4")
        output_target = probe_video(sample / "target_video.mp4")
        if (
            output_input["num_frames"] != timeline["output_frames"]
            or output_target["num_frames"] != timeline["output_frames"]
        ):
            raise ValueError("Generated media does not match the selected frame window")
        media = {
            "input": {"file": "input_video.mp4", "width": output_input["width"], "height": output_input["height"],
                      "fps": output_input["fps"], "num_frames": output_input["num_frames"]},
            "target": {"file": "target_video.mp4", "width": output_target["width"],
                       "height": output_target["height"], "fps": output_target["fps"],
                       "num_frames": output_target["num_frames"]},
        }
        metadata = {
            "schema_version": "1.0",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
            "source": {"dataset": SOURCE_DATASET, "split": record["split"], "sample_id": record["clip"], "uri": source_uri},
            "media": media,
            "reference": {"directory": "reference", "assets": assets},
            "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": {
                "asset_id": record["asset_id"],
                "category": record["category"],
                "caption": record["caption"],
                "source_revisions": {
                    "uniml3d": UNIML_REVISION,
                    "publisher_renders": RENDER_REVISION,
                    **({
                        "objaverse_assets": ASSET_REVISION,
                        "unimate_renderer": UNIMATE_RENDERER_REVISION,
                        "motion_dependency": MOTION_DEPENDENCY_REVISION,
                    } if timeline["source_frames"] > LONG_CLIP_THRESHOLD else {}),
                },
                "candidate_record_sha256": _record_digest(record),
                "source_sha256": observed_raw,
                "retained_raw": retained_raw,
                "target_view": TARGET_VIEW,
                "reference_views": list(REFERENCE_VIEWS),
                "publisher_camera_intervals": camera_intervals,
                "source_frame_count": timeline["source_frames"],
                "output_frame_count": timeline["output_frames"],
                "source_window": {
                    "start": timeline["start"],
                    "end_exclusive": timeline["end"],
                    "frame_count": timeline["output_frames"],
                },
                "segment_index": timeline["segment_index"],
                "segment_count": timeline["segment_count"],
                "reference_policy": "Only first frames from three non-target publisher views; no future frames or target-view frame is exposed.",
                "timeline_policy": "Reject source clips below 10 frames; preserve complete clips through 200 frames; split longer clips into consecutive non-overlapping 81-frame samples, emit a final remainder of at least 40 frames as its own sample, and merge a smaller remainder into the preceding sample. Every source frame is covered exactly once.",
                "camera_alignment": "Input and Target deliberately use different camera viewpoints. They are motion/frame aligned by publisher clip identity and selected source window, but their skeleton and front-material projections are not pixel aligned.",
                "payload_sha256": {
                    name: sha256_file(sample / name)
                    for name in ("input_video.mp4", "target_video.mp4", "prompt.txt")
                },
            },
        }
        metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
        (sample / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        validate_task_sample(sample, commit)
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(sample, destination)
    return {
        "sample_id": sample_id,
        "status": "created",
        "num_frames": timeline["output_frames"],
        "fps": float(record["fps"]),
        "seconds": time.monotonic() - began,
    }
