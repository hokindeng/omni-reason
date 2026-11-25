"""Task-local atomic writer, media probe, and Raw-to-output audit."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from core import compute_sample_fingerprint, validate_metadata

from .catalog import Candidate
from .config import DEFAULT_CONFIG, PipelineConfig
from .render import (
    RenderStats,
    depth_to_pseudocolor,
    load_source_frame,
    render_candidate,
    sample_window_facts,
)

FOUR_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: Fraction
    num_frames: int
    codec_name: str
    pixel_format: str

    def metadata_dict(self, filename: str) -> dict[str, object]:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "num_frames": self.num_frames,
        }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, binary: bool = False) -> subprocess.CompletedProcess[Any]:
    result = subprocess.run(command, capture_output=True, text=not binary, check=False)
    if result.returncode != 0:
        detail = result.stderr if binary else (result.stderr.strip() or result.stdout.strip())
        raise RuntimeError(f"command failed ({result.returncode}): {detail}")
    return result


def probe_video(path: str | Path) -> VideoProbe:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames,codec_name,pix_fmt",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    fps_text = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    if frames in (None, "N/A") or fps_text in (None, "0/0"):
        raise ValueError(f"incomplete video probe: {path}")
    return VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=Fraction(str(fps_text)),
        num_frames=int(frames),
        codec_name=str(stream.get("codec_name") or ""),
        pixel_format=str(stream.get("pix_fmt") or ""),
    )


def decode_rgb(path: str | Path, *, probe: VideoProbe) -> np.ndarray:
    result = _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        binary=True,
    )
    expected = probe.num_frames * probe.height * probe.width * 3
    if len(result.stdout) != expected:
        raise ValueError(f"decoded byte count mismatch for {path}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        probe.num_frames, probe.height, probe.width, 3
    )


def _source_archive(candidate: Candidate) -> dict[str, object]:
    archive = candidate.sequence_row.get("source_archive")
    if isinstance(archive, dict):
        return dict(archive)
    return {
        "upstream_url": (
            "https://docs-assets.developer.apple.com/ml-research/datasets/"
            f"arkitscenes/v1/threedod/{candidate.split}/{candidate.video_id}.zip"
        ),
        "raw_identity_status": "not-yet-staged",
    }


def build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    stats: RenderStats,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    optional = {
        "source_archive": _source_archive(candidate),
        "source_window": sample_window_facts(candidate, stats),
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": config.modality,
        },
        "source": {
            "dataset": config.source_dataset,
            "split": candidate.split,
            "sample_id": f"{candidate.video_id}:segment-{candidate.segment_index:03d}",
            "uri": candidate.source_uri(config),
        },
        "media": {
            "input": input_probe.metadata_dict("input_video.mp4"),
            "target": target_probe.metadata_dict("target_video.mp4"),
        },
        "pipeline": {
            "name": config.task_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_media_contract(
    metadata: dict[str, Any],
    sample_dir: Path,
    *,
    candidate: Candidate,
    config: PipelineConfig,
) -> tuple[VideoProbe, VideoProbe]:
    input_probe = probe_video(sample_dir / "input_video.mp4")
    target_probe = probe_video(sample_dir / "target_video.mp4")
    expected_pixel_formats = {
        "input": config.input_video_pixel_format,
        "target": config.target_video_pixel_format,
    }
    for role, probe in (("input", input_probe), ("target", target_probe)):
        if (
            probe.width != config.width
            or probe.height != config.height
            or probe.fps != Fraction(10, 1)
            or probe.num_frames != candidate.num_frames
            or probe.codec_name != "h264"
            or probe.pixel_format != expected_pixel_formats[role]
        ):
            raise ValueError(f"{role} video violates frozen Task 254 media contract: {probe}")
        if metadata["media"][role] != probe.metadata_dict(f"{role}_video.mp4"):
            raise ValueError(f"{role} media metadata disagrees with ffprobe")
    return input_probe, target_probe


def verify_raw_relationship(
    sample_dir: Path,
    *,
    candidate: Candidate,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    config: PipelineConfig,
) -> dict[str, float | int | bool]:
    decoded_input = decode_rgb(sample_dir / "input_video.mp4", probe=input_probe)
    decoded_target = decode_rgb(sample_dir / "target_video.mp4", probe=target_probe)
    expected_input: list[np.ndarray] = []
    expected_target: list[np.ndarray] = []
    invalid_masks: list[np.ndarray] = []
    for stem in candidate.paired_stems():
        rgb, depth = load_source_frame(candidate, stem, config=config)
        expected_input.append(rgb)
        expected_target.append(depth_to_pseudocolor(depth, config=config))
        invalid_masks.append(depth == config.invalid_raw_depth)
    source_rgb = np.stack(expected_input).astype(np.int16)
    source_depth_color = np.stack(expected_target).astype(np.int16)
    input_error = np.abs(decoded_input.astype(np.int16) - source_rgb)
    target_error = np.abs(decoded_target.astype(np.int16) - source_depth_color)
    input_frame_mae = np.mean(input_error, axis=(1, 2, 3))
    target_frame_mae = np.mean(target_error, axis=(1, 2, 3))
    if float(np.max(input_frame_mae)) > 8.0:
        raise ValueError("decoded Input differs excessively from exact Raw RGB frames")
    if float(np.max(target_frame_mae)) != 0.0:
        raise ValueError("lossless decoded Target differs from exact depth rerender")
    mask = np.stack(invalid_masks)
    invalid_decoded_mean = 0.0
    if np.any(mask):
        invalid_decoded_mean = float(np.mean(decoded_target[mask]))
        if invalid_decoded_mean != 0.0:
            raise ValueError("decoded invalid-depth pixels are not exact RGB black")
    return {
        "raw_relationship_verified": True,
        "maximum_input_frame_mae": round(float(np.max(input_frame_mae)), 6),
        "maximum_target_frame_mae": round(float(np.max(target_frame_mae)), 6),
        "decoded_invalid_pixel_mean": round(invalid_decoded_mean, 6),
    }


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    candidate: Candidate,
    expected_commit: str,
    verify_raw: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    root = Path(sample_dir)
    if not root.is_dir():
        raise ValueError(f"sample directory does not exist: {root}")
    names = {item.name for item in root.iterdir()}
    if names != FOUR_FILES or any(not (root / name).is_file() for name in FOUR_FILES):
        raise ValueError("sample directory must contain exactly the canonical four files")
    if any((root / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError("sample contains an empty canonical file")
    if (root / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("prompt.txt does not equal the frozen Task 254 bytes")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if root.name != candidate.sample_id:
        raise ValueError("sample directory does not match deterministic candidate ID")
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": config.modality,
    }:
        raise ValueError("Task 254 metadata identity drift")
    if metadata["pipeline"]["version"] != config.pipeline_version:
        raise ValueError("Task 254 pipeline version drift")
    if metadata["source"]["uri"] != candidate.source_uri(config):
        raise ValueError("Task 254 source URI drift")
    window = metadata["optional"].get("source_window", {})
    if (
        window.get("candidate_index") != candidate.candidate_index
        or window.get("video_id") != candidate.video_id
        or window.get("segment_index") != candidate.segment_index
        or window.get("frame_start_index") != candidate.frame_start
        or window.get("frame_end_exclusive") != candidate.frame_end_exclusive
    ):
        raise ValueError("Task 254 source-window identity drift")
    invalid_summary = window.get("invalid_depth_fraction", {})
    invalid_per_frame = invalid_summary.get("per_frame")
    if (
        not isinstance(invalid_per_frame, list)
        or len(invalid_per_frame) != candidate.num_frames
        or any(
            not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0
            for value in invalid_per_frame
        )
    ):
        raise ValueError("Task 254 per-frame invalid-depth distribution drift")
    invalid_quantiles = np.quantile(invalid_per_frame, [0.0, 0.5, 1.0])
    if [round(float(value), 9) for value in invalid_quantiles] != [
        invalid_summary.get("minimum"),
        invalid_summary.get("median"),
        invalid_summary.get("maximum"),
    ]:
        raise ValueError("Task 254 invalid-depth summary drift")
    input_probe, target_probe = _validate_media_contract(
        metadata, root, candidate=candidate, config=config
    )
    raw_audit: dict[str, Any] = {"raw_relationship_verified": False}
    if verify_raw:
        raw_audit = verify_raw_relationship(
            root,
            candidate=candidate,
            input_probe=input_probe,
            target_probe=target_probe,
            config=config,
        )
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.candidate_index,
        "split": candidate.split,
        "video_id": candidate.video_id,
        "segment_index": candidate.segment_index,
        "num_frames": candidate.num_frames,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "source_archive": metadata["optional"]["source_archive"],
        "source_window": window,
        "files": {
            name: {"bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)}
            for name in sorted(FOUR_FILES)
        },
        **raw_audit,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    output_root: str | Path,
    commit: str,
    verify_raw: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    final = root / candidate.sample_id
    if final.exists():
        result = validate_sample_dir(
            final,
            candidate=candidate,
            expected_commit=commit,
            verify_raw=verify_raw,
            config=config,
        )
        return {"state": "verified-existing", **result}
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=root))
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        stats = render_candidate(candidate, stage, config=config)
        input_probe = probe_video(stage / "input_video.mp4")
        target_probe = probe_video(stage / "target_video.mp4")
        (stage / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
        metadata = build_metadata(
            candidate,
            commit=commit,
            stats=stats,
            input_probe=input_probe,
            target_probe=target_probe,
            config=config,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage,
            candidate=candidate,
            expected_commit=commit,
            verify_raw=verify_raw,
            config=config,
        )
        if final.exists():
            raise FileExistsError(f"refusing to overwrite concurrently created {final}")
        os.rename(stage, final)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)
