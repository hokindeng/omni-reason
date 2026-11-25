"""Deterministic local Validation generation and audit helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core import compute_sample_fingerprint, validate_sample_directory

from .start_plan import (
    BROWSER_VIDEO_PROFILES,
    FPS,
    FRAME_COUNT,
    INPUT_CRF,
    MASK_END_FRAME,
    MASK_START_FRAME,
    MIN_OUTSIDE_GAP_PSNR_DB,
    PIPELINE_VERSION,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)

REFERENCE_NAME = "reference_video.mp4"
PROMPT_TEMPLATE = (
    "Using the synchronized third-person reference video, restore the missing "
    "interval in this first-person industrial procedure. Preserve the "
    "first-person viewpoint, hand-object interaction, object state, and "
    "temporal order. Procedure: {action}."
)


@dataclass(frozen=True)
class Window:
    ordinal: int
    clip_id: str
    action: str
    start: float
    end: float
    alignment: str

    @property
    def sample_id(self) -> str:
        if not 0 <= self.ordinal < 1_000_000_000:
            raise ValueError("candidate ordinal must fit the canonical nine-digit ID")
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_sources(
    manifest: dict[str, Any], *, ego_source: Path, exo_source: Path,
    annotation_path: Path,
) -> dict[str, str]:
    by_role = {item["role"]: item for item in manifest["raw_files"]}
    inputs = {
        "target_video_source": ego_source,
        "reference_video_source": exo_source,
    }
    verified: dict[str, str] = {}
    for role, path in inputs.items():
        expected = by_role[role]
        if not path.is_file() or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Raw source size differs for {role}: {path}")
        observed = sha256_file(path)
        if observed != expected["sha256"]:
            raise ValueError(f"Raw source SHA-256 differs for {role}: {path}")
        verified[role] = observed
    annotation_sha256 = sha256_file(annotation_path)
    if annotation_sha256 != manifest["pair"]["metadata_sha256"]:
        raise ValueError("pinned pair annotation SHA-256 differs")
    verified["annotation"] = annotation_sha256
    return verified


def load_windows(annotation_path: Path) -> list[Window]:
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    eligible = [
        clip for clip in annotation["clips"]
        if clip["action_time"][1] - clip["action_time"][0] >= 6.0
    ]
    windows = [
        Window(
            ordinal=ordinal,
            clip_id=clip["clip_id"],
            action=clip["action_label"]["description"],
            start=float(clip["action_time"][0]),
            end=float(clip["action_time"][0]) + 6.0,
            alignment="start",
        )
        for ordinal, clip in enumerate(eligible)
    ]
    # Pair 43 exposes ten end-aligned alternatives. Exclude 43_29 because the
    # adjacent test-point actions already cover the same probe-check pattern;
    # retain the late documentation window for temporal coverage.
    for clip in eligible:
        start, end = map(float, clip["action_time"])
        if end - start >= 12.0 and clip["clip_id"] != "43_29":
            windows.append(
                Window(
                    ordinal=len(windows),
                    clip_id=clip["clip_id"],
                    action=clip["action_label"]["description"],
                    start=end - 6.0,
                    end=end,
                    alignment="end",
                )
            )
    if len(windows) != 24 or len({(item.start, item.end) for item in windows}) != 24:
        raise ValueError("candidate census must contain 24 distinct windows")
    return windows


def select_validation(windows: list[Window], selection_path: Path) -> list[dict[str, Any]]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    by_key = {(item.clip_id, item.alignment): item for item in windows}
    selected: list[dict[str, Any]] = []
    for record in selection["formal_validation"]:
        key = (record["clip_id"], record["window"])
        if key not in by_key:
            raise ValueError(f"selection is absent from candidate census: {key}")
        selected.append({"window": by_key[key], "strata": record["strata"]})
    if len(selected) != 8:
        raise ValueError("formal Validation selection must contain exactly 8 samples")
    return selected


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def _extract_source(source: Path, destination: Path, start: float, *, crf: int) -> None:
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start:.3f}", "-i", str(source), "-an", "-frames:v", str(FRAME_COUNT),
        "-vf", f"fps={FPS}", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-threads", "1", "-map_metadata", "-1", str(destination),
    ])


def _make_masked_input(target: Path, destination: Path) -> None:
    filter_value = (
        "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:"
        f"enable='between(n,{MASK_START_FRAME},{MASK_END_FRAME - 1})'"
    )
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(target), "-an", "-vf", filter_value, "-frames:v", str(FRAME_COUNT),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(INPUT_CRF),
        "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-threads", "1", "-map_metadata", "-1", str(destination),
    ])


def probe_video(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "num_frames": int(stream["nb_read_frames"]),
    }


def probe_browser_video(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,codec_tag_string,profile,pix_fmt,level",
            "-show_entries", "format=format_name", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    return {
        "codec": stream.get("codec_name"),
        "codec_tag": stream.get("codec_tag_string"),
        "profile": stream.get("profile"),
        "pixel_format": stream.get("pix_fmt"),
        "level": stream.get("level"),
        "container": payload.get("format", {}).get("format_name"),
    }


def validate_browser_video_probe(probe: dict[str, Any]) -> None:
    if (
        probe.get("codec") != "h264"
        or probe.get("codec_tag") != "avc1"
        or probe.get("profile") not in BROWSER_VIDEO_PROFILES
        or probe.get("pixel_format") != "yuv420p"
        or "mp4" not in str(probe.get("container", ""))
    ):
        raise ValueError(f"video is not browser-compatible H.264/MP4: {probe}")


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repository_root,
        check=True, capture_output=True, text=True,
    ).stdout
    if status:
        raise RuntimeError("generation requires a clean Git worktree")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root,
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return commit


def _metadata(
    *, sample: Window, strata: list[str], commit: str, input_probe: dict[str, Any],
    target_probe: dict[str, Any], reference_probe: dict[str, Any], reference_path: Path,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": "ENIGMA-360",
            "split": "validation",
            "sample_id": f"43/{sample.clip_id}/{sample.alignment}",
            "uri": f"generator://enigma-360/{SOURCE_REVISION}/43/{sample.clip_id}/{sample.alignment}",
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_probe},
            "target": {"file": "target_video.mp4", **target_probe},
        },
        "reference": {
            "directory": "reference",
            "assets": [{
                "path": f"reference/{REFERENCE_NAME}",
                "mime_type": "video/mp4",
                "bytes": reference_path.stat().st_size,
                "sha256": sha256_file(reference_path),
                "properties": reference_probe,
            }],
        },
        "pipeline": {"name": "task-303-temporal-gap-repair", "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "relationship": "edit",
            "source_pair_id": "43",
            "source_clip_id": sample.clip_id,
            "canonical_output_id": sample.ordinal,
            "source_window_seconds": [sample.start, sample.end],
            "window_alignment": sample.alignment,
            "action": sample.action,
            "strata": strata,
            "temporal_gap": {"start_frame": MASK_START_FRAME, "end_frame_exclusive": MASK_END_FRAME},
            "license": {"id": "CC-BY-NC-4.0", "commercial_use_permitted": False},
            "coverage_limitation": "single synchronized participant/scene/camera pair",
            "browser_delivery": {
                "container": "mp4",
                "video_codec": "h264",
                "codec_tag": "avc1",
                "profile": "High",
                "pixel_format": "yuv420p",
                "faststart": True,
                "input_crf": INPUT_CRF,
                "minimum_outside_gap_psnr_db": MIN_OUTSIDE_GAP_PSNR_DB,
            },
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def generate_validation(
    *, repository_root: Path, output_root: Path, ego_source: Path, exo_source: Path,
    annotation_path: Path, selection_path: Path, raw_manifest: dict[str, Any],
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    commit = resolve_clean_commit(repository_root)
    verified_sources = verify_raw_sources(
        raw_manifest, ego_source=ego_source, exo_source=exo_source,
        annotation_path=annotation_path,
    )
    selected = select_validation(load_windows(annotation_path), selection_path)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_root.name}-", dir=output_root.parent))
    records: list[dict[str, Any]] = []
    try:
        for item in selected:
            window: Window = item["window"]
            sample_root = temporary / window.sample_id
            reference_root = sample_root / "reference"
            reference_root.mkdir(parents=True)
            target = sample_root / "target_video.mp4"
            input_video = sample_root / "input_video.mp4"
            reference = reference_root / REFERENCE_NAME
            _extract_source(ego_source, target, window.start, crf=18)
            _make_masked_input(target, input_video)
            _extract_source(exo_source, reference, window.start, crf=18)
            prompt = PROMPT_TEMPLATE.format(action=window.action)
            (sample_root / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
            input_probe = probe_video(input_video)
            target_probe = probe_video(target)
            reference_probe = probe_video(reference)
            if input_probe != target_probe or target_probe["num_frames"] != FRAME_COUNT:
                raise RuntimeError(f"Input/Target synchronization differs: {window.sample_id}")
            if reference_probe["fps"] != FPS or reference_probe["num_frames"] != FRAME_COUNT:
                raise RuntimeError(f"Reference synchronization differs: {window.sample_id}")
            delivery = {
                "input": probe_browser_video(input_video),
                "target": probe_browser_video(target),
                "reference": probe_browser_video(reference),
            }
            for role, delivery_probe in delivery.items():
                try:
                    validate_browser_video_probe(delivery_probe)
                except ValueError as error:
                    raise RuntimeError(f"{role} browser delivery differs: {window.sample_id}") from error
            metadata = _metadata(
                sample=window, strata=item["strata"], commit=commit,
                input_probe=input_probe, target_probe=target_probe,
                reference_probe=reference_probe, reference_path=reference,
            )
            (sample_root / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            validate_sample_directory(sample_root, expected_commit=commit)
            records.append({
                "sample_id": window.sample_id,
                "clip_id": window.clip_id,
                "window_seconds": [window.start, window.end],
                "strata": item["strata"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            })
        os.replace(temporary, output_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "schema_version": "task-303-local-validation-run/1",
        "official": False,
        "producing_commit": commit,
        "candidate_count": 24,
        "formal_validation_count": len(records),
        "coverage_limitation": "all samples use synchronized source pair 43",
        "verified_sources": verified_sources,
        "samples": records,
    }
