"""Independent package, media, analytic, and distribution audit."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from core.base import CANONICAL_FILES, canonical_json, sha256_bytes, sha256_file

from . import config
from .generator import reconstruct_candidate, validate_generated_sample
from .render import encoder_identity, write_video


def _ffprobe(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if not executable:
        raise RuntimeError("ffprobe is required for formal media audit")
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    video = [item for item in streams if item.get("codec_type") == "video"]
    audio = [item for item in streams if item.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"expected exactly one video stream and no audio: {path}")
    stream = video[0]
    if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
        raise ValueError(f"codec/pixel-format drift: {path}: {stream}")
    if (int(stream.get("width", 0)), int(stream.get("height", 0))) != (
        config.WIDTH,
        config.HEIGHT,
    ):
        raise ValueError(f"media dimensions drifted: {path}: {stream}")
    if stream.get("r_frame_rate") != f"{config.FPS}/1":
        raise ValueError(f"media FPS drifted: {path}: {stream.get('r_frame_rate')}")
    return {
        "codec_name": stream["codec_name"],
        "pixel_format": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": config.FPS,
        "num_frames": int(stream["nb_frames"]),
        "audio_stream_count": 0,
    }


def audit_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str,
    verify_reencode: bool = False,
) -> dict[str, Any]:
    path = Path(sample_dir)
    prefix = f"{config.TASK_ID}_{config.TASK_NAME}_"
    if not path.name.startswith(prefix) or len(path.name) != len(prefix) + 9:
        raise ValueError(f"noncanonical sample directory: {path.name}")
    candidate_index = int(path.name[-9:])
    result = validate_generated_sample(
        path,
        candidate_index=candidate_index,
        expected_commit=expected_commit,
        deep_media=True,
    )
    probes = {
        "input": _ffprobe(path / "input_video.mp4"),
        "target": _ffprobe(path / "target_video.mp4"),
    }
    if probes["input"]["num_frames"] != config.input_frame_count(
        config.candidate_plan(candidate_index)
    ):
        raise ValueError("ffprobe Input frame count disagrees with candidate contract")
    if probes["target"]["num_frames"] != config.target_frame_count(
        config.candidate_plan(candidate_index)
    ):
        raise ValueError("ffprobe Target frame count disagrees with candidate contract")

    reencode: dict[str, Any] = {"checked": False}
    if verify_reencode:
        _scene, bundle, _metadata = reconstruct_candidate(candidate_index, commit=expected_commit)
        with tempfile.TemporaryDirectory(prefix="task406-reencode-") as temporary_text:
            temporary = Path(temporary_text)
            observed: dict[str, str] = {}
            for role, frames in (
                ("input", bundle.input_frames),
                ("target", bundle.target_frames),
            ):
                generated = temporary / f"{role}_video.mp4"
                write_video(generated, frames)
                expected_hash = sha256_file(path / f"{role}_video.mp4")
                observed_hash = sha256_file(generated)
                if expected_hash != observed_hash:
                    raise ValueError(f"same-environment deterministic re-encode failed for {role}")
                observed[role] = observed_hash
        reencode = {"checked": True, "byte_identical": True, "sha256": observed}

    result["ffprobe"] = probes
    result["deterministic_reencode"] = reencode
    result["valid"] = True
    return result


def audit_output_root(
    output_root: str | Path,
    *,
    expected_commit: str,
    expected_count: int | None = None,
    reencode_sample_ids: set[str] | None = None,
    require_canonical_encoder: bool = False,
) -> dict[str, Any]:
    encoder = encoder_identity(require_canonical=require_canonical_encoder)
    root = Path(output_root)
    if not root.is_dir():
        raise ValueError(f"dataset root does not exist: {root}")
    unexpected_files = [item.name for item in root.iterdir() if item.is_file()]
    if unexpected_files:
        raise ValueError(f"dataset root contains unexpected files: {sorted(unexpected_files)}")
    sample_paths = sorted(item for item in root.iterdir() if item.is_dir())
    if not sample_paths:
        raise ValueError("dataset root contains no samples")
    if expected_count is not None and len(sample_paths) != expected_count:
        raise ValueError(
            f"sample count mismatch: expected {expected_count}, observed {len(sample_paths)}"
        )
    requested_reencodes = reencode_sample_ids or set()
    samples = [
        audit_sample(
            path,
            expected_commit=expected_commit,
            verify_reencode=path.name in requested_reencodes,
        )
        for path in sample_paths
    ]
    missing_reencodes = requested_reencodes - {item["sample_id"] for item in samples}
    if missing_reencodes:
        raise ValueError(f"requested re-encode samples are absent: {sorted(missing_reencodes)}")
    sample_ids = [str(item["sample_id"]) for item in samples]
    fingerprints = [str(item["sample_fingerprint"]) for item in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample IDs detected")
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate logical fingerprints detected")
    inventory = [
        {
            "sample_id": item["sample_id"],
            "file_sha256": item["file_sha256"],
            "payload_bytes": item["payload_bytes"],
        }
        for item in samples
    ]
    report = {
        "schema": "task406-output-audit/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "expected_commit": expected_commit,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * len(CANONICAL_FILES),
        "payload_bytes": sum(int(item["payload_bytes"]) for item in samples),
        "inventory_digest": sha256_bytes(canonical_json(inventory)),
        "unique_sample_id_count": len(set(sample_ids)),
        "unique_fingerprint_count": len(set(fingerprints)),
        "strata": {
            "fold_count": dict(
                sorted(Counter(str(item["fold_count"]) for item in samples).items())
            ),
            "punch_count": dict(
                sorted(Counter(str(item["punch_count"]) for item in samples).items())
            ),
            "terminal_fold_kind": dict(
                sorted(Counter(str(item["terminal_fold_kind"]) for item in samples).items())
            ),
            "penetration_mode": dict(
                sorted(Counter(str(item["penetration_mode"]) for item in samples).items())
            ),
            "palette": dict(sorted(Counter(str(item["palette"]) for item in samples).items())),
            "split": dict(sorted(Counter(str(item["split"]) for item in samples).items())),
        },
        "runtime_encoder_identity": encoder,
        "samples": samples,
        "valid": True,
    }
    if expected_count == config.MAX_CANDIDATES:
        plans = [config.candidate_plan(index) for index in range(config.MAX_CANDIDATES)]
        expected_strata = {
            "fold_count": dict(sorted(Counter(str(plan.fold_count) for plan in plans).items())),
            "punch_count": dict(sorted(Counter(str(plan.punch_count) for plan in plans).items())),
            "terminal_fold_kind": dict(
                sorted(Counter(plan.terminal_fold_kind for plan in plans).items())
            ),
            "penetration_mode": dict(
                sorted(Counter(plan.penetration_mode for plan in plans).items())
            ),
            "palette": dict(sorted(Counter(plan.palette.name for plan in plans).items())),
            "split": dict(sorted(Counter(plan.split for plan in plans).items())),
        }
        for dimension, expected in expected_strata.items():
            if report["strata"][dimension] != expected:
                raise ValueError(f"Full {dimension} distribution differs from frozen mapping")
        joint = Counter(
            (
                int(item["fold_count"]),
                int(item["punch_count"]),
                str(item["terminal_fold_kind"]),
                str(item["penetration_mode"]),
            )
            for item in samples
        )
        if len(joint) != config.JOINT_CELL_COUNT or Counter(joint.values()) != {
            139: 64,
            138: 8,
        }:
            raise ValueError("Full joint difficulty cells are not balanced at 138 or 139")
        report["full_distribution_exact"] = True
        report["full_joint_cell_count"] = len(joint)
        report["full_joint_cell_minimum"] = min(joint.values())
        report["full_joint_cell_maximum"] = max(joint.values())
    return report
