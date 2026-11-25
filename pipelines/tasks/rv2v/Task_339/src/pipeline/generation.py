"""Deterministic real-source generation for Task 339."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from core import compute_sample_fingerprint, validate_sample_directory

TASK_ID = "Task_339"
TASK_NAME = "reference_guided_robot_cycle_timing_normalization"
PIPELINE_NAME = "task339-robotwin-cycle-timing-normalization"
PIPELINE_VERSION = "1.5.0-full-semantic-max"
SOURCE_REVISION = "1287871839fae2296bc27b88a5457c3e1eba8e1f"
FPS = 30
REFERENCE_NAME = "reference_video.mp4"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repository_root,
        check=True, capture_output=True, text=True,
    ).stdout
    if status:
        raise RuntimeError("generation requires a clean Git worktree")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root,
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def sample_segment(start: int, end: int, count: int) -> list[int]:
    if count <= 0 or end < start:
        raise ValueError("invalid segment")
    if start == end:
        return [start] * count
    if count == 1:
        return [start]
    return [start + round(i * (end - start) / (count - 1)) for i in range(count)]


def build_mapping(record: dict[str, Any]) -> list[int]:
    boundaries = record["target_phase_boundaries"]
    output_lengths = record["input_phase_lengths"]
    if len(boundaries) != len(output_lengths) + 1:
        raise ValueError("phase boundary/length cardinality differs")
    if boundaries[0] != 0 or boundaries[-1] != record["target_frames"]:
        raise ValueError("target phase boundaries do not cover the episode")
    if sum(output_lengths) != record["target_frames"]:
        raise ValueError("Input phase lengths do not preserve total frames")
    mapping: list[int] = []
    pause_phase = record["pause_phase"]
    pause_frames = record["pause_frames"]
    for phase_index, output_count in enumerate(output_lengths):
        start = boundaries[phase_index]
        end = boundaries[phase_index + 1] - 1
        if phase_index == pause_phase:
            if not 1 <= pause_frames <= 30 or output_count <= pause_frames:
                raise ValueError("declared pause is invalid")
            mapping.extend(sample_segment(start, end - 1, output_count - pause_frames))
            mapping.extend([end] * pause_frames)
        else:
            mapping.extend(sample_segment(start, end, output_count))
    if len(mapping) != record["target_frames"]:
        raise ValueError("mapping does not preserve frame count")
    if mapping[0] != 0 or mapping[-1] != record["target_frames"] - 1:
        raise ValueError("mapping does not preserve endpoints")
    if any(left > right for left, right in zip(mapping, mapping[1:])):
        raise ValueError("mapping is not monotonic")
    if max(right - left for left, right in zip(mapping, mapping[1:])) > 2:
        raise ValueError("mapping source-step limit exceeded")
    return mapping


def load_selection(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("formal_validation")
    if payload.get("schema_version") not in {
        "task-339-full-scope-gate-b-selection/1",
        "task-339-full-scope-gate-b-selection/2",
        "task-339-full-scope-gate-b-selection/3",
        "task-339-full-scope-gate-b-selection/4",
        "task-339-full-scope-gate-b-selection/5",
    } or len(records) != 12:
        raise ValueError("full-scope Gate B selection must contain exactly twelve records")
    ordinals = [item["ordinal"] for item in records]
    if ordinals != list(range(1, 13)):
        raise ValueError("Gate B ordinals must be 1..12 in order")
    target_ids = [item["target_episode"] for item in records]
    if len(set(target_ids)) != 12:
        raise ValueError("Gate B targets must use twelve distinct episodes")
    task_blocks = [item["task_block"] for item in records]
    if len(set(task_blocks)) != 12 or any(not 0 <= item < 50 for item in task_blocks):
        raise ValueError("Gate B must use twelve distinct known task blocks")
    for item in records:
        if item["target_episode"] == item["reference_episode"]:
            raise ValueError("Target and Reference episode must differ")
        if item["target_episode"] // 550 != item["task_block"]:
            raise ValueError("Target episode differs from declared task block")
        if item["reference_episode"] // 550 != item["task_block"]:
            raise ValueError("Reference episode differs from declared task block")
        if payload["schema_version"].endswith(("/4", "/5")):
            quality = item.get("source_pair_quality") or {}
            screening = item.get("source_pair_screening") or {}
            expected_decision = (
                "PASS_AUTOMATED"
                if payload["schema_version"].endswith("/5")
                else "PASS"
            )
            if not (
                quality.get("pass") is True
                and screening.get("decision") == expected_decision
                and screening.get("major_action_sequence_matches") is True
                and screening.get("gratuitous_motion_observed") is False
                and screening.get("independent_extra_major_action_observed") is False
                and len(item.get("major_action_topology") or []) == 5
            ):
                raise ValueError("semantic source pair lacks topology clearance")
            if payload["schema_version"].endswith("/5") and not (
                isinstance(item.get("full_output_ordinal"), int)
                and item["strength_version"] == "semantic-full-max-v5"
                and item["source_pair_screening"].get("version") == "semantic-full-max-v5"
            ):
                raise ValueError("v5 record is not bound to the strict Full manifest")
        build_mapping(item)
    if payload["schema_version"].endswith("/5"):
        full_ordinals = [item["full_output_ordinal"] for item in records]
        if len(set(full_ordinals)) != 12 or not payload.get("full_manifest_digest"):
            raise ValueError("v5 formal Validation does not bind twelve unique Full units")
    return payload


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def _extract_frames(source: Path, destination: Path, start: float, count: int) -> None:
    destination.mkdir(parents=True)
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{start:.9f}", "-i", str(source), "-frames:v", str(count),
        "-fps_mode", "passthrough", str(destination / "%06d.png"),
    ])
    if len(list(destination.glob("*.png"))) != count:
        raise RuntimeError("source frame extraction count differs")


def _encode_frames(source_pattern: Path, destination: Path, count: int) -> None:
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-framerate", str(FPS), "-i", str(source_pattern), "-frames:v", str(count),
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-threads", "1", "-map_metadata", "-1", str(destination),
    ])


def probe_video(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=codec_name,codec_tag_string,profile,pix_fmt,width,height,r_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "num_frames": int(stream["nb_read_frames"]),
        "codec": stream.get("codec_name"),
        "codec_tag": stream.get("codec_tag_string"),
        "profile": stream.get("profile"),
        "pixel_format": stream.get("pix_fmt"),
    }


def _media_properties(probe: dict[str, Any]) -> dict[str, Any]:
    return {key: probe[key] for key in ("width", "height", "fps", "num_frames")}


def _sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def _phase_lengths(boundaries: list[int]) -> list[int]:
    return [right - left for left, right in zip(boundaries, boundaries[1:])]


def _phase_l1(left: list[int], right: list[int]) -> float:
    left_total, right_total = sum(left), sum(right)
    return sum(abs(a / left_total - b / right_total) for a, b in zip(left, right))


def _metadata(
    *, record: dict[str, Any], sample_id: str, commit: str, mapping: list[int],
    input_probe: dict[str, Any], target_probe: dict[str, Any], reference_probe: dict[str, Any],
    reference_path: Path, source_video: Path, selection_sha256: str,
    source_inventory_sha256: str,
) -> dict[str, Any]:
    target_lengths = _phase_lengths(record["target_phase_boundaries"])
    reference_lengths = _phase_lengths(record["reference_phase_boundaries"])
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": "lerobot/robotwin_unified",
            "split": f"train/task-block-{record['task_block']:02d}",
            "sample_id": f"target-episode-{record['target_episode']}",
            "uri": f"generator://lerobot/robotwin_unified/{SOURCE_REVISION}/episode/{record['target_episode']}",
        },
        "media": {
            "input": {"file": "input_video.mp4", **_media_properties(input_probe)},
            "target": {"file": "target_video.mp4", **_media_properties(target_probe)},
        },
        "reference": {
            "directory": "reference",
            "assets": [{
                "path": f"reference/{REFERENCE_NAME}",
                "mime_type": "video/mp4",
                "bytes": reference_path.stat().st_size,
                "sha256": sha256_file(reference_path),
                "properties": _media_properties(reference_probe),
            }],
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "relationship": "reference-guided-monotonic-retiming-edit",
            "source_revision": SOURCE_REVISION,
            "source_video_sha256": sha256_file(source_video),
            "source_inventory_sha256": source_inventory_sha256,
            "selection_sha256": selection_sha256,
            "camera_key": "observation.images.cam_high",
            "target_episode": record["target_episode"],
            "reference_episode": record["reference_episode"],
            "target_task_text": record["target_task_text"],
            "reference_task_text": record["reference_task_text"],
            "task_block": record["task_block"],
            "task_family_id": record["task_family_id"],
            "action_archetype": record["action_archetype"],
            "phase_labels": [f"action_progress_{index}" for index in range(1, 6)],
            "target_phase_boundaries": record["target_phase_boundaries"],
            "target_phase_lengths": target_lengths,
            "reference_phase_boundaries": record["reference_phase_boundaries"],
            "reference_phase_lengths": reference_lengths,
            "input_phase_lengths": record["input_phase_lengths"],
            "input_phase_boundaries": record.get("input_phase_boundaries"),
            "target_reference_phase_l1": round(_phase_l1(target_lengths, reference_lengths), 9),
            "input_reference_phase_l1": round(_phase_l1(record["input_phase_lengths"], reference_lengths), 9),
            "anomaly": record["anomaly"],
            "anomaly_description": record["anomaly_description"],
            "pause_phase": record["pause_phase"],
            "pause_frames": record["pause_frames"],
            "timing_distance_margin": round(
                _phase_l1(record["input_phase_lengths"], reference_lengths)
                - _phase_l1(target_lengths, reference_lengths),
                9,
            ),
            "maximum_phase_boundary_shift_frames": record.get(
                "maximum_phase_boundary_shift_frames"
            ),
            "review_focus_phase": record.get("review_focus_phase"),
            "review_focus_seconds": record.get("review_focus_seconds"),
            "strength_version": record.get("strength_version", "baseline-v1"),
            "primary_phase": record.get("primary_phase"),
            "compensating_phase": record.get("compensating_phase"),
            "primary_duration_ratio": record.get("primary_duration_ratio"),
            "cumulative_lead_lag_frames": record.get("cumulative_lead_lag_frames"),
            "major_action_topology": record.get("major_action_topology"),
            "source_pair_quality": record.get("source_pair_quality"),
            "source_pair_screening": record.get("source_pair_screening"),
            "source_index_map": mapping,
            "source_index_map_sha256": canonical_sha256(mapping),
            "mapping_contract": {
                "monotonic_non_decreasing": True,
                "first_source_index": 0,
                "last_source_index": record["target_frames"] - 1,
                "max_source_step": max(b - a for a, b in zip(mapping, mapping[1:])),
                "uses_interpolation": False,
            },
            "strata": record["strata"],
            "phase_anchor_contract": "five equal cumulative 14D action-progress segments with bounded minimum length",
            "license_evidence": "LeRobot documentation says Apache-2.0; fixed dataset revision has no card or license file",
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_delivery(probe: dict[str, Any], *, frames: int) -> None:
    if (
        probe["codec"] != "h264" or probe["codec_tag"] != "avc1"
        or probe["pixel_format"] != "yuv420p" or probe["fps"] != FPS
        or probe["num_frames"] != frames
    ):
        raise ValueError(f"browser media contract differs: {probe}")


def _resume(output_root: Path, commit: str, expected_count: int) -> Optional[dict[str, Any]]:
    if not output_root.exists():
        return None
    roots = sorted(item for item in output_root.iterdir() if item.is_dir())
    if len(roots) != expected_count:
        raise FileExistsError("existing output is partial or has unexpected entries")
    for root in roots:
        validate_sample_directory(root, expected_commit=commit)
    return {
        "schema_version": "task-339-full-scope-local-validation-run/1",
        "producing_commit": commit,
        "formal_validation_count": expected_count,
        "created_sample_count": 0,
        "resumed_sample_count": expected_count,
        "resume_verified": True,
    }


def generate_validation(
    *, repository_root: Path, task_root: Path, source_root: Path, output_root: Path,
    selection_path: Path, source_inventory_path: Path,
) -> dict[str, Any]:
    commit = resolve_clean_commit(repository_root)
    selection = load_selection(selection_path)
    expected_count = len(selection["formal_validation"])
    resumed = _resume(output_root, commit, expected_count)
    if resumed is not None:
        return resumed
    inventory = json.loads(source_inventory_path.read_text(encoding="utf-8"))
    inventory_by_path = {item["path"]: item for item in inventory["objects"]}
    verified_sources: dict[str, Path] = {}

    def resolve_source(relative: str) -> Path:
        if relative in verified_sources:
            return verified_sources[relative]
        record = inventory_by_path.get(relative)
        candidate = source_root / relative
        if record is None or not candidate.is_file() or candidate.stat().st_size != record["bytes"]:
            raise ValueError(f"source video size or inventory differs: {relative}")
        if sha256_file(candidate) != record["sha256"]:
            raise ValueError(f"source video SHA-256 differs: {relative}")
        verified_sources[relative] = candidate
        return candidate
    prompt_template = (task_root / "prompt_v1.txt").read_text(encoding="utf-8").strip()
    selection_sha256 = sha256_file(selection_path)
    source_inventory_sha256 = sha256_file(source_inventory_path)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_root.name}-", dir=output_root.parent))
    records: list[dict[str, Any]] = []
    try:
        for record in selection["formal_validation"]:
            target_source = resolve_source(record["target_video_file"])
            reference_source = resolve_source(record["reference_video_file"])
            sample_id = _sample_id(record["ordinal"])
            sample_root = temporary / sample_id
            reference_root = sample_root / "reference"
            reference_root.mkdir(parents=True)
            work_root = temporary / f".{sample_id}-work"
            target_frames = work_root / "target"
            reference_frames = work_root / "reference"
            input_frames = work_root / "input"
            _extract_frames(target_source, target_frames, record["target_start_seconds"], record["target_frames"])
            _extract_frames(reference_source, reference_frames, record["reference_start_seconds"], record["reference_frames"])
            input_frames.mkdir(parents=True)
            mapping = build_mapping(record)
            source_files = sorted(target_frames.glob("*.png"))
            for output_index, source_index in enumerate(mapping, 1):
                os.symlink(source_files[source_index].resolve(), input_frames / f"{output_index:06d}.png")
            target_path = sample_root / "target_video.mp4"
            input_path = sample_root / "input_video.mp4"
            reference_path = reference_root / REFERENCE_NAME
            _encode_frames(target_frames / "%06d.png", target_path, record["target_frames"])
            _encode_frames(input_frames / "%06d.png", input_path, record["target_frames"])
            _encode_frames(reference_frames / "%06d.png", reference_path, record["reference_frames"])
            shutil.rmtree(work_root)
            prompt = prompt_template.format(
                task_description=record["target_task_text"],
                anomaly_description=record["anomaly_description"],
            )
            (sample_root / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
            input_probe = probe_video(input_path)
            target_probe = probe_video(target_path)
            reference_probe = probe_video(reference_path)
            _validate_delivery(input_probe, frames=record["target_frames"])
            _validate_delivery(target_probe, frames=record["target_frames"])
            _validate_delivery(reference_probe, frames=record["reference_frames"])
            if _media_properties(input_probe) != _media_properties(target_probe):
                raise RuntimeError("Input/Target media properties differ")
            metadata = _metadata(
                record=record, sample_id=sample_id, commit=commit, mapping=mapping,
                input_probe=input_probe, target_probe=target_probe,
                reference_probe=reference_probe, reference_path=reference_path,
                source_video=target_source, selection_sha256=selection_sha256,
                source_inventory_sha256=source_inventory_sha256,
            )
            if metadata["optional"]["target_reference_phase_l1"] >= metadata["optional"]["input_reference_phase_l1"]:
                raise ValueError("Target is not closer to Reference timing than Input")
            (sample_root / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            validate_sample_directory(sample_root, expected_commit=commit)
            records.append({
                "sample_id": sample_id,
                "target_episode": record["target_episode"],
                "reference_episode": record["reference_episode"],
                "anomaly": record["anomaly"],
                "strata": record["strata"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            })
        os.replace(temporary, output_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "schema_version": "task-339-full-scope-local-validation-run/1",
        "producing_commit": commit,
        "candidate_source_episode_count": 27500,
        "formal_validation_count": expected_count,
        "created_sample_count": expected_count,
        "resumed_sample_count": 0,
        "resume_verified": False,
        "verified_source_video_count": len(verified_sources),
        "selection_sha256": selection_sha256,
        "source_inventory_sha256": source_inventory_sha256,
        "samples": records,
    }
