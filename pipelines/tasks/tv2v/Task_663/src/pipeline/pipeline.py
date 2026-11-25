"""BridgeData scripted trajectory gap-completion generator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    CONFIG, GAP_END_FRACTION, GAP_START_FRACTION, PILOT_SAMPLE_COUNT, RAW_URI,
    RAW_VERSION_ID, TASK_ID, TASK_NAME, VERSION,
)
from .media import audit_pair, copy_video, encode_pair
from .sources import BridgeDataArchive, canonical, select_candidates


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prompt(gap_start: int, gap_end: int) -> str:
    return (
        f"Reconstruct the true robot manipulation in primary camera images0 for missing frames "
        f"{gap_start} through {gap_end - 1} (0-indexed). The missing interval is shown as "
        f"neutral gray. Keep every other frame unchanged."
    )


def _sample_id(candidate: dict) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate['ordinal'] + 1:09d}"


def _payload_hashes(directory: Path) -> dict[str, str]:
    return {item.name: sha(item) for item in sorted(directory.iterdir()) if item.is_file()}


def validate_existing(candidate: dict, destination: Path, commit: str) -> dict:
    files = {item.name for item in destination.iterdir() if item.is_file()}
    if files != {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
        raise ValueError(f"existing sample file-set collision: {destination.name}")
    count = candidate["frame_count"]
    gap_start = math.floor(GAP_START_FRACTION * count)
    gap_end = math.ceil(GAP_END_FRACTION * count)
    prompt = _prompt(gap_start, gap_end)
    if (destination / "prompt.txt").read_text(encoding="utf-8") != prompt:
        raise ValueError(f"existing prompt collision: {destination.name}")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=destination.name, expected_commit=commit, require_1_2=True)
    expected_optional = {
        "source_archive_version_id": RAW_VERSION_ID,
        "source_trajectory_prefix": candidate["prefix"],
        "source_skill_family": candidate["family"],
        "source_collection": candidate["collection"],
        "source_trajectory_group": candidate["trajectory_group"],
        "source_trajectory": candidate["trajectory"],
        "source_camera": "images0", "source_frame_members_sha256": candidate["frame_members_sha256"],
        "candidate_ordinal": candidate["ordinal"],
        "gap_start_frame": gap_start, "gap_end_frame_exclusive": gap_end,
        "input_corruption": "neutral-gray replacement",
        "prompt_provenance": "deterministic task instruction; no publisher language claim",
        "encoding": "libx264 QP18 all-intra yuv420p 5fps no audio",
    }
    if metadata["optional"] != expected_optional:
        raise ValueError(f"existing metadata identity collision: {destination.name}")
    qc = audit_pair(destination / "input_video.mp4", destination / "target_video.mp4", gap_start, gap_end)
    expected_media = {
        role: {
            "file": f"{role}_video.mp4", "width": qc["width"], "height": qc["height"],
            "fps": qc["fps"], "num_frames": qc["num_frames"],
        }
        for role in ("input", "target")
    }
    if metadata["media"] != expected_media:
        raise ValueError(f"existing media metadata collision: {destination.name}")
    hashes = _payload_hashes(destination)
    return {
        "sample_id": destination.name, "candidate_ordinal": candidate["ordinal"],
        "source_prefix": candidate["prefix"], "skill_family": candidate["family"],
        "frame_count": count, "disposition": "reused", "payload_hashes": hashes,
        "payload_bytes": sum((destination / name).stat().st_size for name in hashes), "qc": qc,
    }


def produce(candidate: dict, archive: BridgeDataArchive, output: Path, commit: str) -> dict:
    sample_id = _sample_id(candidate)
    destination = output / sample_id
    if destination.exists():
        return validate_existing(candidate, destination, commit)
    with tempfile.TemporaryDirectory(prefix=".task663-", dir=output) as temporary:
        scratch = Path(temporary)
        frames = archive.extract_frames(candidate)
        count = len(frames)
        if count != candidate["frame_count"]:
            raise ValueError("extracted frame count drift")
        gap_start = math.floor(GAP_START_FRACTION * count)
        gap_end = math.ceil(GAP_END_FRACTION * count)
        input_video, target_video = encode_pair(frames, gap_start, gap_end, scratch)
        qc = audit_pair(input_video, target_video, gap_start, gap_end)
        payload = scratch / "payload"
        payload.mkdir()
        copy_video(input_video, payload / "input_video.mp4")
        copy_video(target_video, payload / "target_video.mp4")
        prompt = _prompt(gap_start, gap_end)
        (payload / "prompt.txt").write_text(prompt, encoding="utf-8")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "BridgeData V2 scripted", "split": "scripted",
                "sample_id": candidate["prefix"], "uri": RAW_URI,
            },
            "media": {
                role: {
                    "file": f"{role}_video.mp4", "width": qc["width"],
                    "height": qc["height"], "fps": qc["fps"], "num_frames": qc["num_frames"],
                }
                for role in ("input", "target")
            },
            "pipeline": {"name": TASK_NAME, "version": VERSION, "commit": commit},
            "optional": {
                "source_archive_version_id": RAW_VERSION_ID,
                "source_trajectory_prefix": candidate["prefix"],
                "source_skill_family": candidate["family"],
                "source_collection": candidate["collection"],
                "source_trajectory_group": candidate["trajectory_group"],
                "source_trajectory": candidate["trajectory"],
                "source_camera": "images0", "source_frame_members_sha256": candidate["frame_members_sha256"],
                "candidate_ordinal": candidate["ordinal"],
                "gap_start_frame": gap_start, "gap_end_frame_exclusive": gap_end,
                "input_corruption": "neutral-gray replacement",
                "prompt_provenance": "deterministic task instruction; no publisher language claim",
                "encoding": "libx264 QP18 all-intra yuv420p 5fps no audio",
            },
            "identity": {},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
        (payload / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        hashes = _payload_hashes(payload)
        if set(hashes) != {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
            raise ValueError("sample does not contain exactly the canonical four files")
        os.rename(payload, destination)
        disposition = "created"
        return {
            "sample_id": sample_id, "candidate_ordinal": candidate["ordinal"],
            "source_prefix": candidate["prefix"], "skill_family": candidate["family"],
            "frame_count": count, "disposition": disposition,
            "payload_hashes": hashes, "payload_bytes": sum((destination / name).stat().st_size for name in hashes),
            "qc": qc,
        }


def generate(args, repository: str | Path) -> dict:
    commit = resolve_clean_commit(repository)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < 5 * 1024**3:
        raise RuntimeError("disk safety reserve below 5 GiB")
    archive = BridgeDataArchive(args.cache_root)
    index = archive.build_index(args.index)
    selected = select_candidates(
        index, pilot=args.pilot, ordinals=args.candidate_ordinal, limit=args.num_samples,
    )
    started = time.monotonic()
    samples = []
    quarantine = []
    for candidate in selected:
        if args.deadline_epoch and time.time() > args.deadline_epoch - 60:
            raise RuntimeError("hard deadline approaching")
        try:
            result = produce(candidate, archive, output, commit)
            samples.append(result)
            print(json.dumps({"sample_id": result["sample_id"], "status": result["disposition"]}), flush=True)
        except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if "collision" in str(exc) or "identity drift" in str(exc):
                raise
            quarantine.append({
                "candidate_ordinal": candidate["ordinal"], "source_prefix": candidate["prefix"],
                "reason": str(exc)[:500],
            })
            print(json.dumps({"candidate_ordinal": candidate["ordinal"], "quarantined": str(exc)[:300]}), flush=True)
        report = {
            "schema": "task663-generation-audit/1", "commit": commit, "config": CONFIG,
            "raw": index["raw"], "source_index_sha256": sha(args.index),
            "central_directory_sha256": index["central_directory_sha256"],
            "source_population": {
                "trajectory_count": index["trajectory_count"], "eligible_count": index["eligible_count"],
                "blocked_count": len(index["blocked"]), "images0_file_count": index["images0_file_count"],
                "skill_family_count": index["skill_family_count"],
            },
            "selected_ordinals": [row["ordinal"] for row in selected],
            "samples": samples, "quarantine": quarantine,
            "elapsed_seconds": time.monotonic() - started,
            "complete": len(samples) + len(quarantine) == len(selected),
        }
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not samples:
        raise ValueError("no valid sample generated")
    if args.pilot and (len(selected) != PILOT_SAMPLE_COUNT or len(samples) != PILOT_SAMPLE_COUNT):
        raise ValueError("Gate B pilot must contain exactly eight valid samples")
    return report
