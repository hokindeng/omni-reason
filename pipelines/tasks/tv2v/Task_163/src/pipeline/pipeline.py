"""Deterministic VideoMatte240K foreground-to-alpha window pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

from core.base import TaskSample, probe_video, validate_sample, write_sample
from .config import PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_SHA256, RAW_URI, TASK_ID, TASK_NAME, WINDOW_FRAMES


VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi"}


@dataclass(frozen=True)
class Pair:
    split: str
    stem: str
    fgr_member: str
    pha_member: str
    num_frames: int
    fps: str
    width: int
    height: int


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    pair: Pair
    start_frame: int
    num_frames: int = WINDOW_FRAMES

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"


def _clean_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe TAR member: {name}")
    return path


def _pair_key(name: str) -> tuple[str, str, str] | None:
    path = _clean_member(name)
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        return None
    parts = list(path.parts)
    role_positions = [index for index, part in enumerate(parts) if part in {"fgr", "pha"}]
    if len(role_positions) != 1:
        return None
    role_index = role_positions[0]
    role = parts[role_index]
    split = next((part for part in parts[:role_index] if part in {"train", "test"}), "unknown")
    relative = PurePosixPath(*parts[role_index + 1 :]).with_suffix("").as_posix()
    return split, relative, role


def inventory_pairs(raw_tar: Path) -> tuple[list[Pair], list[dict[str, object]]]:
    grouped: dict[tuple[str, str], dict[str, str]] = {}
    with tarfile.open(raw_tar, "r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            key = _pair_key(member.name)
            if key:
                split, stem, role = key
                grouped.setdefault((split, stem), {})[role] = member.name
    missing = [key for key, roles in grouped.items() if set(roles) != {"fgr", "pha"}]
    if missing:
        raise ValueError(f"unpaired foreground/alpha members: {missing[:5]}")
    pairs: list[Pair] = []
    exclusions: list[dict[str, object]] = []
    with tarfile.open(raw_tar, "r:") as archive, tempfile.TemporaryDirectory(prefix="task163-inventory-") as tmp:
        temporary = Path(tmp)
        for index, ((split, stem), roles) in enumerate(sorted(grouped.items(), key=lambda item: ((0 if item[0][0] == "train" else 1), item[0][1].encode("utf-8")))):
            probes = {}
            for role in ("fgr", "pha"):
                source = archive.extractfile(roles[role])
                if source is None:
                    raise ValueError(f"cannot read TAR member: {roles[role]}")
                path = temporary / f"{index}-{role}{PurePosixPath(roles[role]).suffix}"
                with path.open("wb") as output:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                probes[role] = probe_video(path)
                path.unlink()
            fgr, pha = probes["fgr"], probes["pha"]
            mismatches = []
            for field in ("width", "height", "fps", "num_frames"):
                if fgr[field] != pha[field]:
                    mismatches.append({"field": field, "fgr": fgr[field], "pha": pha[field]})
            if mismatches:
                exclusions.append({
                    "split": split,
                    "stem": stem,
                    "reason": "source-pair-media-mismatch",
                    "mismatches": mismatches,
                })
                continue
            pairs.append(Pair(split, stem, roles["fgr"], roles["pha"], fgr["num_frames"], str(fgr["fps"]), fgr["width"], fgr["height"]))
    return pairs, exclusions


def build_candidates(pairs: Iterable[Pair]) -> list[Candidate]:
    result: list[Candidate] = []
    for pair in pairs:
        for start in range(0, pair.num_frames - WINDOW_FRAMES + 1, WINDOW_FRAMES):
            result.append(Candidate(len(result), pair, start))
    return result


def inventory_digest(pairs: Iterable[Pair]) -> str:
    payload = [pair.__dict__ for pair in pairs]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def _extract(archive: tarfile.TarFile, member: str, destination: Path) -> None:
    source = archive.extractfile(member)
    if source is None:
        raise ValueError(f"cannot extract {member}")
    with destination.open("wb") as output:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)


def _background(candidate: Candidate) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    digest = hashlib.sha256(candidate.sample_id.encode("utf-8")).digest()
    first = tuple(32 + value % 160 for value in digest[:3])
    second = tuple(64 + value % 160 for value in digest[3:6])
    return first, second


def _encode_input(
    foreground: Path,
    alpha: Path,
    destination: Path,
    candidate: Candidate,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    first, second = _background(candidate)
    width, height = candidate.pair.width, candidate.pair.height
    background = (
        f"nullsrc=s={width}x{height}:r={candidate.pair.fps},"
        f"geq=r='{first[0]}+({second[0]}-{first[0]})*X/W':"
        f"g='{first[1]}+({second[1]}-{first[1]})*Y/H':"
        f"b='{first[2]}+({second[2]}-{first[2]})*(X/W+Y/H)/2'"
    )
    start = candidate.start_frame
    end = start + candidate.num_frames - 1
    graph = (
        f"[0:v]select='between(n,{start},{end})',setpts=N/FRAME_RATE/TB[fg];"
        f"[1:v]select='between(n,{start},{end})',setpts=N/FRAME_RATE/TB,format=gray[a];"
        "[fg][a]alphamerge[rgba];"
        f"[2:v]trim=end_frame={candidate.num_frames},setpts=N/FRAME_RATE/TB[bg];"
        "[bg][rgba]overlay=shortest=1,format=yuv420p[out]"
    )
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(foreground), "-i", str(alpha),
        "-f", "lavfi", "-i", background, "-filter_complex", graph, "-map", "[out]", "-an",
        "-frames:v", str(candidate.num_frames), "-c:v", "libx264", "-preset", "medium",
        "-crf", "10", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-y", str(destination),
    ]
    subprocess.run(command, check=True)
    return first, second


def _encode_target(source: Path, destination: Path, start: int, frames: int) -> None:
    filters = [f"select='between(n,{start},{start + frames - 1})'", "setpts=N/FRAME_RATE/TB"]
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-an",
        "-vf", ",".join(filters), "-frames:v", str(frames), "-c:v", "libx264",
        "-preset", "medium", "-crf", "0", "-threads", "1", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-y", str(destination),
    ]
    subprocess.run(command, check=True)


def generate(
    raw_tar: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None,
    inventory_path: Path | None = None,
    verify_raw_sha: bool = True,
    ordinals: list[int] | None = None,
) -> dict[str, object]:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    observed_raw_sha = file_sha256(raw_tar) if verify_raw_sha else None
    if observed_raw_sha is not None and observed_raw_sha != RAW_SHA256:
        raise ValueError(f"Raw SHA-256 mismatch: {observed_raw_sha}")
    pairs, exclusions = inventory_pairs(raw_tar)
    candidates = build_candidates(pairs)
    if ordinals is not None:
        if len(set(ordinals)) != len(ordinals) or any(value < 0 or value >= len(candidates) for value in ordinals):
            raise ValueError("validation ordinals must be unique existing candidate ordinals")
        selected = [candidates[value] for value in ordinals]
    else:
        selected = candidates if num_samples is None else candidates[:num_samples]
    digest = inventory_digest(pairs)
    if inventory_path:
        inventory_path.parent.mkdir(parents=True, exist_ok=True)
        inventory_path.write_text(json.dumps({"raw_sha256": observed_raw_sha or "smoke-test-skipped", "accepted_pair_count": len(pairs), "excluded_pair_count": len(exclusions), "candidate_count": len(candidates), "inventory_sha256": digest, "exclusions": exclusions, "pairs": [pair.__dict__ for pair in pairs]}, indent=2) + "\n")
    written = skipped = 0
    with tarfile.open(raw_tar, "r:") as archive, tempfile.TemporaryDirectory(prefix="task163-generate-") as tmp:
        temporary = Path(tmp)
        active_key = None
        fgr_source = pha_source = None
        for candidate in selected:
            existing = output_root / candidate.sample_id
            if existing.exists():
                validate_sample(existing, expected_commit=commit)
                skipped += 1
                continue
            key = (candidate.pair.split, candidate.pair.stem)
            if key != active_key:
                for path in (fgr_source, pha_source):
                    if path:
                        path.unlink(missing_ok=True)
                suffix_fgr = PurePosixPath(candidate.pair.fgr_member).suffix
                suffix_pha = PurePosixPath(candidate.pair.pha_member).suffix
                fgr_source = temporary / f"source-fgr{suffix_fgr}"
                pha_source = temporary / f"source-pha{suffix_pha}"
                _extract(archive, candidate.pair.fgr_member, fgr_source)
                _extract(archive, candidate.pair.pha_member, pha_source)
                active_key = key
            input_path = temporary / "input.mp4"
            target_path = temporary / "target.mp4"
            background_first, background_second = _encode_input(
                fgr_source,
                pha_source,
                input_path,
                candidate,
            )
            _encode_target(pha_source, target_path, candidate.start_frame, candidate.num_frames)
            source_id = f"{candidate.pair.split}/{candidate.pair.stem}#frames={candidate.start_frame}:{candidate.start_frame + candidate.num_frames}"
            sample = TaskSample(
                sample_id=candidate.sample_id,
                input_video=input_path,
                target_video=target_path,
                prompt=PROMPT,
                task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                source={"dataset": "VideoMatte240K", "split": candidate.pair.split, "sample_id": source_id, "uri": RAW_URI},
                pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                optional={"clip_stem": candidate.pair.stem, "start_frame": candidate.start_frame, "num_frames": candidate.num_frames, "background_gradient_rgb": [list(background_first), list(background_second)], "source_inventory_sha256": digest},
            )
            disposition, _ = write_sample(sample, output_root)
            written += disposition == "written"
            skipped += disposition == "skipped"
    return {"accepted_pair_count": len(pairs), "excluded_pair_count": len(exclusions), "candidate_count": len(candidates), "selected_count": len(selected), "written": written, "skipped": skipped, "inventory_sha256": digest}
