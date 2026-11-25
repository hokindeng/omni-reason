"""Manifest loading, exact two-second window expansion, and generation."""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import boto3
import rarfile
from core.base import sample_fingerprint, write_metadata

from .config import (
    PIPELINE_VERSION,
    PROMPT,
    REPLACEMENT_RATIO,
    TASK_ID,
    TASK_NAME,
    freeze_intervals,
    window_frames,
)
from .video import probe, raw_yuv420_frames, render, render_frozen_intervals


@dataclass(frozen=True)
class Candidate:
    dataset: str; split: str; source_id: str; source_uri: str; local_path: Path
    correlation_unit: str; start: int; frames: int; freeze_intervals: tuple[tuple[int, int], ...]; index: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_archive_member(archive_path: Path, member: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive, archive.open(member) as source, output.open("wb") as target:
            shutil.copyfileobj(source, target)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as archive:
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"archive member is not a file: {member}")
            with source, output.open("wb") as target:
                shutil.copyfileobj(source, target)
    elif rarfile.is_rarfile(archive_path):
        with rarfile.RarFile(archive_path) as archive, archive.open(member) as source, output.open("wb") as target:
            shutil.copyfileobj(source, target)
    else:
        raise ValueError(f"unsupported archive for member: {archive_path}")


def _materialize_source(row: dict[str, object], cache_root: Path) -> Path:
    """Fetch one exact S3 object/version and optionally extract its bound member."""
    uri = str(row["source_uri"])
    parsed = urlsplit(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"source_uri must be an s3 URI: {uri}")
    query = parse_qs(parsed.query)
    version_id = query.get("versionId", [None])[0]
    if not version_id:
        raise ValueError(f"source_uri must bind VersionId: {uri}")
    expected_sha = str(row.get("object_sha256", row.get("sha256", "")))
    if len(expected_sha) != 64:
        raise ValueError(f"source row must bind sha256: {uri}")
    object_id = hashlib.sha256(f"{parsed.netloc}/{parsed.path}?versionId={version_id}".encode()).hexdigest()
    suffix = Path(parsed.path).suffix or ".object"
    object_path = cache_root / "objects" / f"{object_id}{suffix}"
    object_path.parent.mkdir(parents=True, exist_ok=True)
    if not object_path.exists() or _sha256(object_path) != expected_sha:
        temporary = object_path.with_suffix(object_path.suffix + ".partial")
        boto3.client("s3", region_name="us-east-2").download_file(
            parsed.netloc, parsed.path.lstrip("/"), str(temporary), ExtraArgs={"VersionId": version_id}
        )
        if _sha256(temporary) != expected_sha:
            raise ValueError(f"downloaded source SHA-256 mismatch: {uri}")
        temporary.replace(object_path)
    member_chain = [value for value in unquote(parsed.fragment).split("!") if value]
    if not member_chain:
        return object_path
    member_sha = str(row.get("member_sha256", ""))
    if len(member_sha) != 64:
        raise ValueError(f"archive-member source row must bind member_sha256: {uri}")
    member_id = hashlib.sha256(f"{object_id}#{'!'.join(member_chain)}".encode()).hexdigest()
    member_path = cache_root / "members" / member_id / Path(member_chain[-1]).name
    if member_path.exists() and _sha256(member_path) == member_sha:
        return member_path
    current_archive = object_path
    for index, member in enumerate(member_chain):
        output = member_path if index == len(member_chain) - 1 else member_path.parent / f"nested-{index}-{Path(member).name}"
        temporary = output.with_suffix(output.suffix + ".partial")
        _extract_archive_member(current_archive, member, temporary)
        temporary.replace(output)
        current_archive = output
    if _sha256(member_path) != member_sha:
        raise ValueError(f"archive member SHA-256 mismatch: {uri}")
    return member_path


def load_candidates(manifest: Path, cache_root: Path) -> list[Candidate]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda x: (x["dataset"], x["split"], x["source_id"], x["source_uri"]))
    pending = []
    for row in rows:
        if "local_path" in row:
            raise ValueError("sealed manifests must not contain runtime-only local_path")
        path = _materialize_source(row, cache_root); info = probe(path); start = 0
        count = window_frames(float(info.fps), info.frames)
        while count and start + count <= info.frames:
            pending.append((row, path, start, count, freeze_intervals(count)))
            start += count
    return [Candidate(r["dataset"],r["split"],r["source_id"],r["source_uri"],p,r["correlation_unit"],s,n,intervals,i) for i,(r,p,s,n,intervals) in enumerate(pending)]


def load_publish_candidates(
    manifest: Path,
    cache_root: Path,
    selected_ranks: set[int] | None = None,
) -> list[Candidate]:
    """Load an exact audited window allowlist and assign continuous publish IDs."""
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("publish manifest must contain at least one accepted window")
    ranks = [row.get("selection_rank") for row in rows]
    if any(not isinstance(rank, int) or isinstance(rank, bool) for rank in ranks) or ranks != list(range(len(rows))):
        raise ValueError("publish manifest selection_rank must be ordered and continuous from zero")
    audit_digests = {str(row.get("capacity_audit_sha256", "")) for row in rows}
    if len(audit_digests) != 1 or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in audit_digests):
        raise ValueError("publish manifest must bind one 64-character capacity_audit_sha256")

    candidates: list[Candidate] = []
    seen_windows: set[tuple[str, int, int]] = set()
    materialized: dict[str, tuple[Path, object]] = {}
    source_bindings: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        if row.get("decision") != "publish":
            raise ValueError("publish manifest rows must have decision=publish")
        if "local_path" in row:
            raise ValueError("sealed manifests must not contain runtime-only local_path")
        uri = str(row["source_uri"])
        binding = (
            str(row.get("object_sha256", row.get("sha256", ""))),
            str(row.get("member_sha256", "")),
            str(row.get("correlation_unit", "")),
        )
        if uri in source_bindings and source_bindings[uri] != binding:
            raise ValueError(f"conflicting immutable source binding in publish manifest: {uri}")
        source_bindings[uri] = binding
        start = row.get("start_frame")
        end = row.get("end_frame")
        if not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int) or isinstance(end, bool):
            raise TypeError("publish window boundaries must be integers")
        identity = (uri, start, end)
        if identity in seen_windows:
            raise ValueError(f"duplicate publish window: {uri} [{start},{end})")
        seen_windows.add(identity)
        if selected_ranks is not None and int(row["selection_rank"]) not in selected_ranks:
            continue
        if uri not in materialized:
            path = _materialize_source(row, cache_root)
            materialized[uri] = (path, probe(path))
        path, info = materialized[uri]
        count = window_frames(float(info.fps), info.frames)
        if count == 0 or start < 0 or end - start != count or end > info.frames or start % count:
            raise ValueError(f"publish window is not one aligned complete two-second window: {uri} [{start},{end})")
        candidates.append(Candidate(
            str(row["dataset"]), str(row["split"]), str(row["source_id"]), uri, path,
            str(row["correlation_unit"]), start, count, freeze_intervals(count), int(row["selection_rank"]),
        ))
    return candidates


def generate(candidate: Candidate, output_root: Path, commit: str) -> dict[str, object]:
    destination = output_root / candidate.sample_id
    task={"id":TASK_ID,"name":TASK_NAME,"modality":"v2v"}
    source={"dataset":candidate.dataset,"split":candidate.split,"sample_id":candidate.source_id,"uri":candidate.source_uri}
    end = candidate.start + candidate.frames
    intervals = [{"start_frame":start,"end_frame":stop,"hold_frame":start-1} for start,stop in candidate.freeze_intervals]
    frozen_count = sum(stop - start for start, stop in candidate.freeze_intervals)
    actual_ratio = frozen_count / candidate.frames
    optional={"correlation_unit":candidate.correlation_unit,"source_window":{"start_frame":candidate.start,"end_frame":end,"duration_seconds":2.0},"target_replacement_ratio":REPLACEMENT_RATIO,"frozen_frame_count":frozen_count,"actual_replacement_ratio":actual_ratio,"freeze_intervals":intervals,"freeze_strategy":"previous-frame-hold"}
    expected_fingerprint = sample_fingerprint(task, source, optional)
    if destination.exists():
        required = {"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}
        if {p.name for p in destination.iterdir()} == required:
            _verify_existing(destination, candidate, commit, expected_fingerprint)
            return {"sample_id":candidate.sample_id,"status":"verified-existing"}
        raise FileExistsError(f"incomplete or extra-file destination: {destination}")
    destination.mkdir(parents=True)
    info = probe(candidate.local_path)
    target = render(candidate.local_path,destination/"target_video.mp4",candidate.start,end,info)
    input_info = render_frozen_intervals(candidate.local_path,destination/"input_video.mp4",candidate.start,end,candidate.freeze_intervals,info)
    target_frames = raw_yuv420_frames(destination/"target_video.mp4", target)
    input_frames = raw_yuv420_frames(destination/"input_video.mp4", input_info)
    frozen_positions = {frame for start,stop in candidate.freeze_intervals for frame in range(start,stop)}
    for frame in range(candidate.frames):
        expected_index = next(start-1 for start,stop in candidate.freeze_intervals if start <= frame < stop) if frame in frozen_positions else frame
        delta = abs(input_frames[frame].astype("int16") - target_frames[expected_index].astype("int16"))
        if int(delta.max(initial=0)) > 1:
            raise ValueError(f"Input frame relationship mismatch at frame {frame}")
    (destination/"prompt.txt").write_text(PROMPT,encoding="utf-8")
    media={"input":{"file":"input_video.mp4","width":input_info.width,"height":input_info.height,"fps":float(input_info.fps),"num_frames":input_info.frames},"target":{"file":"target_video.mp4","width":target.width,"height":target.height,"fps":float(target.fps),"num_frames":target.frames}}
    write_metadata(destination/"metadata.json",sample_id=candidate.sample_id,task=task,source=source,media=media,pipeline={"name":f"{TASK_ID}_{TASK_NAME}_data-pipeline","version":PIPELINE_VERSION,"commit":commit},optional=optional)
    return {"sample_id":candidate.sample_id,"status":"generated","target_replacement_ratio":REPLACEMENT_RATIO,"actual_replacement_ratio":actual_ratio,"frozen_frame_count":frozen_count,"freeze_intervals":intervals,"frames":candidate.frames}


def _verify_existing(destination: Path, candidate: Candidate, commit: str, expected_fingerprint: str) -> None:
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("identity", {}).get("sample_fingerprint") != expected_fingerprint:
        raise FileExistsError(f"existing sample identity mismatch: {destination}")
    if (destination / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
        raise FileExistsError(f"existing prompt mismatch: {destination}")
    pipeline = metadata.get("pipeline", {})
    if pipeline.get("version") != PIPELINE_VERSION or pipeline.get("commit") != commit:
        raise FileExistsError(f"existing pipeline provenance mismatch: {destination}")
    input_info = probe(destination / "input_video.mp4")
    target_info = probe(destination / "target_video.mp4")
    if input_info != target_info or input_info.frames != candidate.frames:
        raise FileExistsError(f"existing media properties mismatch: {destination}")
    target_frames = raw_yuv420_frames(destination / "target_video.mp4", target_info)
    input_frames = raw_yuv420_frames(destination / "input_video.mp4", input_info)
    frozen_positions = {frame for start, stop in candidate.freeze_intervals for frame in range(start, stop)}
    for frame in range(candidate.frames):
        expected_index = next(start - 1 for start, stop in candidate.freeze_intervals if start <= frame < stop) if frame in frozen_positions else frame
        delta = abs(input_frames[frame].astype("int16") - target_frames[expected_index].astype("int16"))
        if int(delta.max(initial=0)) > 1:
            raise FileExistsError(f"existing Input/Target relationship mismatch at frame {frame}: {destination}")
    verification_target = candidate.local_path.parent / ".task91-resume-verification" / f"{candidate.sample_id}.mp4"
    expected_info = render(
        candidate.local_path,
        verification_target,
        candidate.start,
        candidate.start + candidate.frames,
        probe(candidate.local_path),
    )
    expected_frames = raw_yuv420_frames(verification_target, expected_info)
    target_delta = abs(target_frames.astype("int16") - expected_frames.astype("int16"))
    if int(target_delta.max(initial=0)) > 1:
        raise FileExistsError(f"existing Target/source relationship mismatch: {destination}")
