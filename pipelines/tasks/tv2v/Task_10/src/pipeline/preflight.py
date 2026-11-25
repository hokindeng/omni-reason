"""Read-only exhaustive eligibility preflight for the frozen Task 10 slots."""

from __future__ import annotations

import configparser
import hashlib
import json
import tarfile
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image

from .config import DEFAULT_CONFIG
from .render import (
    IneligibleCandidateError,
    _box_canonical_frames,
    _canonicalize_tracks,
    _choose_wide_crop,
    _extract_video_frames,
    _require_soccertrack_window,
    _skillcorner_match_allowlist,
    _skillcorner_records,
    _skillcorner_tracking_window,
    _soccertrack_annotations,
    _soccertrack_source,
    _sportsmot_frame_number,
    probe_video,
)
from .render_spec import RENDER_SPEC_VERSION, render_spec_for_source
from .s3io import download_if_needed
from .sources import EXPECTED_PLAN_SHA256, PlannedCandidate


def _eligible_record(candidate: PlannedCandidate, **facts: Any) -> dict[str, Any]:
    return {
        "plan_index": candidate.plan_index,
        "source": candidate.source,
        "split": candidate.split,
        "unit_id": candidate.unit_id,
        "status": "eligible",
        **facts,
    }


def _excluded_record(
    candidate: PlannedCandidate, error: IneligibleCandidateError,
) -> dict[str, Any]:
    return {
        "plan_index": candidate.plan_index,
        "source": candidate.source,
        "split": candidate.split,
        "unit_id": candidate.unit_id,
        "status": "excluded",
        "reason": str(error),
    }


def _preflight_skillcorner(
    client, candidates: list[PlannedCandidate], cache_dir: Path,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    archive_path = download_if_needed(
        client, candidates[0].archive_uri, cache_dir / "skillcorner_opendata.tar.gz"
    )
    records: list[dict[str, Any]] = []
    with tarfile.open(archive_path, "r:gz") as archive:
        for candidate in candidates:
            try:
                fields = _skillcorner_match_allowlist(
                    archive, f"{candidate.member_prefix}/{candidate.unit_id}_match.json"
                )
                tracking = archive.extractfile(
                    f"{candidate.member_prefix}/{candidate.unit_id}_tracking_extrapolated.jsonl"
                )
                if tracking is None:
                    raise IneligibleCandidateError("missing SkillCorner tracking member")
                window = _skillcorner_tracking_window(tracking)
                frames = _skillcorner_records(
                    window, fields["pitch_length"], fields["pitch_width"]
                )
                _, identity = _canonicalize_tracks(
                    frames, render_spec_for_source(candidate.source, candidate.split)
                )
                records.append(_eligible_record(
                    candidate,
                    window_start_frame=int(window[0]["frame"]),
                    window_end_frame=(
                        int(window[0]["frame"]) + DEFAULT_CONFIG.max_frames - 1
                    ),
                    crop=None,
                    source_geometry={"width": DEFAULT_CONFIG.width, "height": 640},
                    readable_aligned_frames=DEFAULT_CONFIG.max_frames,
                    canonical_label_count=identity["label_count"],
                    assignment_digest=identity["assignment_digest"],
                ))
            except IneligibleCandidateError as error:
                records.append(_excluded_record(candidate, error))
            except (KeyError, ValueError, tarfile.TarError) as error:
                records.append(_excluded_record(
                    candidate,
                    IneligibleCandidateError(
                        f"missing or malformed SkillCorner source: {type(error).__name__}"
                    ),
                ))
    return records


def _preflight_soccertrack(
    client, candidates: list[PlannedCandidate], cache_dir: Path,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    records: list[dict[str, Any]] = []
    loaded: dict[
        tuple[str, str],
        tuple[Path, dict[int, list[dict[str, Any]]], dict[str, Any]],
    ] = {}
    load_errors: dict[tuple[str, str], IneligibleCandidateError] = {}
    for candidate in candidates:
        key = (candidate.split, candidate.unit_id)
        try:
            if key in load_errors:
                raise load_errors[key]
            if key not in loaded:
                source_video, annotation_text = _soccertrack_source(
                    client, candidate, cache_dir
                )
                annotations, _ = _soccertrack_annotations(annotation_text)
                media = probe_video(source_video)
                loaded[key] = (source_video, annotations, media)
            source_video, annotations, media = loaded[key]
            if candidate.window_start is None or candidate.window_end is None:
                raise IneligibleCandidateError("SoccerTrack plan lacks its frame window")
            _require_soccertrack_window(annotations, candidate.window_start)
            width = int(media["width"])
            height = int(media["height"])
            crop = None
            if candidate.split == "wide_view":
                crop = _choose_wide_crop(
                    annotations, candidate.window_start, width, height
                )
            elif candidate.split != "top_view":
                raise IneligibleCandidateError(
                    f"unsupported SoccerTrack split: {candidate.split}"
                )
            with tempfile.TemporaryDirectory(
                prefix="task10-preflight-soccertrack-"
            ) as temporary:
                _extract_video_frames(
                    source_video,
                    Path(temporary) / "frames",
                    start_frame=candidate.window_start,
                    crop=crop,
                )
            frames = _box_canonical_frames(
                annotations,
                width,
                height,
                start_frame=candidate.window_start,
                crop=crop,
            )
            _, identity = _canonicalize_tracks(
                frames, render_spec_for_source(candidate.source, candidate.split)
            )
            records.append(
                _eligible_record(
                    candidate,
                    window_start_frame=candidate.window_start,
                    window_end_frame=candidate.window_end,
                    readable_aligned_frames=DEFAULT_CONFIG.max_frames,
                    source_geometry={"width": width, "height": height},
                    crop=crop,
                    canonical_label_count=identity["label_count"],
                    assignment_digest=identity["assignment_digest"],
                )
            )
        except IneligibleCandidateError as error:
            if key not in loaded:
                load_errors.setdefault(key, error)
            records.append(_excluded_record(candidate, error))
        except (KeyError, UnicodeDecodeError, zipfile.BadZipFile, RuntimeError) as error:
            stable_error = IneligibleCandidateError(
                f"missing or unreadable SoccerTrack source: {type(error).__name__}"
            )
            if key not in loaded:
                load_errors.setdefault(key, stable_error)
            records.append(_excluded_record(candidate, stable_error))
    return records


def _preflight_sportsmot_split(
    client, candidates: list[PlannedCandidate], cache_dir: Path,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    archive_path = download_if_needed(
        client,
        candidates[0].archive_uri,
        cache_dir / f"sportsmot_{candidates[0].split}.tar",
    )
    records: list[dict[str, Any]] = []
    with tarfile.open(archive_path, mode="r:") as archive:
        members = {member.name: member for member in archive.getmembers()}
        for candidate in candidates:
            try:
                prefix = candidate.member_prefix
                image_names = sorted(
                    (
                        name for name, member in members.items()
                        if name.startswith(f"{prefix}/img1/") and member.isfile()
                        and _sportsmot_frame_number(name) is not None
                    ),
                    key=lambda name: _sportsmot_frame_number(name) or 0,
                )
                expected = list(range(1, DEFAULT_CONFIG.max_frames + 1))
                if len(image_names) != DEFAULT_CONFIG.max_frames or [
                    _sportsmot_frame_number(name) for name in image_names
                ] != expected:
                    raise IneligibleCandidateError("SportsMOT source lacks contiguous images 1..120")
                info = archive.extractfile(members[f"{prefix}/seqinfo.ini"])
                gt = archive.extractfile(members[f"{prefix}/gt/gt.txt"])
                if info is None or gt is None:
                    raise IneligibleCandidateError("missing SportsMOT GT or seqinfo")
                parser = configparser.ConfigParser()
                parser.read_string(info.read().decode("utf-8"))
                sequence = parser["Sequence"]
                width = int(sequence["imWidth"])
                height = int(sequence["imHeight"])
                if int(sequence["seqLength"]) < DEFAULT_CONFIG.max_frames:
                    raise IneligibleCandidateError("SportsMOT seqLength is shorter than 120")
                for name in image_names:
                    image_file = archive.extractfile(members[name])
                    if image_file is None:
                        raise IneligibleCandidateError("unreadable SportsMOT image member")
                    with Image.open(image_file) as image:
                        image.load()
                        if image.width != width or image.height != height:
                            raise IneligibleCandidateError("SportsMOT seqinfo geometry disagrees with image")
                annotations: dict[int, list[dict[str, Any]]] = {}
                for line in gt.read().decode("utf-8").splitlines():
                    fields = line.split(",")
                    if len(fields) < 6:
                        continue
                    frame_number = int(fields[0])
                    if not 1 <= frame_number <= DEFAULT_CONFIG.max_frames:
                        continue
                    x, y, box_width, box_height = (Decimal(value) for value in fields[2:6])
                    annotations.setdefault(frame_number, []).append({
                        "track_id": fields[1],
                        "team_id": "sportsmot",
                        "bbox": (x, y, box_width, box_height),
                        "is_ball": False,
                    })
                if any(frame not in annotations for frame in range(1, DEFAULT_CONFIG.max_frames + 1)):
                    raise IneligibleCandidateError("SportsMOT GT lacks one or more of frames 1..120")
                frames = _box_canonical_frames(annotations, width, height)
                _, identity = _canonicalize_tracks(
                    frames, render_spec_for_source(candidate.source, candidate.split)
                )
                records.append(_eligible_record(
                    candidate,
                    window_start_frame=1,
                    window_end_frame=DEFAULT_CONFIG.max_frames,
                    crop=None,
                    source_geometry={"width": width, "height": height},
                    readable_aligned_frames=DEFAULT_CONFIG.max_frames,
                    canonical_label_count=identity["label_count"],
                    assignment_digest=identity["assignment_digest"],
                ))
            except (KeyError, configparser.Error) as error:
                records.append(_excluded_record(
                    candidate, IneligibleCandidateError(f"missing or malformed SportsMOT metadata: {type(error).__name__}")
                ))
            except IneligibleCandidateError as error:
                records.append(_excluded_record(candidate, error))
    return records


def run_preflight(
    client,
    candidates: list[PlannedCandidate],
    cache_dir: Path,
    implementation_commit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect all planned units and freeze continuous eligible output identities."""
    grouped = {
        "skillcorner": [candidate for candidate in candidates if candidate.source == "skillcorner"],
        "soccertrack": [candidate for candidate in candidates if candidate.source == "soccertrack"],
        "sportsmot_train": [candidate for candidate in candidates if candidate.source == "sportsmot" and candidate.split == "train"],
        "sportsmot_val": [candidate for candidate in candidates if candidate.source == "sportsmot" and candidate.split == "val"],
    }
    records = _preflight_skillcorner(client, grouped["skillcorner"], cache_dir)
    records += _preflight_soccertrack(client, grouped["soccertrack"], cache_dir)
    records += _preflight_sportsmot_split(client, grouped["sportsmot_train"], cache_dir)
    records += _preflight_sportsmot_split(client, grouped["sportsmot_val"], cache_dir)
    records.sort(key=lambda record: record["plan_index"])
    if [record["plan_index"] for record in records] != list(range(len(candidates))):
        raise RuntimeError("preflight did not return every planned candidate exactly once")

    eligible_rows: list[dict[str, Any]] = []
    for record in records:
        if record["status"] != "eligible":
            continue
        output_index = len(eligible_rows)
        sample_id = DEFAULT_CONFIG.sample_id(output_index)
        record["output_index"] = output_index
        record["sample_id"] = sample_id
        eligible_rows.append(
            {
                "index": output_index,
                "plan_index": record["plan_index"],
                "source": record["source"],
                "split": record["split"],
                "unit_id": record["unit_id"],
                "window_start": record["window_start_frame"],
                "window_end": record["window_end_frame"],
                "crop": record["crop"],
                "source_geometry": record["source_geometry"],
                "canonical_label_count": record["canonical_label_count"],
                "assignment_digest": record["assignment_digest"],
                "sample_id": sample_id,
            }
        )
    eligible_payload = json.dumps(
        eligible_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    eligible_hash = hashlib.sha256(eligible_payload.encode("utf-8")).hexdigest()
    eligible_manifest = {
        "schema_version": "task10-eligible-manifest/1.0",
        "workflow": "engineering-workflow/2.0.4",
        "task": "Task_10_sports_analysis",
        "pipeline_version": DEFAULT_CONFIG.pipeline_version,
        "render_spec_version": RENDER_SPEC_VERSION,
        "candidate_plan_sha256": EXPECTED_PLAN_SHA256,
        "eligible_count": len(eligible_rows),
        "excluded_count": len(candidates) - len(eligible_rows),
        "eligible_list_sha256": eligible_hash,
        "candidates": eligible_rows,
    }
    status_counts = Counter(record["status"] for record in records)
    source_counts = {}
    for source in ("skillcorner", "soccertrack", "sportsmot"):
        counts = Counter(record["status"] for record in records if record["source"] == source)
        source_counts[source] = {
            "eligible": counts.get("eligible", 0),
            "excluded": counts.get("excluded", 0),
        }
    report = {
        "schema_version": "task10-eligibility-preflight/3.0",
        "workflow": "engineering-workflow/2.0.4",
        "task": "Task_10_sports_analysis",
        "implementation_commit": implementation_commit,
        "pipeline_version": DEFAULT_CONFIG.pipeline_version,
        "render_spec_version": RENDER_SPEC_VERSION,
        "render_specs": {
            f"{source}/{split}": render_spec_for_source(source, split)
            for source, split in (
                ("skillcorner", "matches"),
                ("soccertrack", "top_view"),
                ("soccertrack", "wide_view"),
                ("sportsmot", "train"),
                ("sportsmot", "val"),
            )
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "s3_mutation_performed": False,
        "candidate_plan_sha256": EXPECTED_PLAN_SHA256,
        "eligible_manifest_sha256": eligible_hash,
        "required_readable_annotation_aligned_frames": DEFAULT_CONFIG.max_frames,
        "summary": {
            "candidate_plan_units": len(candidates),
            "eligible": status_counts.get("eligible", 0),
            "excluded": status_counts.get("excluded", 0),
            "by_source": source_counts,
        },
        "candidates": records,
    }
    return report, eligible_manifest
