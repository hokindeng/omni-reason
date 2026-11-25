"""Generate deterministic Task 615 four-file samples from a frozen census.

This module has no download, upload, cloud, or publication capability.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from core import TaskSample, sha256_file, validate_sample, write_sample

from .config import (
    ARCHIVES,
    CENSUS_SCHEMA,
    DATASET_NAME,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    DEFAULT_CONFIG,
    PIPELINE_VERSION,
    RAW_PREFIX,
    SELECTION_RULE,
    SOURCE_COLLECTIONS,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
    prompt_for_variant,
)
from .source import validate_source_inventory
from .transform import (
    audit_gamma_pair,
    extract_member,
    ffmpeg_identity,
    render_pair,
)


class PipelineError(RuntimeError):
    pass


@dataclass(frozen=True)
class GenerateOptions:
    raw_root: Path
    output_root: Path
    expected_commit: str
    source_inventory: Path | None = None
    num_samples: int | None = None
    ordinals: tuple[int, ...] = ()
    formal: bool = False
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    config: PipelineConfig = DEFAULT_CONFIG

    def __post_init__(self) -> None:
        if len(self.expected_commit) != 40 or any(
            character not in "0123456789abcdef" for character in self.expected_commit
        ):
            raise PipelineError("expected_commit must be a full lowercase Git SHA")
        if self.num_samples is not None and self.num_samples <= 0:
            raise PipelineError("num_samples must be positive")
        if self.num_samples is not None and self.ordinals:
            raise PipelineError("num_samples and ordinals are mutually exclusive")
        if len(set(self.ordinals)) != len(self.ordinals) or any(
            ordinal < 0 for ordinal in self.ordinals
        ):
            raise PipelineError("ordinals must be unique non-negative integers")
        self.config.validate()


def load_census(path: Path, *, formal: bool, config: PipelineConfig) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != CENSUS_SCHEMA:
        raise PipelineError(f"census must use {CENSUS_SCHEMA}")
    if payload.get("selection_rule") != SELECTION_RULE:
        raise PipelineError("census selection rule changed")
    dataset = payload.get("dataset", {})
    if dataset != {
        "name": DATASET_NAME,
        "repository": DATASET_REPOSITORY,
        "revision": DATASET_REVISION,
    }:
        raise PipelineError("census does not bind the frozen OpenVid revision")
    if formal and not payload.get("source_inventory", {}).get(
        "content_sha256_verified"
    ):
        raise PipelineError("formal generation requires a content-hash-verified census")
    candidates = payload.get("candidates")
    if (
        not isinstance(candidates, list)
        or len(candidates) != config.expected_eligible_candidates
    ):
        raise PipelineError("census candidate count mismatch")
    keys: set[str] = set()
    keys_by_source_rank: dict[int, str] = {}
    expected_primary_source_ranks = config.primary_source_ranks()
    selected_source_ranks = set(expected_primary_source_ranks)
    expected_reserve_source_ranks = tuple(
        source_rank
        for source_rank in range(config.expected_eligible_candidates)
        if source_rank not in selected_source_ranks
    )
    expected_source_ranks = (
        *expected_primary_source_ranks,
        *expected_reserve_source_ranks,
    )
    for ordinal, row in enumerate(candidates):
        if not isinstance(row, dict) or row.get("ordinal") != ordinal:
            raise PipelineError("census ordinals must be continuous and ordered")
        source_rank = row.get("source_rank")
        if (
            not isinstance(source_rank, int)
            or source_rank != expected_source_ranks[ordinal]
            or source_rank in keys_by_source_rank
        ):
            raise PipelineError("census source-rank mapping changed")
        identity = f"{row.get('archive')}\0{row.get('member')}".encode()
        selection_key = hashlib.sha256(identity).hexdigest()
        if row.get("selection_key") != selection_key or selection_key in keys:
            raise PipelineError("census selection identity mismatch or collision")
        keys.add(selection_key)
        keys_by_source_rank[source_rank] = selection_key
        member = row.get("member")
        if (
            row.get("archive") not in ARCHIVES
            or row.get("source_collection") not in SOURCE_COLLECTIONS
            or not isinstance(member, str)
            or not member.lower().endswith(".mp4")
            or PurePosixPath(member).is_absolute()
            or ".." in PurePosixPath(member).parts
            or row.get("video_basename") != PurePosixPath(member).name
            or row.get("frame_count") != config.frame_count
            or abs(float(row.get("fps", 0)) - config.fps) > 1e-9
            or abs(float(row.get("seconds", 0)) - config.duration_seconds) > 1e-6
            or float(row.get("aesthetic_score", 0)) < config.minimum_aesthetic_score
            or float(row.get("temporal_consistency_score", 0))
            < config.minimum_temporal_consistency
        ):
            raise PipelineError("census candidate violates the frozen source contract")
        primary = ordinal < config.primary_count
        if row.get("role") != ("primary" if primary else "reserve"):
            raise PipelineError("census primary/reserve boundary mismatch")
        if primary and (
            row.get("sample_id") != config.sample_id(ordinal)
            or row.get("split") != config.split_for(ordinal)
            or row.get("variant") != config.variant_for(ordinal)
        ):
            raise PipelineError("census primary mapping changed")
        if not primary and (
            row.get("sample_id") is not None
            or row.get("split") != "reserve"
            or row.get("variant") != config.variant_for(ordinal)
        ):
            raise PipelineError("census reserve mapping changed")
    ranked_keys = [
        keys_by_source_rank[source_rank]
        for source_rank in range(config.expected_eligible_candidates)
    ]
    if ranked_keys != sorted(ranked_keys):
        raise PipelineError("census source ranks are not in frozen SHA-256 order")
    primary = candidates[: config.primary_count]
    variant_counts = {
        variant: sum(row["variant"] == variant for row in primary)
        for variant in ("encoded_as_linear", "double_encoded")
    }
    if variant_counts != {"double_encoded": 3000, "encoded_as_linear": 3000}:
        raise PipelineError("census transform variants are not exactly balanced")
    return payload


def _selected_rows(
    candidates: Sequence[Mapping[str, Any]], options: GenerateOptions
) -> list[Mapping[str, Any]]:
    primary = list(candidates[: options.config.primary_count])
    if options.ordinals:
        if max(options.ordinals) >= len(primary):
            raise PipelineError("requested ordinal exceeds primary census")
        return [primary[ordinal] for ordinal in options.ordinals]
    if options.num_samples is not None:
        if options.num_samples > len(primary):
            raise PipelineError("num_samples exceeds primary census")
        return primary[: options.num_samples]
    return primary


def bind_census_to_source_inventory(
    census: Mapping[str, Any], source_inventory: Mapping[str, Any]
) -> None:
    census_source = census.get("source_inventory", {})
    csv_row = census_source.get("csv")
    archive_rows = census_source.get("archives")
    if not isinstance(csv_row, dict) or not isinstance(archive_rows, list):
        raise PipelineError("census source inventory is incomplete")
    census_rows = [csv_row, *archive_rows]
    census_by_key = {row.get("path"): row for row in census_rows}
    source_by_key = {row["key"]: row for row in source_inventory["objects"]}
    if set(census_by_key) != set(source_by_key):
        raise PipelineError("census/source-inventory object sets differ")
    for key, source_row in source_by_key.items():
        census_row = census_by_key[key]
        if (
            census_row.get("bytes") != source_row["size_bytes"]
            or census_row.get("sha256") != source_row["sha256"]
        ):
            raise PipelineError(f"census/source-inventory identity differs: {key}")


def _expected_source(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        "dataset": DATASET_NAME,
        "split": str(row["split"]),
        "sample_id": str(row["video_basename"]),
        "uri": f"{RAW_PREFIX}{row['archive']}#{row['member']}",
    }


def _stable_optional(
    row: Mapping[str, Any],
    census_sha256: str,
    source_inventory_sha256: str | None,
    gamma_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "source_revision": DATASET_REVISION,
        "source_archive": row["archive"],
        "source_member": row["member"],
        "source_collection": row["source_collection"],
        "source_quality": {
            "aesthetic_score": row["aesthetic_score"],
            "temporal_consistency_score": row["temporal_consistency_score"],
            "camera_motion": row["camera_motion"],
        },
        "selection": {
            "rule": SELECTION_RULE,
            "key": row["selection_key"],
            "ordinal": row["ordinal"],
            "source_rank": row["source_rank"],
            "role": row["role"],
            "census_sha256": census_sha256,
            "source_inventory_sha256": source_inventory_sha256,
        },
        "corruption": {
            "variant": row["variant"],
            "domain": "8-bit decoded RGB code values",
            "transfer_curve": "IEC 61966-2-1 sRGB",
            "encoded_as_linear": (
                "c<=0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4"
            ),
            "double_encoded": (
                "c<=0.0031308 ? 12.92*c : 1.055*c^(1/2.4)-0.055"
            ),
        },
        "normalization": {
            "width": 512,
            "height": 512,
            "frames": 64,
            "fps": 24,
            "resize": "aspect-preserving Lanczos then center crop",
            "audio": "source required silent; output remains silent",
            "output_color": "BT.709 limited-range H.264/yuv420p",
        },
        "gamma_audit": dict(gamma_audit),
    }


def _existing_matches(
    destination: Path,
    row: Mapping[str, Any],
    options: GenerateOptions,
    census_sha256: str,
    source_inventory_sha256: str | None,
) -> None:
    metadata = validate_sample(
        destination,
        expected_commit=options.expected_commit,
        expected_sample_id=str(row["sample_id"]),
        ffprobe=options.ffprobe,
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise PipelineError(f"existing sample task collision: {destination.name}")
    if metadata["pipeline"] != {
        "name": TASK_NAME,
        "version": PIPELINE_VERSION,
        "commit": options.expected_commit,
    }:
        raise PipelineError(f"existing sample pipeline collision: {destination.name}")
    if metadata["source"] != _expected_source(row):
        raise PipelineError(f"existing sample source collision: {destination.name}")
    optional = metadata["optional"]
    if (
        optional.get("selection", {}).get("key") != row["selection_key"]
        or optional.get("selection", {}).get("source_rank") != row["source_rank"]
        or optional.get("selection", {}).get("census_sha256") != census_sha256
        or optional.get("selection", {}).get("source_inventory_sha256")
        != source_inventory_sha256
        or optional.get("corruption", {}).get("variant") != row["variant"]
    ):
        raise PipelineError(f"existing sample identity collision: {destination.name}")
    if (destination / "prompt.txt").read_text(
        encoding="utf-8"
    ) != prompt_for_variant(str(row["variant"])):
        raise PipelineError(f"existing sample Prompt collision: {destination.name}")


def generate_dataset(census_path: Path, options: GenerateOptions) -> dict[str, Any]:
    census_path = Path(census_path)
    census = load_census(census_path, formal=options.formal, config=options.config)
    census_sha256 = sha256_file(census_path)
    source_inventory_sha256 = None
    if options.source_inventory is not None:
        source_inventory = json.loads(
            options.source_inventory.read_text(encoding="utf-8")
        )
        validate_source_inventory(source_inventory, require_immutable_s3=options.formal)
        bind_census_to_source_inventory(census, source_inventory)
        source_inventory_sha256 = source_inventory["source_inventory_sha256"]
    elif options.formal:
        raise PipelineError("formal generation requires --source-inventory")
    selected = _selected_rows(census["candidates"], options)
    archive_names = sorted({str(row["archive"]) for row in selected})
    written = 0
    skipped = 0
    with ExitStack() as stack:
        archives: dict[str, zipfile.ZipFile] = {}
        for archive_name in archive_names:
            archive_path = options.raw_root / archive_name
            if not archive_path.is_file():
                raise PipelineError(f"missing source archive: {archive_path}")
            if (
                options.formal
                and archive_path.stat().st_size != ARCHIVES[archive_name]["bytes"]
            ):
                raise PipelineError(
                    f"formal source archive size differs: {archive_name}"
                )
            archives[archive_name] = stack.enter_context(zipfile.ZipFile(archive_path))
        for row in selected:
            sample_id = str(row["sample_id"])
            destination = options.output_root / sample_id
            if destination.exists():
                _existing_matches(
                    destination,
                    row,
                    options,
                    census_sha256,
                    source_inventory_sha256,
                )
                skipped += 1
                continue
            with tempfile.TemporaryDirectory(prefix=f".{sample_id}.") as temporary_name:
                temporary = Path(temporary_name)
                source = temporary / "source.mp4"
                normalized = temporary / "normalized.mkv"
                input_video = temporary / "input_video.mp4"
                target_video = temporary / "target_video.mp4"
                extract_member(
                    archives[str(row["archive"])], str(row["member"]), source
                )
                render_pair(
                    source,
                    input_video,
                    target_video,
                    normalized,
                    variant=str(row["variant"]),
                    ffmpeg=options.ffmpeg,
                    ffprobe=options.ffprobe,
                    config=options.config,
                )
                gamma_audit = audit_gamma_pair(
                    input_video,
                    target_video,
                    variant=str(row["variant"]),
                    ffmpeg=options.ffmpeg,
                    config=options.config,
                )
                sample = TaskSample(
                    sample_id=sample_id,
                    input_video=input_video,
                    target_video=target_video,
                    prompt=prompt_for_variant(str(row["variant"])),
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source=_expected_source(row),
                    pipeline={
                        "name": TASK_NAME,
                        "version": PIPELINE_VERSION,
                        "commit": options.expected_commit,
                    },
                    optional=_stable_optional(
                        row,
                        census_sha256,
                        source_inventory_sha256,
                        gamma_audit,
                    ),
                )
                state, _ = write_sample(
                    sample,
                    options.output_root,
                    ffprobe=options.ffprobe,
                )
                if state != "written":
                    raise PipelineError("unexpected concurrent sample write")
                written += 1
    return {
        "schema": "task-615-generation-summary/2",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "pipeline_commit": options.expected_commit,
        "formal": options.formal,
        "census_sha256": census_sha256,
        "source_inventory_sha256": source_inventory_sha256,
        "ffmpeg": ffmpeg_identity(options.ffmpeg),
        "selected": len(selected),
        "selected_ordinals": [int(row["ordinal"]) for row in selected],
        "written": written,
        "skipped": skipped,
        "first_ordinal": selected[0]["ordinal"] if selected else None,
        "last_ordinal": selected[-1]["ordinal"] if selected else None,
    }
