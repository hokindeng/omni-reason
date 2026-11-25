"""Frozen eligible-candidate catalogue and publisher-frame reader for Task 135."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import cv2
import numpy as np
import boto3

from .config import (
    DID_RAW_URI,
    EXPECTED_DID_CANDIDATES,
    EXPECTED_PREQUALITY_CANDIDATES,
    EXPECTED_SDSD_CANDIDATES,
    REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS,
    SDSD_INDOOR_RAW_URI,
    SDSD_OUTDOOR_RAW_URI,
    TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES,
    WINDOW_FRAMES,
)
from .measurement import decode_image_bytes, decode_image_file
from .preprocessing import alignment_passes, preprocess_pair
from .quality import QUALITY_REPORT_SCHEMA
from .s3_range import S3RangeReader, parse_s3_uri

INVENTORY_SCHEMA = "task-135-two-source-inventory/2"
_FRAME_NAME = re.compile(r"^(?P<number>\d+)(?P<suffix>\.[A-Za-z0-9]+)$")
_NATURAL_ID = re.compile(r"^(?:pair|video)(\d+)$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return value


def _pair_number(value: object) -> tuple[int, str]:
    if not isinstance(value, str):
        raise ValueError("candidate pair_id must be a string")
    match = _NATURAL_ID.fullmatch(value)
    return (int(match.group(1)), value) if match is not None else (2**31 - 1, value)


def _candidate_order(candidate: Mapping[str, object]) -> tuple[object, ...]:
    return (
        {"SDSD": 0, "DID": 1}.get(candidate.get("dataset"), 99),
        candidate.get("stratum"),
        {"train": 0, "test": 1}.get(candidate.get("split"), 99),
        _pair_number(candidate.get("pair_id")),
        candidate.get("input_start_frame"),
    )


def _safe_member(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty member name")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must be a safe relative member name")
    return path.as_posix()


def _validate_frame_range(row: Mapping[str, object], role: str) -> None:
    key = row.get("stable_key")
    start = row.get(f"{role}_start_frame")
    end = row.get(f"{role}_end_frame")
    first = PurePosixPath(
        _safe_member(
            row.get(f"first_{role}_frame_name"),
            field=f"{key}: first_{role}_frame_name",
        )
    )
    last = PurePosixPath(
        _safe_member(
            row.get(f"last_{role}_frame_name"),
            field=f"{key}: last_{role}_frame_name",
        )
    )
    first_match = _FRAME_NAME.fullmatch(first.name)
    last_match = _FRAME_NAME.fullmatch(last.name)
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or end - start + 1 != WINDOW_FRAMES
        or first_match is None
        or last_match is None
        or first.parent != last.parent
        or first_match.group("suffix").lower() != last_match.group("suffix").lower()
        or int(first_match.group("number")) != start
        or int(last_match.group("number")) != end
    ):
        raise ValueError(f"{key}: invalid {role} frame range")


def _validate_inventory_candidate(row: Mapping[str, object]) -> None:
    stable_key = row.get("stable_key")
    dataset = row.get("dataset")
    stratum = row.get("stratum")
    split = row.get("split")
    pair_id = row.get("pair_id")
    if (
        not isinstance(stable_key, str)
        or dataset not in {"SDSD", "DID"}
        or not isinstance(stratum, str)
        or split not in {"train", "test"}
        or not isinstance(pair_id, str)
        or row.get("num_frames") != WINDOW_FRAMES
    ):
        raise ValueError("inventory candidate identity is invalid")
    _validate_frame_range(row, "input")
    _validate_frame_range(row, "target")
    expected_key = (
        f"{dataset}/{stratum}/{split}/{pair_id}/"
        f"start-{int(row['input_start_frame']):06d}"
    )
    if stable_key != expected_key:
        raise ValueError(f"{stable_key}: stable key fields disagree")
    input_first = str(row["first_input_frame_name"])
    target_first = str(row["first_target_frame_name"])
    if dataset == "SDSD":
        expected_input = f"SDSD/{stratum}/input/{pair_id}/"
        expected_target = f"SDSD/{stratum}/GT/{pair_id}/"
    else:
        if stratum != "did":
            raise ValueError(f"{stable_key}: DID stratum must equal did")
        expected_input = f"input/{pair_id}/"
        expected_target = f"GT/{pair_id}/"
    if not input_first.startswith(expected_input) or not target_first.startswith(
        expected_target
    ):
        raise ValueError(f"{stable_key}: source member roles disagree")
    temporal = row.get("temporal_correction")
    if not isinstance(temporal, dict):
        raise ValueError(f"{stable_key}: temporal correction is missing")
    applied = temporal.get("applied_target_offset_frames")
    indeterminate = temporal.get("measurement_indeterminate")
    publisher_start = temporal.get("publisher_target_start_frame")
    publisher_end = temporal.get("publisher_target_end_frame")
    if (
        isinstance(applied, bool)
        or not isinstance(applied, int)
        or not -TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES
        <= applied
        <= TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES
        or not isinstance(indeterminate, bool)
        or (indeterminate and applied != 0)
        or isinstance(publisher_start, bool)
        or not isinstance(publisher_start, int)
        or isinstance(publisher_end, bool)
        or not isinstance(publisher_end, int)
        or publisher_end - publisher_start + 1 != WINDOW_FRAMES
        or row.get("target_start_frame") != publisher_start + applied
        or row.get("target_end_frame") != publisher_end + applied
    ):
        raise ValueError(f"{stable_key}: invalid temporal correction")


@dataclass(frozen=True)
class GenerationCandidate:
    index: int
    prequality_index: int
    stable_key: str
    dataset: str
    stratum: str
    split: str
    pair_id: str
    input_start_frame: int
    input_end_frame: int
    target_start_frame: int
    target_end_frame: int
    first_input_frame_name: str
    last_input_frame_name: str
    first_target_frame_name: str
    last_target_frame_name: str
    inventory_file: str
    inventory_sha256: str
    quality_report_file: str
    quality_report_sha256: str
    privacy: str
    requires_private_evidence: bool
    applied_target_offset_frames: int
    temporal_measurement_indeterminate: bool
    temporal_alignment_disposition: str
    output_crop_fraction: float
    similarity_frame_offsets: tuple[int, ...]
    translation_frame_offsets: tuple[int, ...]
    publisher_target_start_frame: int
    publisher_target_end_frame: int

    @property
    def source_uri(self) -> str:
        if self.dataset == "DID":
            return DID_RAW_URI
        return SDSD_INDOOR_RAW_URI if self.stratum == "indoor" else SDSD_OUTDOOR_RAW_URI

    def frame_member(self, role: str, offset: int) -> str:
        if role not in {"input", "target"} or not 0 <= offset < WINDOW_FRAMES:
            raise ValueError("invalid role or frame offset")
        first = PurePosixPath(getattr(self, f"first_{role}_frame_name"))
        match = _FRAME_NAME.fullmatch(first.name)
        if match is None:  # guarded while loading the inventory
            raise AssertionError("validated member no longer matches")
        start = getattr(self, f"{role}_start_frame")
        width = len(match.group("number"))
        return (
            first.parent / f"{start + offset:0{width}d}{match.group('suffix')}"
        ).as_posix()


@dataclass(frozen=True)
class GenerationCatalogue:
    quality_report_sha256: str
    candidates: tuple[GenerationCandidate, ...]

    def selected(
        self,
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[GenerationCandidate, ...]:
        if sample_indices is not None:
            if max(sample_indices) >= len(self.candidates):
                raise ValueError(
                    f"sample index exceeds eligible range 0..{len(self.candidates) - 1}"
                )
            return tuple(self.candidates[index] for index in sample_indices)
        if num_samples is not None:
            return self.candidates[:num_samples]
        return self.candidates


def _load_inventory_rows(
    paths: tuple[Path, ...],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, object]]]:
    rows: list[dict[str, Any]] = []
    identities: dict[str, dict[str, object]] = {}
    for path in paths:
        report = _load_object(path)
        if report.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError(f"{path.name}: unsupported inventory schema")
        if (
            report.get("temporal_correction_complete") is not True
            or report.get("temporal_correction_source_bounds_verified") is not True
        ):
            raise ValueError(
                f"{path.name}: temporal correction is incomplete or unverified"
            )
        candidates = report.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{path.name}: inventory has no candidates")
        datasets = {row.get("dataset") for row in candidates if isinstance(row, dict)}
        if len(datasets) != 1:
            raise ValueError(f"{path.name}: inventory must contain one dataset")
        dataset = next(iter(datasets))
        if dataset not in {"SDSD", "DID"} or dataset in identities:
            raise ValueError(f"{path.name}: duplicate or unsupported dataset")
        inventory_sha256 = sha256_file(path)
        for row in candidates:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: candidate must be an object")
            _validate_inventory_candidate(row)
            row = dict(row)
            row["_inventory_file"] = path.name
            row["_inventory_sha256"] = inventory_sha256
            rows.append(row)
        identities[str(dataset)] = {
            "dataset": dataset,
            "file": path.name,
            "sha256": inventory_sha256,
            "candidate_count": len(candidates),
        }
    if set(identities) != {"SDSD", "DID"}:
        raise ValueError("inventories must cover exactly SDSD and DID")
    if identities["SDSD"]["candidate_count"] != EXPECTED_SDSD_CANDIDATES:
        raise ValueError("SDSD inventory must contain exactly 369 candidates")
    if identities["DID"]["candidate_count"] != EXPECTED_DID_CANDIDATES:
        raise ValueError("DID inventory must contain exactly 331 candidates")
    rows.sort(key=_candidate_order)
    if len(rows) != EXPECTED_PREQUALITY_CANDIDATES:
        raise ValueError("inventories must contain exactly 700 candidates")
    keys = [row["stable_key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("inventory candidate stable keys are not unique")
    return rows, identities


def load_generation_catalogue(
    inventory_paths: tuple[Path, ...],
    quality_path: Path,
    *,
    quality_report_schema: str = QUALITY_REPORT_SCHEMA,
) -> GenerationCatalogue:
    inventory_rows, inventory_identities = _load_inventory_rows(inventory_paths)
    quality = _load_object(quality_path)
    if (
        quality.get("schema_version") != quality_report_schema
        or quality.get("quality_audit_complete") is not True
    ):
        raise ValueError("quality disposition report is incomplete or unsupported")
    if quality.get("prequality_candidate_count") != EXPECTED_PREQUALITY_CANDIDATES:
        raise ValueError("quality report prequality count must equal 700")
    quality_inputs = quality.get("inputs")
    if not isinstance(quality_inputs, dict):
        raise ValueError("quality report inputs are missing")
    input_inventories = quality_inputs.get("inventories")
    if not isinstance(input_inventories, list) or len(input_inventories) != 2:
        raise ValueError("quality report inventory identities are missing")
    observed_identity = {
        item.get("dataset"): {
            "file": item.get("file"),
            "sha256": item.get("sha256"),
            "candidate_count": item.get("candidate_count"),
        }
        for item in input_inventories
        if isinstance(item, dict)
    }
    expected_identity = {
        dataset: {
            "file": item["file"],
            "sha256": item["sha256"],
            "candidate_count": item["candidate_count"],
        }
        for dataset, item in inventory_identities.items()
    }
    if observed_identity != expected_identity:
        raise ValueError("quality report is not bound to the supplied inventories")
    quality_rows = quality.get("candidates")
    if not isinstance(quality_rows, list) or len(quality_rows) != len(inventory_rows):
        raise ValueError("quality report candidate coverage is incomplete")
    inventory_by_key = {str(row["stable_key"]): row for row in inventory_rows}
    quality_by_key: dict[str, dict[str, Any]] = {}
    for row in quality_rows:
        if not isinstance(row, dict) or not isinstance(row.get("stable_key"), str):
            raise ValueError("quality candidate is invalid")
        stable_key = row["stable_key"]
        if stable_key in quality_by_key:
            raise ValueError("quality report contains a duplicate candidate")
        status = row.get("status")
        reasons = row.get("exclusion_reasons")
        if status not in {"eligible", "excluded"} or not isinstance(reasons, list):
            raise ValueError(f"{stable_key}: invalid quality disposition")
        if (status == "eligible" and reasons) or (status == "excluded" and not reasons):
            raise ValueError(f"{stable_key}: status and exclusion reasons disagree")
        if quality_report_schema == QUALITY_REPORT_SCHEMA:
            normal_exposure = row.get("normal_exposure")
            if not isinstance(normal_exposure, dict) or normal_exposure.get(
                "status"
            ) not in {
                "pass",
                "fail",
                "not_measured_preexisting_machine_exclusion",
            }:
                raise ValueError(
                    f"{stable_key}: normal-exposure disposition is invalid"
                )
            if status == "eligible" and normal_exposure.get("status") != "pass":
                raise ValueError(
                    f"{stable_key}: eligible candidate lacks normal exposure"
                )
            if (
                "normal_exposure_gain_insufficient" in reasons
                and normal_exposure.get("status") != "fail"
            ):
                raise ValueError(
                    f"{stable_key}: exposure exclusion lacks a failed measurement"
                )
        temporal_disposition = row.get("temporal_alignment_disposition")
        if temporal_disposition not in {
            "unique_zero_offset",
            "strict_spatial_equivalence",
            "indeterminate_unresolved",
            "nonzero_offset",
        }:
            raise ValueError(
                f"{stable_key}: temporal alignment disposition is invalid"
            )
        if (
            temporal_disposition == "indeterminate_unresolved"
            and "temporal_alignment_indeterminate" not in reasons
        ):
            raise ValueError(
                f"{stable_key}: unresolved temporal ambiguity lacks its exclusion"
            )
        if (
            temporal_disposition == "nonzero_offset"
            and "temporal_offset_nonzero" not in reasons
        ):
            raise ValueError(
                f"{stable_key}: nonzero temporal offset lacks its exclusion"
            )
        if temporal_disposition in {
            "unique_zero_offset",
            "strict_spatial_equivalence",
        } and any(
            reason in reasons
            for reason in {
                "temporal_alignment_indeterminate",
                "temporal_offset_nonzero",
            }
        ):
            raise ValueError(
                f"{stable_key}: accepted temporal disposition has a temporal exclusion"
            )
        privacy = row.get("privacy")
        if privacy not in {
            "clear",
            "retain_private",
            "exclude",
            "unresolved",
            "not_evaluated_machine_excluded",
        }:
            raise ValueError(f"{stable_key}: privacy status is invalid")
        if privacy not in {"clear", "retain_private"} and status == "eligible":
            raise ValueError(f"{stable_key}: eligible privacy status is invalid")
        private_evidence = row.get("requires_private_evidence")
        if not isinstance(private_evidence, bool):
            raise ValueError(f"{stable_key}: private-evidence flag is invalid")
        if private_evidence != (privacy == "retain_private"):
            raise ValueError(
                f"{stable_key}: privacy status and private-evidence flag disagree"
            )
        output_crop_fraction = row.get("output_crop_fraction")
        if output_crop_fraction not in REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS:
            raise ValueError(f"{stable_key}: output crop fraction is invalid")
        similarity_offsets = row.get("similarity_frame_offsets")
        if (
            not isinstance(similarity_offsets, list)
            or any(
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < WINDOW_FRAMES
                for offset in similarity_offsets
            )
            or similarity_offsets != sorted(set(similarity_offsets))
        ):
            raise ValueError(f"{stable_key}: similarity frame offsets are invalid")
        translation_offsets = row.get("translation_frame_offsets")
        if (
            not isinstance(translation_offsets, list)
            or any(
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < WINDOW_FRAMES
                for offset in translation_offsets
            )
            or translation_offsets != sorted(set(translation_offsets))
        ):
            raise ValueError(f"{stable_key}: translation frame offsets are invalid")
        if set(similarity_offsets) & set(translation_offsets):
            raise ValueError(
                f"{stable_key}: one frame cannot use two planned fallbacks"
            )
        inventory_row = inventory_by_key.get(stable_key)
        if inventory_row is None or any(
            row.get(field) != inventory_row.get(field)
            for field in (
                "dataset",
                "stratum",
                "split",
                "pair_id",
                "input_start_frame",
                "target_start_frame",
            )
        ):
            raise ValueError(
                f"{stable_key}: quality identity fields differ from inventory"
            )
        inventory_temporal = inventory_row.get("temporal_correction")
        if not isinstance(inventory_temporal, dict) or not isinstance(
            inventory_temporal.get("measurement_indeterminate"), bool
        ):
            raise ValueError(f"{stable_key}: inventory temporal facts are invalid")
        # This field records certainty while selecting the correction. The
        # quality disposition is an independent post-correction remeasurement.
        # A determinate correction can legitimately remeasure as ambiguous and
        # pass only through strict spatial equivalence, so preserve both facts
        # instead of forcing them to agree.
        quality_by_key[stable_key] = row
    inventory_keys = [str(row["stable_key"]) for row in inventory_rows]
    if set(quality_by_key) != set(inventory_keys):
        raise ValueError("quality report candidate identities differ from inventory")
    observed_temporal_dispositions = Counter(
        str(row["temporal_alignment_disposition"])
        for row in quality_by_key.values()
    )
    if quality.get("temporal_alignment_disposition_counts") != {
        disposition: observed_temporal_dispositions[disposition]
        for disposition in sorted(observed_temporal_dispositions)
    }:
        raise ValueError(
            "quality report temporal disposition counts do not reconcile"
        )
    observed_crop_fractions = Counter(
        f"{float(row['output_crop_fraction']):.2f}"
        for row in quality_by_key.values()
    )
    if quality.get("output_crop_fraction_counts") != {
        fraction: observed_crop_fractions[fraction]
        for fraction in sorted(observed_crop_fractions, reverse=True)
    }:
        raise ValueError("quality report output crop counts do not reconcile")
    quality_sha = sha256_file(quality_path)
    eligible: list[GenerationCandidate] = []
    for prequality_index, row in enumerate(inventory_rows):
        disposition = quality_by_key[str(row["stable_key"])]
        if disposition["status"] != "eligible":
            continue
        temporal = row["temporal_correction"]
        assert isinstance(temporal, dict)
        eligible.append(
            GenerationCandidate(
                index=len(eligible),
                prequality_index=prequality_index,
                stable_key=str(row["stable_key"]),
                dataset=str(row["dataset"]),
                stratum=str(row["stratum"]),
                split=str(row["split"]),
                pair_id=str(row["pair_id"]),
                input_start_frame=int(row["input_start_frame"]),
                input_end_frame=int(row["input_end_frame"]),
                target_start_frame=int(row["target_start_frame"]),
                target_end_frame=int(row["target_end_frame"]),
                first_input_frame_name=str(row["first_input_frame_name"]),
                last_input_frame_name=str(row["last_input_frame_name"]),
                first_target_frame_name=str(row["first_target_frame_name"]),
                last_target_frame_name=str(row["last_target_frame_name"]),
                inventory_file=str(row["_inventory_file"]),
                inventory_sha256=str(row["_inventory_sha256"]),
                quality_report_file=quality_path.name,
                quality_report_sha256=quality_sha,
                privacy=str(disposition["privacy"]),
                requires_private_evidence=bool(
                    disposition["requires_private_evidence"]
                ),
                applied_target_offset_frames=int(
                    temporal["applied_target_offset_frames"]
                ),
                temporal_measurement_indeterminate=bool(
                    temporal["measurement_indeterminate"]
                ),
                temporal_alignment_disposition=str(
                    disposition["temporal_alignment_disposition"]
                ),
                output_crop_fraction=float(
                    disposition["output_crop_fraction"]
                ),
                similarity_frame_offsets=tuple(
                    int(offset)
                    for offset in disposition["similarity_frame_offsets"]
                ),
                translation_frame_offsets=tuple(
                    int(offset)
                    for offset in disposition["translation_frame_offsets"]
                ),
                publisher_target_start_frame=int(
                    temporal["publisher_target_start_frame"]
                ),
                publisher_target_end_frame=int(
                    temporal["publisher_target_end_frame"]
                ),
            )
        )
    if len(eligible) != quality.get("eligible_candidate_count"):
        raise ValueError("quality report eligible count does not reconcile")
    excluded_count = len(inventory_rows) - len(eligible)
    if quality.get("excluded_candidate_count") != excluded_count:
        raise ValueError("quality report excluded count does not reconcile")
    private_count = sum(item.requires_private_evidence for item in eligible)
    if quality.get("private_evidence_candidate_count") != private_count:
        raise ValueError("quality report private-evidence count does not reconcile")
    if not eligible:
        raise ValueError("quality report contains no eligible candidates")
    return GenerationCatalogue(
        quality_report_sha256=quality_sha,
        candidates=tuple(eligible),
    )


@dataclass(frozen=True)
class FrameWindow:
    input_rgb: tuple[np.ndarray, ...]
    target_rgb: tuple[np.ndarray, ...]
    input_members: tuple[str, ...]
    target_members: tuple[str, ...]
    preprocessing_methods: tuple[str, ...]
    target_to_input_matrices: tuple[
        tuple[tuple[float, ...], ...] | None, ...
    ]
    source_width: int
    source_height: int


class PublisherFrameReader:
    def __init__(
        self,
        *,
        sdsd_root: Path,
        did_zip: Path | None,
        did_s3_uri: str | None,
        did_version_id: str | None,
        did_expected_size: int | None,
        profile: str | None,
        region: str,
    ) -> None:
        self.sdsd_root = sdsd_root
        self.did_reader: S3RangeReader | None = None
        if did_zip is not None:
            self.did_archive = zipfile.ZipFile(did_zip)
        else:
            if (
                did_s3_uri is None
                or did_version_id is None
                or did_expected_size is None
            ):
                raise ValueError("immutable DID S3 identity is incomplete")
            session = (
                boto3.Session(profile_name=profile) if profile else boto3.Session()
            )
            bucket, key = parse_s3_uri(did_s3_uri)
            self.did_reader = S3RangeReader(
                session.client("s3", region_name=region),
                bucket=bucket,
                key=key,
                version_id=did_version_id,
                expected_size=did_expected_size,
            )
            self.did_archive = zipfile.ZipFile(self.did_reader)
        self.did_name_counts: Counter[str] = Counter(
            info.filename for info in self.did_archive.infolist()
        )

    def close(self) -> None:
        self.did_archive.close()
        if self.did_reader is not None:
            self.did_reader.close()

    def __enter__(self) -> "PublisherFrameReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _decode_sdsd(self, member: str) -> np.ndarray:
        pure = PurePosixPath(member)
        if not pure.parts or pure.parts[0] != "SDSD":
            raise ValueError(f"unexpected SDSD member: {member}")
        relative = PurePosixPath(*pure.parts[1:])
        candidates = [self.sdsd_root / relative]
        if len(relative.parts) >= 2 and relative.parts[1] == "input":
            candidates.append(
                self.sdsd_root
                / PurePosixPath(relative.parts[0], "LQ", *relative.parts[2:])
            )
        existing = [path for path in candidates if path.is_file()]
        if len(existing) != 1:
            raise ValueError(f"missing or ambiguous SDSD member: {member}")
        return decode_image_file(existing[0])

    def _decode_did(self, member: str) -> np.ndarray:
        if self.did_name_counts[member] != 1:
            raise ValueError(f"missing or duplicate DID member: {member}")
        return decode_image_bytes(
            self.did_archive.read(member), label=PurePosixPath(member).name
        )

    def decode_source_frame(
        self,
        candidate: GenerationCandidate,
        role: str,
        offset: int,
    ) -> np.ndarray:
        """Decode one immutable publisher frame without generation preprocessing."""

        member = candidate.frame_member(role, offset)
        decoder = self._decode_sdsd if candidate.dataset == "SDSD" else self._decode_did
        return decoder(member)

    def read(self, candidate: GenerationCandidate) -> FrameWindow:
        input_frames: list[np.ndarray] = []
        target_frames: list[np.ndarray] = []
        input_members: list[str] = []
        target_members: list[str] = []
        preprocessing_methods: list[str] = []
        target_to_input_matrices: list[
            tuple[tuple[float, ...], ...] | None
        ] = []
        decoder = self._decode_sdsd if candidate.dataset == "SDSD" else self._decode_did
        geometry: tuple[int, int, int] | None = None
        for offset in range(WINDOW_FRAMES):
            input_member = candidate.frame_member("input", offset)
            target_member = candidate.frame_member("target", offset)
            input_bgr = decoder(input_member)
            target_bgr = decoder(target_member)
            if input_bgr.shape != target_bgr.shape:
                raise ValueError(f"{candidate.stable_key}: frame geometry differs")
            if geometry is None:
                geometry = input_bgr.shape
            if input_bgr.shape != geometry:
                raise ValueError(
                    f"{candidate.stable_key}: geometry changes within window"
                )
            preprocessed = preprocess_pair(
                input_bgr,
                target_bgr,
                output_crop_fraction=candidate.output_crop_fraction,
                allow_similarity=offset in candidate.similarity_frame_offsets,
                allow_translation=offset in candidate.translation_frame_offsets,
            )
            if not alignment_passes(preprocessed.output_alignment):
                raise ValueError(
                    f"{candidate.stable_key}: eligible frame {offset} fails "
                    "preprocessed alignment"
                )
            input_frames.append(
                np.ascontiguousarray(
                    cv2.cvtColor(preprocessed.input_bgr, cv2.COLOR_BGR2RGB)
                )
            )
            target_frames.append(
                np.ascontiguousarray(
                    cv2.cvtColor(preprocessed.target_bgr, cv2.COLOR_BGR2RGB)
                )
            )
            input_members.append(input_member)
            target_members.append(target_member)
            preprocessing_methods.append(preprocessed.method)
            registration = preprocessed.attempted_registration
            target_to_input_matrices.append(
                registration.target_to_input_matrix
                if preprocessed.method in {"homography", "similarity"}
                and registration is not None
                else None
            )
        assert geometry is not None
        return FrameWindow(
            input_rgb=tuple(input_frames),
            target_rgb=tuple(target_frames),
            input_members=tuple(input_members),
            target_members=tuple(target_members),
            preprocessing_methods=tuple(preprocessing_methods),
            target_to_input_matrices=tuple(target_to_input_matrices),
            source_width=geometry[1],
            source_height=geometry[0],
        )
