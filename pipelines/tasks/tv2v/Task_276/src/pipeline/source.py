"""Strict parsing for the frozen ViTeX train manifest."""

from __future__ import annotations

import json
import re
import hashlib
from fractions import Fraction
from pathlib import Path, PurePosixPath

from .config import (
    EXPECTED_RECORDS,
    VITEX_EXPECTED_RECORDS,
    VTE_EXPECTED_RECORDS,
    VTE_DATASET_ID,
    VTE_LICENSE,
    VTE_REVISION,
    VTE_SUBSET,
    VTE_TARGET_PROVENANCE,
)


class SourceContractError(ValueError):
    """The source manifest does not satisfy the frozen Task 276 contract."""


REQUIRED = {
    "id",
    "file_name",
    "edited_video",
    "mask_video",
    "source_text",
    "target_text",
    "instruction",
}

PATH_PREFIXES = {
    "file_name": "original_videos/",
    "edited_video": "edited_videos/",
    "mask_video": "masks/",
}


def _validate_path(field: str, value: object, line_number: int) -> str:
    if not isinstance(value, str) or not value:
        raise SourceContractError(f"line {line_number}: {field} must be a relative path")
    path = PurePosixPath(value)
    if path.is_absolute():
        raise SourceContractError(f"line {line_number}: {field} must be a relative path")
    if ".." in path.parts:
        raise SourceContractError(f"line {line_number}: {field} contains parent traversal")
    prefix = PATH_PREFIXES[field]
    if not value.startswith(prefix):
        raise SourceContractError(f"line {line_number}: {field} must start with {prefix}")
    return value


def load_manifest(
    path: str | Path,
    expected_count: int,
    *,
    normalize_upstream_instruction: bool = False,
) -> list[dict]:
    """Parse, validate, sort, and number a ViTeX train JSONL manifest."""
    records: list[dict] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise SourceContractError(f"line {line_number}: blank lines are forbidden")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SourceContractError(f"line {line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise SourceContractError(f"line {line_number}: record must be an object")
            missing = sorted(REQUIRED - record.keys())
            if missing:
                raise SourceContractError(f"line {line_number}: missing fields: {', '.join(missing)}")
            identifier = record["id"]
            if not isinstance(identifier, str) or not identifier:
                raise SourceContractError(f"line {line_number}: id must be non-empty text")
            if identifier in seen:
                raise SourceContractError(f"line {line_number}: duplicate id {identifier}")
            seen.add(identifier)
            for field in PATH_PREFIXES:
                _validate_path(field, record[field], line_number)
                if PurePosixPath(record[field]).name != f"{identifier}.mp4":
                    raise SourceContractError(f"line {line_number}: {field} filename must match id")
            for field in ("source_text", "target_text", "instruction"):
                if not isinstance(record[field], str) or not record[field].strip():
                    raise SourceContractError(f"line {line_number}: {field} must be non-empty text")
            canonical_instruction = (
                f'Replace the visible text content "{record["source_text"]}" with the literal text '
                f'content "{record["target_text"]}"; preserve all other visual content, motion, '
                "and timing."
            )
            if normalize_upstream_instruction:
                upstream_instruction = (
                    f'Change {record["source_text"]} to {record["target_text"]}; '
                    "preserve everything else."
                )
                if record["instruction"] != upstream_instruction:
                    raise SourceContractError(
                        f"line {line_number}: upstream instruction mismatch"
                    )
                record["instruction"] = canonical_instruction
            elif record["instruction"] != canonical_instruction:
                raise SourceContractError(
                    f"line {line_number}: canonical instruction mismatch"
                )
            records.append(dict(record))
    if len(records) != expected_count:
        raise SourceContractError(f"expected {expected_count} records, found {len(records)}")
    records.sort(key=lambda record: record["id"])
    for ordinal, record in enumerate(records, 1):
        record["ordinal"] = ordinal
    return records


_SHARED_UNIFIED_REQUIRED = {
    "ordinal",
    "source_kind",
    "source_id",
    "source_text",
    "target_text",
    "input_sha256",
    "target_sha256",
    "mask_sha256",
}
_VTE_UNIFIED_REQUIRED = {
    "dataset_name",
    "dataset_id",
    "split",
    "revision",
    "license",
    "target_provenance",
    "upstream_prompt",
    "input_path",
    "target_path",
    "mask_path",
    "reference_image_path",
    "style_image_path",
    "input_byte_size",
    "target_byte_size",
    "mask_byte_size",
    "assets",
    "media",
    "media_decision",
    "media_decision_digest",
}
_VTE_UNIFIED_ALLOWED = _SHARED_UNIFIED_REQUIRED | _VTE_UNIFIED_REQUIRED

_MEDIA_FACT_FIELDS = {
    "width",
    "height",
    "fps",
    "num_frames",
    "duration",
    "time_base",
    "start_time",
    "pts_count",
    "pts_sha256",
    "codec_type",
    "has_audio",
}


def _validate_media_facts(value: object, line_number: int, role: str) -> None:
    if not isinstance(value, dict) or set(value) != _MEDIA_FACT_FIELDS:
        raise SourceContractError(f"line {line_number}: {role} media facts have invalid schema")
    for field in ("width", "height", "num_frames", "pts_count"):
        if type(value[field]) is not int or value[field] <= 0:
            raise SourceContractError(f"line {line_number}: {role} media {field} is invalid")
    for field in ("fps", "duration", "time_base"):
        try:
            if Fraction(str(value[field])) <= 0:
                raise ValueError
        except (ValueError, ZeroDivisionError) as error:
            raise SourceContractError(f"line {line_number}: {role} media {field} is invalid") from error
    try:
        if Fraction(str(value["start_time"])) < 0:
            raise ValueError
    except (ValueError, ZeroDivisionError) as error:
        raise SourceContractError(f"line {line_number}: {role} media start_time is invalid") from error
    if value["codec_type"] != "video" or type(value["has_audio"]) is not bool:
        raise SourceContractError(f"line {line_number}: {role} media stream type is invalid")
    if not isinstance(value["pts_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", value["pts_sha256"]) is None:
        raise SourceContractError(f"line {line_number}: {role} media PTS digest is invalid")


def _validate_unified_record(record: dict, line_number: int) -> None:
    missing = sorted(_SHARED_UNIFIED_REQUIRED - record.keys())
    if missing:
        raise SourceContractError(f"line {line_number}: missing fields: {', '.join(missing)}")
    source_kind = record["source_kind"]
    if source_kind not in {"vitex", "vte-bench"}:
        raise SourceContractError(f"line {line_number}: source_kind is invalid")
    if not isinstance(record["source_id"], str) or not record["source_id"]:
        raise SourceContractError(f"line {line_number}: source_id must be non-empty text")
    for field in ("source_text", "target_text"):
        value = record[field]
        if not isinstance(value, str) or not value or any(ord(character) < 32 for character in value):
            raise SourceContractError(f"line {line_number}: {field} is invalid")
    for field in ("input_sha256", "target_sha256", "mask_sha256"):
        if not isinstance(record[field], str) or re.fullmatch(r"[0-9a-f]{64}", record[field]) is None:
            raise SourceContractError(f"line {line_number}: {field} must be lowercase SHA-256")
    if source_kind == "vitex":
        missing = sorted(REQUIRED - record.keys())
        if missing:
            raise SourceContractError(f"line {line_number}: missing ViTeX fields: {', '.join(missing)}")
        for field in PATH_PREFIXES:
            _validate_path(field, record[field], line_number)
        return
    missing = sorted(_VTE_UNIFIED_REQUIRED - record.keys())
    if missing:
        raise SourceContractError(f"line {line_number}: missing VTE fields: {', '.join(missing)}")
    if set(record) != _VTE_UNIFIED_ALLOWED:
        raise SourceContractError(f"line {line_number}: VTE record contains unexpected fields")
    if not record["source_id"].isascii() or not record["source_id"].isdigit():
        raise SourceContractError(f"line {line_number}: VTE source_id must contain ASCII digits")
    if (
        record["dataset_name"] != "VTE-Bench"
        or record["dataset_id"] != VTE_DATASET_ID
        or record["split"] != VTE_SUBSET
        or record["revision"] != VTE_REVISION
        or record["license"] != VTE_LICENSE
        or record["target_provenance"] != VTE_TARGET_PROVENANCE
    ):
        raise SourceContractError(f"line {line_number}: VTE provenance does not match pinned contract")
    expected_paths = {
        "input_path": f"{VTE_SUBSET}/{record['source_id']}/src.mp4",
        "target_path": f"{VTE_SUBSET}/{record['source_id']}/tgt.mp4",
        "mask_path": f"{VTE_SUBSET}/{record['source_id']}/mask.mp4",
    }
    for field, expected_path in expected_paths.items():
        value = record[field]
        if not isinstance(value, str) or PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts:
            raise SourceContractError(f"line {line_number}: {field} must be a safe relative path")
        if value != expected_path:
            raise SourceContractError(f"line {line_number}: {field} must use exact VTE layout")
    if record["reference_image_path"] != f"{VTE_SUBSET}/{record['source_id']}/tgt_content.png" or record[
        "style_image_path"
    ] != f"{VTE_SUBSET}/{record['source_id']}/src_style.png":
        raise SourceContractError(f"line {line_number}: VTE reference/style paths must use exact layout")
    if not isinstance(record["upstream_prompt"], str) or not record["upstream_prompt"]:
        raise SourceContractError(f"line {line_number}: VTE upstream_prompt is invalid")
    assets = record["assets"]
    if not isinstance(assets, dict) or set(assets) != {"input", "target", "mask"}:
        raise SourceContractError(f"line {line_number}: VTE assets have invalid schema")
    for role in ("input", "target", "mask"):
        size_field = f"{role}_byte_size"
        hash_field = f"{role}_sha256"
        path_field = f"{role}_path"
        if type(record[size_field]) is not int or record[size_field] <= 0:
            raise SourceContractError(f"line {line_number}: {size_field} is invalid")
        asset = assets[role]
        if not isinstance(asset, dict) or set(asset) != {"logical_path", "byte_size", "sha256"}:
            raise SourceContractError(f"line {line_number}: VTE {role} asset has invalid schema")
        if asset != {
            "logical_path": record[path_field],
            "byte_size": record[size_field],
            "sha256": record[hash_field],
        }:
            raise SourceContractError(f"line {line_number}: VTE {role} asset binding mismatch")
    media = record["media"]
    if not isinstance(media, dict) or set(media) != {"input", "target", "mask"}:
        raise SourceContractError(f"line {line_number}: VTE media facts are incomplete")
    for role in ("input", "target", "mask"):
        _validate_media_facts(media[role], line_number, role)
    aligned_fields = (
        "width", "height", "fps", "num_frames", "duration", "time_base", "start_time", "pts_count", "pts_sha256"
    )
    if any(len({str(media[role][field]) for role in media}) != 1 for field in aligned_fields):
        raise SourceContractError(f"line {line_number}: VTE media facts are not aligned")
    if media["input"]["has_audio"] or media["target"]["has_audio"]:
        raise SourceContractError(f"line {line_number}: VTE Input/Target audio is forbidden")
    decision = record["media_decision"]
    required_decision = {
        "source_id", "stratum", "selector_digest", "input_sha256", "target_sha256", "mask_sha256",
        "media", "result", "reason_codes", "decision_digest",
    }
    if not isinstance(decision, dict) or set(decision) != required_decision:
        raise SourceContractError(f"line {line_number}: VTE media decision schema is invalid")
    if (
        decision["source_id"] != record["source_id"]
        or decision["result"] != "PASS"
        or decision["reason_codes"] != []
        or decision["media"] != media
        or decision["input_sha256"] != record["input_sha256"]
        or decision["target_sha256"] != record["target_sha256"]
        or decision["mask_sha256"] != record["mask_sha256"]
        or decision["stratum"] not in {"short", "medium", "long"}
        or not isinstance(decision["selector_digest"], str)
        or re.fullmatch(r"[0-9a-f]{64}", decision["selector_digest"]) is None
    ):
        raise SourceContractError(f"line {line_number}: VTE media decision binding mismatch")
    canonical_decision = {key: value for key, value in decision.items() if key != "decision_digest"}
    expected_decision_digest = hashlib.sha256(
        json.dumps(canonical_decision, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if (
        decision["decision_digest"] != expected_decision_digest
        or record["media_decision_digest"] != expected_decision_digest
    ):
        raise SourceContractError(f"line {line_number}: VTE media decision digest mismatch")
    expected_selector_digest = hashlib.sha256(
        "\0".join(
            (
                VTE_REVISION,
                record["source_id"],
                record["source_text"],
                record["target_text"],
            )
        ).encode("utf-8")
    ).hexdigest()
    target_length = len(record["target_text"])
    expected_stratum = "short" if target_length <= 8 else "medium" if target_length <= 20 else "long"
    if decision["selector_digest"] != expected_selector_digest:
        raise SourceContractError(f"line {line_number}: VTE selector digest mismatch")
    if decision["stratum"] != expected_stratum:
        raise SourceContractError(f"line {line_number}: VTE text-length stratum mismatch")


def load_unified_manifest(path: str | Path) -> list[dict]:
    """Parse the sealed 230 ViTeX + 100 VTE source-neutral manifest."""
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise SourceContractError(f"line {line_number}: blank lines are forbidden")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SourceContractError(f"line {line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise SourceContractError(f"line {line_number}: record must be an object")
            _validate_unified_record(record, line_number)
            records.append(dict(record))
    if len(records) != EXPECTED_RECORDS:
        raise SourceContractError(f"expected {EXPECTED_RECORDS} unified records, found {len(records)}")
    if any(type(record["ordinal"]) is not int for record in records):
        raise SourceContractError("unified manifest ordinals must be integers")
    expected_ordinals = list(range(1, EXPECTED_RECORDS + 1))
    if [record["ordinal"] for record in records] != expected_ordinals:
        raise SourceContractError("unified manifest ordinals must be exactly 1 through 330")
    source_kinds = [record["source_kind"] for record in records]
    if source_kinds[:VITEX_EXPECTED_RECORDS] != ["vitex"] * VITEX_EXPECTED_RECORDS:
        raise SourceContractError("unified manifest must preserve ViTeX ordinals 1 through 230")
    if source_kinds[VITEX_EXPECTED_RECORDS:] != ["vte-bench"] * VTE_EXPECTED_RECORDS:
        raise SourceContractError("unified manifest must assign VTE ordinals 231 through 330")
    identities = [(record["source_kind"], record["source_id"]) for record in records]
    if len(identities) != len(set(identities)):
        raise SourceContractError("unified manifest contains duplicate source identity")
    return records
