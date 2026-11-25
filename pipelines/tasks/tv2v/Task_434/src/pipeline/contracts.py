"""Gate A candidate and eventual four-file contract for Task 434."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from .config import (
    EXPECTED_GEOMETRY,
    FULL_EVENT_FRAMES,
    MODALITIES,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    TEST_BOUNDARY_UTC,
    UTC_TIMESTAMP_FORMAT,
)


REQUIRED_SAMPLE_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)
FORBIDDEN_MODEL_VISIBLE_KEYS = frozenset(
    {"data_min", "data_max", "construction_qc", "offline_construction_qc"}
)


def _walk_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, nested in value.items():
            keys.add(str(key))
            keys.update(_walk_keys(nested))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            keys.update(_walk_keys(nested))
    return keys


def _walk_strings(value: Any) -> set[str]:
    strings: set[str] = set()
    if isinstance(value, dict):
        for nested in value.values():
            strings.update(_walk_strings(nested))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            strings.update(_walk_strings(nested))
    elif isinstance(value, str):
        strings.add(value)
    return strings


def _walk_named_strings(value: Any, field: str) -> list[str]:
    values: list[str] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            if key == field and isinstance(nested, str):
                values.append(nested)
            values.extend(_walk_named_strings(nested, field))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            values.extend(_walk_named_strings(nested, field))
    return values


def validate_versioned_raw_uri(value: Any) -> tuple[str, str, str]:
    """Return the exact Task 434 Raw bucket, key, and immutable VersionId."""

    if not isinstance(value, str) or not value:
        raise ValueError("Task 434 Raw URI must be non-empty text")
    parsed = urlsplit(value)
    query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
    if (
        parsed.scheme != "s3"
        or parsed.netloc != "__OMNI_TV2V_BUCKET__"
        or parsed.fragment
        or set(query) != {"versionId"}
        or len(query["versionId"]) != 1
        or not query["versionId"][0]
        or query["versionId"][0] == "null"
    ):
        raise ValueError("Task 434 Raw URI must bind one exact S3 VersionId")
    version_id = query["versionId"][0]
    if parsed.query != f"versionId={quote(version_id, safe='')}":
        raise ValueError("Task 434 Raw URI VersionId encoding is not canonical")
    key = parsed.path.removeprefix("/")
    expected_prefix = RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/") + "data/"
    path = PurePosixPath(key)
    relative = PurePosixPath(key.removeprefix(expected_prefix))
    if (
        not key.startswith(expected_prefix)
        or path.as_posix() != key
        or "//" in key
        or "\\" in key
        or any(part in {"", ".", ".."} for part in path.parts)
        or len(relative.parts) < 3
        or relative.parts[0] not in MODALITIES
        or relative.suffix != ".h5"
    ):
        raise ValueError("Task 434 Raw URI key is outside canonical Raw")
    return parsed.netloc, key, version_id


def validate_model_visible_metadata(metadata: dict[str, Any]) -> None:
    """Prevent construction-only target statistics from becoming conditioning."""

    forbidden = FORBIDDEN_MODEL_VISIBLE_KEYS & _walk_keys(metadata)
    if forbidden:
        raise ValueError(
            "model-visible Metadata contains construction-only target facts: "
            f"{sorted(forbidden)}"
        )
    if any(value.startswith("s3://sevir/data/") for value in _walk_strings(metadata)):
        raise ValueError(
            "model-visible Metadata must bind canonical Task 434 Raw, not public SEVIR"
        )
    raw_uris = _walk_named_strings(metadata, "raw_uri")
    for raw_uri in raw_uris:
        validate_versioned_raw_uri(raw_uri)
    if "source" in metadata:
        source = metadata["source"]
        if not isinstance(source, dict) or not isinstance(source.get("uri"), str):
            raise ValueError("Task 434 Metadata source URI is missing")
        validate_versioned_raw_uri(source["uri"])
        optional = metadata.get("optional")
        modalities = optional.get("modalities") if isinstance(optional, dict) else None
        if isinstance(modalities, dict) and any(
            isinstance(value, dict) and "raw_uri" in value
            for value in modalities.values()
        ):
            if set(modalities) != set(MODALITIES):
                raise ValueError("Task 434 Metadata Raw modality set is not exact")
            observed_uris: set[str] = set()
            expected_prefix = RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/") + "data/"
            for modality in MODALITIES:
                binding = modalities[modality]
                if not isinstance(binding, dict) or not isinstance(
                    binding.get("raw_uri"), str
                ):
                    raise ValueError("Task 434 Metadata Raw modality URI is missing")
                raw_uri = binding["raw_uri"]
                _bucket, key, _version = validate_versioned_raw_uri(raw_uri)
                relative = PurePosixPath(key.removeprefix(expected_prefix))
                if relative.parts[0] != modality or raw_uri in observed_uris:
                    raise ValueError("Task 434 Metadata Raw modality URI is inconsistent")
                observed_uris.add(raw_uri)
            if source["uri"] != modalities["vil"]["raw_uri"]:
                raise ValueError("Task 434 Metadata source URI must equal the VIL Raw URI")


def _timestamp(value: str) -> datetime:
    try:
        parsed = datetime.strptime(value, UTC_TIMESTAMP_FORMAT)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid canonical UTC timestamp: {value!r}") from error
    if parsed.strftime(UTC_TIMESTAMP_FORMAT) != value:
        raise ValueError(f"non-canonical UTC timestamp: {value!r}")
    return parsed.replace(tzinfo=timezone.utc)


def validate_candidate(candidate: dict[str, Any]) -> None:
    """Reject a manifest row that does not bind one unambiguous SEVIR triple."""

    required = {
        "sample_id",
        "ordinal",
        "event_id",
        "spatial_id",
        "footprint_key",
        "bounds",
        "source_footprints",
        "split",
        "pairing_authority",
        "modalities",
    }
    missing = required - set(candidate)
    if missing:
        raise ValueError(f"candidate fields missing: {sorted(missing)}")
    if candidate["pairing_authority"] != (
        "event-id+quantized-spatial-footprint+identical-minute-offset-index"
    ):
        raise ValueError("Task 434 candidate has the wrong pairing authority")
    if set(candidate["source_footprints"]) != set(MODALITIES):
        raise ValueError("Task 434 candidate does not preserve every source footprint")
    ordinal = candidate["ordinal"]
    if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 0:
        raise ValueError("Task 434 ordinal must be a non-negative integer")
    expected_sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
    if candidate["sample_id"] != expected_sample_id:
        raise ValueError(
            f"non-canonical Task 434 sample_id: {candidate['sample_id']!r}"
        )
    if candidate["split"] not in {"train", "test"}:
        raise ValueError(f"invalid Task 434 split: {candidate['split']!r}")
    validate_model_visible_metadata(candidate)
    modalities = candidate["modalities"]
    if set(modalities) != set(MODALITIES):
        raise ValueError("Task 434 candidate must bind IR069, IR107, and VIL")
    offsets: list[tuple[int, ...]] = []
    timestamps: list[datetime] = []
    for modality in MODALITIES:
        source = modalities[modality]
        modality_offsets = tuple(source["minute_offsets"])
        if len(modality_offsets) != FULL_EVENT_FRAMES:
            raise ValueError(f"{modality} does not expose 49 official array indices")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in modality_offsets
        ):
            raise ValueError(f"{modality} minute_offsets are not integers")
        if any(
            left >= right
            for left, right in zip(modality_offsets, modality_offsets[1:])
        ):
            raise ValueError(f"{modality} minute_offsets are not strictly increasing")
        offsets.append(modality_offsets)
        timestamps.append(_timestamp(source["time_utc"]))
        file_index = source["file_index"]
        if (
            not isinstance(file_index, int)
            or isinstance(file_index, bool)
            or file_index < 0
        ):
            raise ValueError(f"{modality} has an invalid file_index")
        if (source["size_x"], source["size_y"]) != EXPECTED_GEOMETRY[modality]:
            raise ValueError(f"{modality} geometry disagrees with the task contract")
    if len(set(offsets)) != 1:
        raise ValueError("Task 434 modality minute_offsets are not exactly equal")
    if len({value.date() for value in timestamps}) != 1:
        raise ValueError("Task 434 modality timestamps cross a UTC calendar date")
    splits = {
        "test" if value >= TEST_BOUNDARY_UTC else "train" for value in timestamps
    }
    if len(splits) != 1 or candidate["split"] not in splits:
        raise ValueError("Task 434 modality timestamps disagree on split")
