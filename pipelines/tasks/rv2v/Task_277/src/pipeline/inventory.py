from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config import (
    COMBINED_CENSUS_SHA256,
    DSEC_ADAPTER_CONTRACT_SHA256,
    DSEC_CENSUS_SHA256,
    DSEC_DATASET,
    DSEC_INVENTORY_SHA256,
    DSEC_RAW_PREFIX,
    DSEC_SOURCE_ID,
    EXPECTED_COMBINED_CENSUS,
    EXPECTED_DSEC_CENSUS,
    EXPECTED_M3ED_CENSUS,
    GATE_A_ROOT,
    M3ED_ADAPTER_CONTRACT_SHA256,
    M3ED_CENSUS_SHA256,
    M3ED_DATASET,
    M3ED_INVENTORY_SHA256,
    M3ED_SOURCE_ID,
    SOURCE_MANIFEST_SHA256,
    TASK_ID,
    TASK_NAME,
)

DSEC_REQUIRED_TYPES = frozenset(
    {
        "calibration.zip",
        "events_left.zip",
        "images_rectified_left.zip",
        "image_timestamps.txt",
    }
)
ARTIFACTS = {
    "manifest": "2026-08-24_task277-multi-source-manifest.json",
    "combined": "2026-08-24_task277-combined-census.json",
    "dsec_inventory": "2026-08-24_task277-dsec-versioned-inventory.json",
    "dsec_census": "2026-08-24_task277-dsec-census.json",
    "dsec_adapter": "2026-08-24_task277-dsec-adapter-contract.json",
    "m3ed_inventory": "2026-08-24_task277-m3ed-versioned-inventory.json",
    "m3ed_census": "2026-08-24_task277-m3ed-census.json",
    "m3ed_adapter": "2026-08-24_task277-m3ed-adapter-contract.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_canonical_lf_text_file(path: Path) -> str:
    payload = path.read_bytes()
    if b"\r" in payload.replace(b"\r\n", b""):
        raise ValueError(f"unsupported bare CR bytes: {path}")
    return hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()


def canonical_json_digest(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing Gate A artifact: {path}")
    if expected_sha256 and sha256_canonical_lf_text_file(path) != expected_sha256:
        raise ValueError(f"Gate A artifact SHA-256 mismatch: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Gate A artifact must be a JSON object: {path.name}")
    return value


def _validate_task(value: dict[str, Any], field: str) -> None:
    if value.get("task") != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "rv2v",
    }:
        raise ValueError(f"{field} Task identity mismatch")


def dsec_record_version_id(record: dict[str, Any]) -> str:
    value = record.get("s3_version_id", record.get("version_id"))
    if not isinstance(value, str) or not value:
        raise ValueError("DSEC VersionId is missing")
    return value


def dsec_record_checksum(record: dict[str, Any]) -> str:
    value = record.get("s3_checksum_sha256")
    if not isinstance(value, str) or not value:
        raise ValueError("DSEC S3 checksum is missing")
    return value


def dsec_s3_location(record: dict[str, Any]) -> tuple[str, str]:
    uri = record.get("s3_uri")
    key = record.get("s3_key")
    relative = record.get("relative_path")
    if not all(isinstance(value, str) and value for value in (uri, key, relative)):
        raise TypeError("DSEC Raw S3 identity fields must be non-empty strings")
    parsed = urlsplit(uri)
    observed_key = parsed.path.lstrip("/")
    if (
        parsed.scheme != "s3"
        or parsed.netloc != "__OMNI_TV2V_BUCKET__"
        or parsed.query
        or parsed.fragment
        or observed_key != key
        or uri != DSEC_RAW_PREFIX + relative.replace("\\", "/")
    ):
        raise ValueError("DSEC Raw S3 URI/key identity mismatch")
    return parsed.netloc, observed_key


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    source_local_ordinal: int
    source_id: str
    source_dataset: str
    source_sample_id: str
    sequence: str
    source_family: str
    split: str
    reference_range: tuple[int, int] | None
    target_range: tuple[int, int] | None
    record: dict[str, Any]


@dataclass(frozen=True)
class SourceBundle:
    source_id: str
    dataset: str
    manifest_record: dict[str, Any]
    inventory: dict[str, Any]
    census: dict[str, Any]
    adapter_contract: dict[str, Any]
    raw_by_sequence: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class MultiSourceBundle:
    source_manifest: dict[str, Any]
    combined_census: dict[str, Any]
    sources: dict[str, SourceBundle]
    candidates: tuple[Candidate, ...]

    def raw_records(self, candidate: Candidate) -> dict[str, Any]:
        return self.sources[candidate.source_id].raw_by_sequence[candidate.sequence]


def _validate_dsec_inventory(value: dict[str, Any]) -> dict[str, dict[str, Any]]:
    _validate_task(value, "DSEC inventory")
    if (
        value.get("artifact") != "versioned-source-inventory"
        or value.get("source_id") != DSEC_SOURCE_ID
        or value.get("dataset") != DSEC_DATASET
        or value.get("sequence_count") != 41
        or value.get("object_count") != 164
        or value.get("status") != "PASS"
    ):
        raise ValueError("DSEC inventory contract mismatch")
    grouped: dict[str, dict[str, Any]] = {}
    for record in value.get("records", []):
        sequence = record.get("sequence")
        kind = record.get("object_type")
        if not isinstance(sequence, str) or kind not in DSEC_REQUIRED_TYPES:
            raise ValueError("DSEC inventory sequence/object type mismatch")
        if (
            record.get("status") != "PASS"
            or record.get("collision") is not False
            or record.get("overwrite") is not False
            or not isinstance(record.get("exact_bytes"), int)
            or record["exact_bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
        ):
            raise ValueError("DSEC Raw record is not accepted")
        dsec_s3_location(record)
        dsec_record_version_id(record)
        dsec_record_checksum(record)
        sequence_records = grouped.setdefault(sequence, {})
        if kind in sequence_records:
            raise ValueError("duplicate DSEC Raw object type")
        sequence_records[kind] = record
    if len(grouped) != 41 or any(
        set(records) != DSEC_REQUIRED_TYPES for records in grouped.values()
    ):
        raise ValueError("DSEC sequence Raw object set is incomplete")
    return grouped


def _validate_m3ed_inventory(value: dict[str, Any]) -> dict[str, dict[str, Any]]:
    _validate_task(value, "M3ED inventory")
    if (
        value.get("artifact") != "versioned-source-inventory"
        or value.get("source_id") != M3ED_SOURCE_ID
        or value.get("dataset") != M3ED_DATASET
        or value.get("sequence_count") != 16
        or value.get("object_count") != 16
        or value.get("status") != "PASS"
    ):
        raise ValueError("M3ED inventory contract mismatch")
    grouped: dict[str, dict[str, Any]] = {}
    for record in value.get("records", []):
        sequence = record.get("sequence")
        identity = record.get("official_identity", {})
        checksum = identity.get("full_object_checksum", {})
        if (
            not isinstance(sequence, str)
            or record.get("official_split") != "train"
            or record.get("status") != "PASS"
            or identity.get("http_status") != 200
            or not isinstance(identity.get("url"), str)
            or not identity["url"].startswith(
                "https://m3ed-dist.s3.us-west-2.amazonaws.com/"
            )
            or not isinstance(identity.get("content_length"), int)
            or identity["content_length"] <= 0
            or checksum.get("algorithm") != "CRC64NVME"
            or checksum.get("type") != "FULL_OBJECT"
            or not isinstance(checksum.get("value_base64"), str)
            or not record.get("h5", {}).get("required_paths_present")
            or record.get("corrupt_or_missing_sensor_audit") != "PASS"
        ):
            raise ValueError("M3ED official H5 identity is incomplete")
        if sequence in grouped:
            raise ValueError("duplicate M3ED H5 sequence")
        grouped[sequence] = {"data.h5": record}
    if len(grouped) != 16:
        raise ValueError("M3ED sequence H5 set is incomplete")
    return grouped


def _load_source(
    root: Path,
    manifest_record: dict[str, Any],
    *,
    inventory_name: str,
    inventory_sha256: str,
    census_name: str,
    census_sha256: str,
    adapter_name: str,
    adapter_sha256: str,
) -> SourceBundle:
    inventory = _load_json(root / inventory_name, inventory_sha256)
    census = _load_json(root / census_name, census_sha256)
    adapter = _load_json(root / adapter_name, adapter_sha256)
    source_id = manifest_record["source_id"]
    dataset = manifest_record["dataset"]
    for value, field in (
        (inventory, "inventory"),
        (census, "census"),
        (adapter, "adapter"),
    ):
        _validate_task(value, f"{source_id} {field}")
        if value.get("source_id") != source_id or value.get("dataset") != dataset:
            raise ValueError(f"{source_id} {field} source identity mismatch")
    if manifest_record["inventory_sha256"] != inventory_sha256:
        raise ValueError(f"{source_id} inventory digest differs from manifest")
    if manifest_record["census"]["sha256"] != census_sha256:
        raise ValueError(f"{source_id} census digest differs from manifest")
    if manifest_record["adapter"]["semantic_contract_sha256"] != adapter_sha256:
        raise ValueError(f"{source_id} adapter digest differs from manifest")
    expected_units = (
        EXPECTED_DSEC_CENSUS if source_id == DSEC_SOURCE_ID else EXPECTED_M3ED_CENSUS
    )
    observed_units = census.get("unit_count", census.get("verified_unit_count"))
    if (
        observed_units != expected_units
        or manifest_record["census"]["unit_count"] != expected_units
    ):
        raise ValueError(f"{source_id} census count mismatch")
    raw = (
        _validate_dsec_inventory(inventory)
        if source_id == DSEC_SOURCE_ID
        else _validate_m3ed_inventory(inventory)
    )
    return SourceBundle(
        source_id, dataset, manifest_record, inventory, census, adapter, raw
    )


def load_multisource_bundle(root: Path = GATE_A_ROOT) -> MultiSourceBundle:
    manifest = _load_json(root / ARTIFACTS["manifest"])
    if (
        manifest.get("kind") != "multi-source"
        or manifest.get("manifest_sha256") != SOURCE_MANIFEST_SHA256
        or canonical_json_digest(
            {"kind": "multi-source", "records": manifest.get("records")}
        )
        != SOURCE_MANIFEST_SHA256
    ):
        raise ValueError("canonical multi-source manifest digest mismatch")
    records = manifest.get("records")
    if not isinstance(records, list) or [
        record.get("source_id") for record in records
    ] != [
        DSEC_SOURCE_ID,
        M3ED_SOURCE_ID,
    ]:
        raise ValueError("multi-source records must be source-ID sorted")
    dsec = _load_source(
        root,
        records[0],
        inventory_name=ARTIFACTS["dsec_inventory"],
        inventory_sha256=DSEC_INVENTORY_SHA256,
        census_name=ARTIFACTS["dsec_census"],
        census_sha256=DSEC_CENSUS_SHA256,
        adapter_name=ARTIFACTS["dsec_adapter"],
        adapter_sha256=DSEC_ADAPTER_CONTRACT_SHA256,
    )
    m3ed = _load_source(
        root,
        records[1],
        inventory_name=ARTIFACTS["m3ed_inventory"],
        inventory_sha256=M3ED_INVENTORY_SHA256,
        census_name=ARTIFACTS["m3ed_census"],
        census_sha256=M3ED_CENSUS_SHA256,
        adapter_name=ARTIFACTS["m3ed_adapter"],
        adapter_sha256=M3ED_ADAPTER_CONTRACT_SHA256,
    )
    combined = _load_json(root / ARTIFACTS["combined"], COMBINED_CENSUS_SHA256 or None)
    _validate_task(combined, "combined census")
    rows = combined.get("candidates")
    if (
        combined.get("artifact") != "source-namespaced-combined-census"
        or combined.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
        or combined.get("dsec_total") != EXPECTED_DSEC_CENSUS
        or combined.get("m3ed_total") != EXPECTED_M3ED_CENSUS
        or combined.get("combined_total") != EXPECTED_COMBINED_CENSUS
        or combined.get("identity_collision_count") != 0
        or combined.get("status") != "PASS"
        or not isinstance(rows, list)
        or len(rows) != EXPECTED_COMBINED_CENSUS
    ):
        raise ValueError("combined census contract mismatch")
    candidates: list[Candidate] = []
    sample_ids: set[str] = set()
    source_sample_ids: set[tuple[str, str]] = set()
    for ordinal, row in enumerate(rows):
        source_id = row.get("source_id")
        source = (
            dsec
            if source_id == DSEC_SOURCE_ID
            else m3ed
            if source_id == M3ED_SOURCE_ID
            else None
        )
        expected_id = f"{TASK_ID}_{TASK_NAME}_{ordinal + 1:09d}"
        source_identity = (source_id, row.get("source_sample_id"))
        if (
            source is None
            or row.get("ordinal") != ordinal
            or row.get("sample_id") != expected_id
            or row.get("source_dataset") != source.dataset
            or row.get("coverage_status") != "PASS"
            or row.get("reference_target_overlap_frames") != 0
            or row.get("sequence") not in source.raw_by_sequence
            or expected_id in sample_ids
            or source_identity in source_sample_ids
        ):
            raise ValueError(f"combined census identity mismatch at ordinal {ordinal}")
        reference = row.get("reference_frame_range")
        target = row.get("target_frame_range")
        candidates.append(
            Candidate(
                ordinal=ordinal,
                sample_id=expected_id,
                source_local_ordinal=int(row["source_local_ordinal"]),
                source_id=source_id,
                source_dataset=source.dataset,
                source_sample_id=str(row["source_sample_id"]),
                sequence=str(row["sequence"]),
                source_family=str(row["source_family"]),
                split=str(row["split"]),
                reference_range=tuple(reference) if reference else None,
                target_range=tuple(target) if target else None,
                record=row,
            )
        )
        sample_ids.add(expected_id)
        source_sample_ids.add(source_identity)
    return MultiSourceBundle(
        source_manifest=manifest,
        combined_census=combined,
        sources={DSEC_SOURCE_ID: dsec, M3ED_SOURCE_ID: m3ed},
        candidates=tuple(candidates),
    )


def select_ordinals(
    count: int, ordinals: list[int] | None, num_samples: int | None
) -> list[int]:
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    limit = num_samples if num_samples is not None else count
    selected = ordinals if ordinals is not None else list(range(min(count, limit)))
    if len(selected) != len(set(selected)) or any(
        value < 0 or value >= count for value in selected
    ):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected
