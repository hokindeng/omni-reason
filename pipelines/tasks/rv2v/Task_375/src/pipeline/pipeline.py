"""Deterministic real VIMA-Data oracle replay and progress annotation."""

from __future__ import annotations

import copy
import enum
import functools
import gzip
import hashlib
import importlib.metadata
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from core.base import (
    TaskSample,
    compute_sample_fingerprint,
    sha256_file,
    validate_sample,
    write_sample,
)
from src.pipeline.config import (
    CAPTURE_EVERY_SIM_STEPS,
    BASE_FPS,
    FAMILY_COUNTS,
    MAX_DURATION_SECONDS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    PROMPT_HEIGHT,
    POPULATION_INVENTORY_DIGEST,
    POPULATION_INVENTORY_FILE_SHA256,
    SCENE_HEIGHT,
    SCENE_WIDTH,
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_CANDIDATE_UNITS,
    SOURCE_REVISION,
    STATUS_HEIGHT,
    TASK_ID,
    TASK_NAME,
    TASK_PREFIX,
    VIMA_BENCH_ARCHIVE_BYTES,
    VIMA_BENCH_ARCHIVE_SHA256,
    VIMA_BENCH_COMMIT,
    output_frame_rate,
    phase_labels,
)


SOURCE_MANIFEST_SCHEMA = "task375-vima-data-source-inventory/3"
POPULATION_INVENTORY_SCHEMA = "task375-vima-data-population/1"
ELIGIBLE_POPULATION_SCHEMA = "task375-fresh-replay-eligible-population/1"
SELECTION_SCHEMA = "task375-gate-b-selection/4"
SOURCE_EXTRACTION_SCHEMA = "task375-source-extraction/3"
SOURCE_MEMBERS = ("trajectory.pkl", "action.pkl")
ELIGIBLE_POPULATION_RELATIVE_PATH = (
    "source_manifests/2026-09-03_vima-data-fresh-replay-eligible.json.gz"
)
ELIGIBILITY_RULE = (
    "source success; exact prompt text, prompt assets, and normalized scene metadata; "
    "successful fresh isolated replay; monotonic supported semantic-stage structure"
)
CENSUS_SCRIPT_SHA256 = (
    "dfe9b37031790b40146ca76c231058776fc2a5f11db0fd4603e37284ae78d0da"
)
CENSUS_SERVICE_UNIT_SHA256 = (
    "ad09c350ef8c905c0d89aaff93fae6886575517ae46cb63e58776c06eb321645"
)
CENSUS_PIPELINE_SHA256 = (
    "99961b1221559b54b2a92228f3522d0c70c9302ba412f7f62f3c7f5ada218294"
)
CENSUS_CONFIG_SHA256 = (
    "f68cc689605b42d352cd06afbc1119eb3c36a40aecae5abfb5e63971d9c55b1c"
)
CENSUS_EXECUTION_SNAPSHOT_SHA256 = (
    "70feadc5f2cb9049058805ad344aac78dd6802cc27bf37f21badb3d97795c3b9"
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def stable_symbol(module: str, qualname: str) -> str:
    """Treat the upstream package rename as one pinned runtime namespace."""

    for prefix in ("vimasim.", "vima_bench."):
        if module.startswith(prefix):
            module = "vima_runtime." + module[len(prefix) :]
            break
    return f"{module}.{qualname}"


def stable(value: Any) -> Any:
    """Normalize nested runtime/source values for content-based identity checks."""

    if isinstance(value, enum.Enum):
        return {
            "enum_type": stable_symbol(
                type(value).__module__, type(value).__qualname__
            ),
            "name": value.name,
            "value": stable(value.value),
        }
    if isinstance(value, functools.partial):
        return {
            "partial_function": stable_symbol(
                value.func.__module__, value.func.__qualname__
            ),
            "args": stable(value.args),
            "keywords": stable(value.keywords or {}),
        }
    if isinstance(value, Mapping):
        return {
            str(key): stable(item)
            for key, item in sorted(value.items(), key=lambda row: str(row[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [stable(item) for item in value]
    if hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "tobytes"):
        return {
            "array_dtype": str(value.dtype),
            "array_shape": list(value.shape),
            "array_sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, str) and "/tasks/assets/" in value:
        return "tasks/assets/" + value.split("/tasks/assets/", 1)[1]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if callable(value):
        return {"callable": stable_symbol(value.__module__, value.__qualname__)}
    return {"type": type(value).__name__, "repr": repr(value)}


def stable_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(stable(value))).hexdigest()


def verify_locked_dependencies(path: str | Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    index_options: list[str] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--"):
            index_options.append(line)
            continue
        if line.count("==") != 1:
            raise ValueError(f"dependency lock entry is not exact: {line}")
        name, required_version = line.split("==", 1)
        if not name or not required_version or name in expected:
            raise ValueError(f"dependency lock entry is invalid: {line}")
        observed_version = importlib.metadata.version(name)
        if observed_version != required_version:
            raise ValueError(
                f"dependency version mismatch for {name}: "
                f"expected {required_version}, observed {observed_version}"
            )
        expected[name] = observed_version
    if not expected:
        raise ValueError("dependency lock contains no pinned distributions")
    if index_options != ["--extra-index-url https://download.pytorch.org/whl/cpu"]:
        raise ValueError("dependency lock index configuration differs")
    return dict(sorted(expected.items(), key=lambda item: item[0].lower()))


def load_source_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if set(manifest) != {
        "schema",
        "dataset",
        "upstream",
        "source_revision",
        "license",
        "archive",
        "runtime_source",
        "families",
        "population_inventory",
        "eligibility_inventory",
        "source_integrity_evidence",
        "expected_full_units",
        "expected_full_units_derivation",
    } or manifest.get("schema") != SOURCE_MANIFEST_SCHEMA:
        raise ValueError("source manifest fields or schema mismatch")
    if manifest.get("dataset") != "VIMA/VIMA-Data" or manifest.get(
        "upstream"
    ) != "https://huggingface.co/datasets/VIMA/VIMA-Data":
        raise ValueError("source dataset identity mismatch")
    if manifest.get("source_revision") != SOURCE_REVISION:
        raise ValueError("source revision mismatch")
    archive = manifest.get("archive")
    required_archive = {
        "s3_uri",
        "version_id",
        "etag",
        "bytes",
        "sha256",
        "server_side_encryption",
    }
    if not isinstance(archive, dict) or set(archive) != required_archive:
        raise ValueError("source archive identity is incomplete")
    if archive["bytes"] != SOURCE_ARCHIVE_BYTES or archive["sha256"] != SOURCE_ARCHIVE_SHA256:
        raise ValueError("source archive bytes/SHA-256 mismatch")
    if not archive["s3_uri"].startswith(
        "s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/Task_375_"
    ) or not archive["version_id"]:
        raise ValueError("source archive is not canonical version-bound RV2V Raw")
    if archive["server_side_encryption"] != "AES256":
        raise ValueError("source archive encryption mismatch")
    runtime_source = manifest.get("runtime_source")
    required_runtime = {
        "s3_uri", "version_id", "etag", "bytes", "sha256", "commit",
        "server_side_encryption",
    }
    if not isinstance(runtime_source, dict) or set(runtime_source) != required_runtime:
        raise ValueError("VimaBench Raw runtime source fields mismatch")
    if (
        not runtime_source["s3_uri"].startswith(
            "s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/Task_375_prompt_conditioned_robot_subgoal_progress_visualization_data-pipeline/dependencies/"
        )
        or not runtime_source["version_id"]
        or runtime_source["bytes"] != VIMA_BENCH_ARCHIVE_BYTES
        or runtime_source["sha256"] != VIMA_BENCH_ARCHIVE_SHA256
        or runtime_source["commit"] != VIMA_BENCH_COMMIT
        or runtime_source["server_side_encryption"] != "AES256"
    ):
        raise ValueError("VimaBench Raw runtime source binding mismatch")
    families = manifest.get("families")
    expected_families = [
        {"name": family, "trajectory_count": count}
        for family, count in FAMILY_COUNTS.items()
    ]
    if families != expected_families:
        raise ValueError("source family inventory/order mismatch")
    population = manifest.get("population_inventory")
    if population != {
        "relative_path": "source_manifests/2026-09-01_vima-data-population.json.gz",
        "file_sha256": POPULATION_INVENTORY_FILE_SHA256,
        "inventory_digest": POPULATION_INVENTORY_DIGEST,
        "included_units": SOURCE_CANDIDATE_UNITS,
    }:
        raise ValueError("source population inventory binding mismatch")
    eligibility = manifest.get("eligibility_inventory")
    required_eligibility = {
        "relative_path",
        "file_sha256",
        "inventory_digest",
        "source_candidate_units",
        "included_units",
        "excluded_units",
        "census_report",
    }
    if not isinstance(eligibility, dict) or set(eligibility) != required_eligibility:
        raise ValueError("eligibility inventory binding fields mismatch")
    if (
        eligibility["relative_path"] != ELIGIBLE_POPULATION_RELATIVE_PATH
        or eligibility["source_candidate_units"] != SOURCE_CANDIDATE_UNITS
        or not isinstance(eligibility["included_units"], int)
        or isinstance(eligibility["included_units"], bool)
        or eligibility["included_units"] <= 0
        or eligibility["excluded_units"]
        != SOURCE_CANDIDATE_UNITS - eligibility["included_units"]
        or any(
            not isinstance(eligibility[field], str)
            or len(eligibility[field]) != 64
            or any(character not in "0123456789abcdef" for character in eligibility[field])
            for field in ("file_sha256", "inventory_digest")
        )
    ):
        raise ValueError("eligibility inventory binding mismatch")
    census_report = eligibility["census_report"]
    if (
        not isinstance(census_report, dict)
        or set(census_report) != {"relative_path", "file_sha256", "report_sha256"}
        or census_report["relative_path"]
        != "design/2026-09-03_fresh-replay-census-report.json"
        or any(
            not isinstance(census_report[field], str)
            or len(census_report[field]) != 64
            or any(character not in "0123456789abcdef" for character in census_report[field])
            for field in ("file_sha256", "report_sha256")
        )
    ):
        raise ValueError("fresh-replay census report binding mismatch")
    if manifest.get("expected_full_units") != eligibility["included_units"]:
        raise ValueError("expected Full unit count is not eligibility-derived")
    if manifest.get("expected_full_units_derivation") != (
        "the complete committed fresh-replay-eligible inventory derived from a one-pass "
        "census of all 150,000 frozen source candidates"
    ):
        raise ValueError("expected Full derivation mismatch")
    expected_integrity_evidence = {
        "archive_extraction": {
            "relative_path": "design/2026-09-03_full-source-extraction-integrity-v2.json",
            "file_sha256": "e699375ab6b8a7e8321bc0726bed61473b2730ff612cff2d7602a55a9b52df9d",
            "report_sha256": "60e19ef98b96d24c2716cd6c618c14d039a35337612839955d4f1d7b214377b3",
            "verified_member_count": 300000,
            "verified_unit_count": SOURCE_CANDIDATE_UNITS,
        },
        "population_mapping": {
            "relative_path": "design/2026-09-03_source-population-mapping.json",
            "file_sha256": "5aefc20efdbe269166ceb41b86abebdc7d690ded767145053cf6c824ab20f81f",
            "report_sha256": "2281800281f3b3b7a81347cfaf174f493cae1e0e23213c1cc8943b06dda649a7",
            "verified_member_count": 300000,
            "verified_unit_count": SOURCE_CANDIDATE_UNITS,
        },
    }
    if manifest.get("source_integrity_evidence") != expected_integrity_evidence:
        raise ValueError("source integrity evidence binding mismatch")
    task_root = manifest_path.parent.parent
    for evidence in expected_integrity_evidence.values():
        evidence_path = task_root / evidence["relative_path"]
        if (
            not evidence_path.is_file()
            or evidence_path.is_symlink()
            or sha256_file(evidence_path) != evidence["file_sha256"]
        ):
            raise ValueError("source integrity evidence file mismatch")
    return manifest


def load_population_inventory(path: str | Path) -> dict[str, Any]:
    compressed = Path(path).read_bytes()
    if hashlib.sha256(compressed).hexdigest() != POPULATION_INVENTORY_FILE_SHA256:
        raise ValueError("population inventory file SHA-256 mismatch")
    document = json.loads(gzip.decompress(compressed).decode("utf-8"))
    if document.get("schema") != POPULATION_INVENTORY_SCHEMA:
        raise ValueError("population inventory schema mismatch")
    digest = document.get("inventory_digest")
    digest_input = dict(document)
    digest_input.pop("inventory_digest", None)
    if digest != POPULATION_INVENTORY_DIGEST or hashlib.sha256(
        canonical_json(digest_input)
    ).hexdigest() != digest:
        raise ValueError("population inventory digest mismatch")
    if document.get("source_archive_sha256") != SOURCE_ARCHIVE_SHA256:
        raise ValueError("population inventory source binding mismatch")
    if document.get("expected_full_units") != SOURCE_CANDIDATE_UNITS:
        raise ValueError("population inventory source-candidate count mismatch")
    if document.get("selection_rule") != (
        "for each listed family, the lowest 50,000 numeric trajectory directory IDs containing "
        "both trajectory.pkl and action.pkl; family order is fixed as listed"
    ):
        raise ValueError("population inventory selection rule mismatch")
    families = document.get("families")
    if not isinstance(families, list) or [row.get("name") for row in families] != list(
        FAMILY_COUNTS
    ):
        raise ValueError("population inventory family order mismatch")
    for row in families:
        family = row["name"]
        ids = row.get("trajectory_ids")
        if row.get("included_trajectory_count") != FAMILY_COUNTS[family]:
            raise ValueError("population inventory included count mismatch")
        if not isinstance(ids, list) or len(ids) != FAMILY_COUNTS[family]:
            raise ValueError("population inventory ID count mismatch")
        if any(len(value) != 6 or not value.isdigit() for value in ids):
            raise ValueError("population inventory trajectory ID format mismatch")
        if ids != sorted(set(ids), key=int):
            raise ValueError("population inventory IDs must be unique numeric order")
        if row.get("observed_trajectory_count", 0) < len(ids):
            raise ValueError("population inventory observed count is too small")
        if row.get("excluded_above_cap_count") != row["observed_trajectory_count"] - len(ids):
            raise ValueError("population inventory exclusion accounting mismatch")
        pairing = document.get("source_pairing_audit", {}).get(family)
        if pairing != {
            "trajectory_member_count": row["observed_trajectory_count"],
            "action_member_count": row["observed_trajectory_count"],
            "paired_directory_count": row["observed_trajectory_count"],
            "trajectory_action_id_sets_equal": True,
        }:
            raise ValueError("population inventory source-pairing audit mismatch")
    return document


def load_eligible_population(
    path: str | Path,
    *,
    source_manifest: dict[str, Any],
    population_inventory: dict[str, Any],
) -> dict[str, Any]:
    """Load the exact replay-eligible Full boundary and bind it to source order."""

    compressed = Path(path).read_bytes()
    binding = source_manifest["eligibility_inventory"]
    if hashlib.sha256(compressed).hexdigest() != binding["file_sha256"]:
        raise ValueError("eligible population file SHA-256 mismatch")
    document = json.loads(gzip.decompress(compressed).decode("utf-8"))
    required = {
        "schema",
        "inventory_builder_sha256",
        "source_population_inventory_digest",
        "source_archive_sha256",
        "vima_bench_commit",
        "census_script_sha256",
        "census_service_unit_sha256",
        "census_pipeline_sha256",
        "census_config_sha256",
        "census_execution_snapshot_sha256",
        "population_inventory_file_sha256",
        "eligibility_rule",
        "source_candidate_units",
        "eligible_units",
        "excluded_units",
        "records",
        "inventory_digest",
    }
    if set(document) != required or document.get("schema") != ELIGIBLE_POPULATION_SCHEMA:
        raise ValueError("eligible population fields or schema mismatch")
    digest = document["inventory_digest"]
    digest_input = dict(document)
    digest_input.pop("inventory_digest")
    if (
        digest != binding["inventory_digest"]
        or hashlib.sha256(canonical_json(digest_input)).hexdigest() != digest
    ):
        raise ValueError("eligible population digest mismatch")
    expected_identity = {
        "source_population_inventory_digest": POPULATION_INVENTORY_DIGEST,
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "vima_bench_commit": VIMA_BENCH_COMMIT,
        "census_script_sha256": CENSUS_SCRIPT_SHA256,
        "census_service_unit_sha256": CENSUS_SERVICE_UNIT_SHA256,
        "census_pipeline_sha256": CENSUS_PIPELINE_SHA256,
        "census_config_sha256": CENSUS_CONFIG_SHA256,
        "census_execution_snapshot_sha256": CENSUS_EXECUTION_SNAPSHOT_SHA256,
        "population_inventory_file_sha256": POPULATION_INVENTORY_FILE_SHA256,
        "eligibility_rule": ELIGIBILITY_RULE,
        "source_candidate_units": SOURCE_CANDIDATE_UNITS,
        "eligible_units": binding["included_units"],
        "excluded_units": binding["excluded_units"],
    }
    if {key: document.get(key) for key in expected_identity} != expected_identity:
        raise ValueError("eligible population identity or counts mismatch")
    builder_path = Path(path).parent.parent / "scripts" / "build_eligibility_inventory.py"
    if (
        not builder_path.is_file()
        or builder_path.is_symlink()
        or sha256_file(builder_path) != document["inventory_builder_sha256"]
    ):
        raise ValueError("eligible population builder identity mismatch")
    census_binding = binding["census_report"]
    census_path = Path(path).parent.parent / census_binding["relative_path"]
    if (
        not census_path.is_file()
        or census_path.is_symlink()
        or sha256_file(census_path) != census_binding["file_sha256"]
    ):
        raise ValueError("fresh-replay census report file mismatch")
    census_report = json.loads(census_path.read_text(encoding="utf-8"))
    census_digest_input = dict(census_report)
    census_digest = census_digest_input.pop("report_sha256", None)
    if (
        census_report.get("schema") != "task375-fresh-replay-census-report/1"
        or census_report.get("status") != "complete"
        or census_digest != census_binding["report_sha256"]
        or hashlib.sha256(canonical_json(census_digest_input)).hexdigest()
        != census_digest
        or census_report.get("source_candidate_units") != SOURCE_CANDIDATE_UNITS
        or census_report.get("eligible_units") != document["eligible_units"]
        or census_report.get("excluded_units") != document["excluded_units"]
        or census_report.get("eligible_inventory_bytes") != len(compressed)
        or census_report.get("eligible_inventory_sha256") != binding["file_sha256"]
        or census_report.get("eligible_inventory_digest") != digest
        or census_report.get("inventory_builder_sha256")
        != document["inventory_builder_sha256"]
    ):
        raise ValueError("fresh-replay census report identity or counts mismatch")
    records = document["records"]
    if not isinstance(records, list) or len(records) != document["eligible_units"]:
        raise ValueError("eligible population record count mismatch")
    source_by_ordinal: dict[int, tuple[str, str]] = {}
    ordinal = 0
    for family_row in population_inventory["families"]:
        family = family_row["name"]
        for trajectory_id in family_row["trajectory_ids"]:
            source_by_ordinal[ordinal] = (family, trajectory_id)
            ordinal += 1
    if ordinal != SOURCE_CANDIDATE_UNITS:
        raise ValueError("source population ordinal map is incomplete")
    previous_ordinal = -1
    for record in records:
        if not isinstance(record, dict) or set(record) != {
            "family",
            "trajectory_id",
            "population_ordinal",
            "oracle_action_count",
            "restore_action_index",
        }:
            raise ValueError("eligible population record fields mismatch")
        population_index = record["population_ordinal"]
        if (
            isinstance(population_index, bool)
            or not isinstance(population_index, int)
            or population_index <= previous_ordinal
            or source_by_ordinal.get(population_index)
            != (record["family"], record["trajectory_id"])
        ):
            raise ValueError("eligible population source order or identity mismatch")
        action_count = record["oracle_action_count"]
        boundary = record["restore_action_index"]
        family = record["family"]
        if (
            isinstance(action_count, bool)
            or not isinstance(action_count, int)
            or (family == "follow_order" and (action_count != 2 or boundary is not None))
            or (
                family == "pick_in_order_then_restore"
                and (action_count not in (3, 4) or boundary is not None)
            )
            or (
                family == "rearrange_then_restore"
                and (
                    action_count not in range(1, 8)
                    or isinstance(boundary, bool)
                    or not isinstance(boundary, int)
                    or not 0 <= boundary < action_count
                )
            )
        ):
            raise ValueError("eligible population replay structure mismatch")
        previous_ordinal = population_index
    return document


def population_ordinal(
    family: str, trajectory_id: str, population_inventory: dict[str, Any]
) -> int:
    if family not in FAMILY_COUNTS or len(trajectory_id) != 6 or not trajectory_id.isdigit():
        raise ValueError("invalid VIMA family/trajectory ID")
    family_row = next(
        row for row in population_inventory["families"] if row["name"] == family
    )
    try:
        family_ordinal = family_row["trajectory_ids"].index(trajectory_id)
    except ValueError as error:
        raise ValueError("trajectory ID is outside the frozen population") from error
    if family_ordinal < 0 or family_ordinal >= FAMILY_COUNTS[family]:
        raise ValueError("trajectory ID is outside the frozen population")
    offset = 0
    for candidate_family, count in FAMILY_COUNTS.items():
        if candidate_family == family:
            return offset + family_ordinal
        offset += count
    raise AssertionError("unreachable family")


def canonical_candidates(
    population_inventory: dict[str, Any], num_samples: int | None = None
) -> list[dict[str, Any]]:
    if num_samples is not None and (
        isinstance(num_samples, bool)
        or num_samples < 0
        or num_samples > SOURCE_CANDIDATE_UNITS
    ):
        raise ValueError("num_samples must be between zero and the source-candidate size")
    limit = SOURCE_CANDIDATE_UNITS if num_samples is None else num_samples
    records: list[dict[str, Any]] = []
    family_offset = 0
    for family_row in population_inventory["families"]:
        family = family_row["name"]
        for family_ordinal, trajectory_id in enumerate(family_row["trajectory_ids"]):
            if len(records) == limit:
                return records
            records.append(
                {
                    "family": family,
                    "trajectory_id": trajectory_id,
                    "population_ordinal": family_offset + family_ordinal,
                }
            )
        family_offset += FAMILY_COUNTS[family]
    return records


def eligible_candidates(
    eligible_population: dict[str, Any], num_samples: int | None = None
) -> list[dict[str, Any]]:
    records = eligible_population["records"]
    if num_samples is not None and (
        isinstance(num_samples, bool) or num_samples < 0 or num_samples > len(records)
    ):
        raise ValueError("num_samples must be between zero and the eligible Full size")
    limit = len(records) if num_samples is None else num_samples
    return [
        {**record, "eligible_population_ordinal": index}
        for index, record in enumerate(records[:limit])
    ]


def load_selection(
    path: str | Path,
    population_inventory: dict[str, Any],
    eligible_population: dict[str, Any],
) -> list[dict[str, Any]]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(document) != {
        "schema",
        "source_manifest",
        "source_candidate_units",
        "expected_full_units",
        "selection_policy",
        "records",
    } or document.get("schema") != SELECTION_SCHEMA:
        raise ValueError("selection fields or schema mismatch")
    if document["source_manifest"] != "source_manifests/2026-09-01_vima-data.json":
        raise ValueError("selection source manifest path mismatch")
    if document.get("source_candidate_units") != SOURCE_CANDIDATE_UNITS:
        raise ValueError("selection source-candidate size mismatch")
    if document.get("expected_full_units") != eligible_population["eligible_units"]:
        raise ValueError("selection eligible Full size mismatch")
    records = document.get("records")
    if not isinstance(records, list) or len(records) != 8:
        raise ValueError("formal Gate B selection must contain exactly eight records")
    eligible_by_ordinal = {
        record["population_ordinal"]: (eligible_index, record)
        for eligible_index, record in enumerate(eligible_population["records"])
    }
    seen: set[int] = set()
    for record in records:
        required = {
            "family",
            "trajectory_id",
            "population_ordinal",
            "eligible_population_ordinal",
            "sample_id",
            "oracle_action_count",
            "expected_restore_action_index",
            "strata",
            "selection_reason",
        }
        if not isinstance(record, dict) or set(record) != required:
            raise ValueError("selection record fields mismatch")
        ordinal = population_ordinal(
            record["family"], record["trajectory_id"], population_inventory
        )
        if record["population_ordinal"] != ordinal:
            raise ValueError("selection ordinal mismatch")
        eligible_match = eligible_by_ordinal.get(ordinal)
        if eligible_match is None:
            raise ValueError("selection row is outside the fresh-replay-eligible population")
        eligible_index, eligible_record = eligible_match
        if (
            record["eligible_population_ordinal"] != eligible_index
            or {
                key: record[key]
                for key in (
                    "family",
                    "trajectory_id",
                    "population_ordinal",
                    "oracle_action_count",
                    "expected_restore_action_index",
                )
            }
            != {
                "family": eligible_record["family"],
                "trajectory_id": eligible_record["trajectory_id"],
                "population_ordinal": eligible_record["population_ordinal"],
                "oracle_action_count": eligible_record["oracle_action_count"],
                "expected_restore_action_index": eligible_record["restore_action_index"],
            }
        ):
            raise ValueError("selection replay facts differ from eligibility census")
        expected_id = f"{TASK_PREFIX}_{ordinal:09d}"
        if record["sample_id"] != expected_id:
            raise ValueError("selection sample ID mismatch")
        if ordinal in seen or not record["strata"] or not record["selection_reason"]:
            raise ValueError("selection contains duplicate or incomplete coverage facts")
        if (
            isinstance(record["oracle_action_count"], bool)
            or not isinstance(record["oracle_action_count"], int)
            or record["oracle_action_count"] <= 0
        ):
            raise ValueError("selection oracle action count is invalid")
        expected_boundary = record["expected_restore_action_index"]
        if record["family"] == "rearrange_then_restore":
            if (
                isinstance(expected_boundary, bool)
                or not isinstance(expected_boundary, int)
                or expected_boundary < 0
                or expected_boundary >= record["oracle_action_count"]
            ):
                raise ValueError("selection restore boundary is invalid")
        elif expected_boundary is not None:
            raise ValueError("only rearrange selection rows use a restore boundary")
        seen.add(ordinal)
    if [record["population_ordinal"] for record in records] != sorted(seen):
        raise ValueError("selection must follow canonical population order")
    family_counts = {
        family: sum(record["family"] == family for record in records)
        for family in FAMILY_COUNTS
    }
    if family_counts != {
        "follow_order": 1,
        "pick_in_order_then_restore": 2,
        "rearrange_then_restore": 5,
    }:
        raise ValueError("Gate B family strata must use the risk-weighted 1/2/5 allocation")
    if {record["oracle_action_count"] for record in records} != set(range(1, 8)):
        raise ValueError("Gate B selection must cover every observed action count from one to seven")
    return records


def verify_source_archive(path: str | Path) -> dict[str, Any]:
    archive = Path(path)
    if (
        not archive.is_file()
        or archive.is_symlink()
        or archive.stat().st_size != SOURCE_ARCHIVE_BYTES
    ):
        raise ValueError("source archive byte count mismatch")
    digest = sha256_file(archive)
    if digest != SOURCE_ARCHIVE_SHA256:
        raise ValueError("source archive SHA-256 mismatch")
    return {"bytes": archive.stat().st_size, "sha256": digest}


def validate_source_extraction(
    path: str | Path,
    *,
    data_root: Path,
    archive_identity: dict[str, Any],
    candidates: list[dict[str, Any]],
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(report) != {
        "schema",
        "archive",
        "source_population_inventory_sha256",
        "eligible_population_inventory_sha256",
        "eligible_population_inventory_digest",
        "output_root",
        "record_count",
        "records",
    } or report.get("schema") != SOURCE_EXTRACTION_SCHEMA:
        raise ValueError("source extraction report fields or schema mismatch")
    if report["archive"] != archive_identity:
        raise ValueError("source extraction archive identity mismatch")
    if (
        report["source_population_inventory_sha256"]
        != POPULATION_INVENTORY_FILE_SHA256
        or report["eligible_population_inventory_sha256"]
        != source_manifest["eligibility_inventory"]["file_sha256"]
        or report["eligible_population_inventory_digest"]
        != source_manifest["eligibility_inventory"]["inventory_digest"]
    ):
        raise ValueError("source extraction population identity mismatch")
    if Path(report["output_root"]).resolve() != data_root.resolve():
        raise ValueError("source extraction output root mismatch")
    records = report["records"]
    if not isinstance(records, list) or report["record_count"] != len(candidates):
        raise ValueError("source extraction record count mismatch")
    if len(records) != len(candidates):
        raise ValueError("source extraction record inventory mismatch")
    expected_directories = {
        (candidate["family"], candidate["trajectory_id"])
        for candidate in candidates
    }
    expected_family_names = {family for family, _ in expected_directories}
    observed_directories: set[tuple[str, str]] = set()
    if not data_root.is_dir() or data_root.is_symlink():
        raise ValueError("source extraction root is not a real directory")
    for family_root in data_root.iterdir():
        if (
            family_root.name not in expected_family_names
            or not family_root.is_dir()
            or family_root.is_symlink()
        ):
            raise ValueError("source extraction root contains an unexpected entry")
        for directory in family_root.iterdir():
            if not directory.is_dir() or directory.is_symlink():
                raise ValueError("source extraction family contains an unexpected entry")
            observed_directories.add((family_root.name, directory.name))
    if observed_directories != expected_directories:
        raise ValueError("source extraction directory inventory mismatch")
    for record, candidate in zip(records, candidates):
        if not isinstance(record, dict) or set(record) != {
            "family",
            "trajectory_id",
            "population_ordinal",
            "relative_directory",
            "member_sha256",
        }:
            raise ValueError("source extraction record fields mismatch")
        expected_identity = {
            key: candidate[key]
            for key in ("family", "trajectory_id", "population_ordinal")
        }
        if {
            key: record.get(key)
            for key in ("family", "trajectory_id", "population_ordinal")
        } != expected_identity:
            raise ValueError("source extraction candidate order/identity mismatch")
        relative = Path(candidate["family"]) / candidate["trajectory_id"]
        if record.get("relative_directory") != relative.as_posix():
            raise ValueError("source extraction relative directory mismatch")
        directory = data_root / relative
        if (
            not directory.is_dir()
            or directory.is_symlink()
            or {item.name for item in directory.iterdir()} != set(SOURCE_MEMBERS)
        ):
            raise ValueError("source extraction directory shape mismatch")
        member_hashes = record.get("member_sha256")
        if not isinstance(member_hashes, dict) or set(member_hashes) != set(SOURCE_MEMBERS):
            raise ValueError("source extraction member inventory mismatch")
        for member in SOURCE_MEMBERS:
            member_path = directory / member
            if (
                not member_path.is_file()
                or member_path.is_symlink()
                or sha256_file(member_path) != member_hashes[member]
            ):
                raise ValueError("source extraction member bytes mismatch")
    return report


def verify_vima_bench_checkout(
    path: str | Path, source_archive: str | Path,
) -> dict[str, str | int | bool]:
    supplied_root = Path(path)
    supplied_archive = Path(source_archive)
    if supplied_root.is_symlink() or supplied_archive.is_symlink():
        raise ValueError("VimaBench checkout and archive must not be symlinks")
    root = supplied_root.resolve()
    archive = supplied_archive.resolve()
    if not archive.is_file() or archive.stat().st_size != VIMA_BENCH_ARCHIVE_BYTES:
        raise ValueError("VimaBench source archive byte count mismatch")
    if sha256_file(archive) != VIMA_BENCH_ARCHIVE_SHA256:
        raise ValueError("VimaBench source archive SHA-256 mismatch")
    expected_root = f"VIMABench-{VIMA_BENCH_COMMIT}/"
    verified_files = 0
    expected_files: set[str] = set()
    with tarfile.open(archive, mode="r:gz") as bundle:
        for member in bundle.getmembers():
            if member.issym() or member.islnk():
                raise ValueError("VimaBench archive must not contain links")
            if not member.isfile():
                continue
            if not member.name.startswith(expected_root):
                raise ValueError("VimaBench archive root/commit mismatch")
            relative = member.name[len(expected_root) :]
            relative_path = PurePosixPath(relative)
            if (
                not relative
                or relative_path.is_absolute()
                or any(part in {"", ".", ".."} for part in relative_path.parts)
            ):
                raise ValueError("VimaBench archive contains an unsafe member path")
            expected_files.add(relative)
            extracted = root / relative
            source = bundle.extractfile(member)
            if source is None or not extracted.is_file():
                raise ValueError(f"VimaBench tracked source file missing: {relative}")
            expected_digest = hashlib.sha256(source.read()).hexdigest()
            if sha256_file(extracted) != expected_digest:
                raise ValueError(f"VimaBench tracked source file drift: {relative}")
            verified_files += 1
    if verified_files == 0:
        raise ValueError("VimaBench source archive contains no tracked files")
    for observed in root.rglob("*"):
        if observed.is_symlink():
            raise ValueError("VimaBench checkout must not contain symlinks")
        if observed.is_file():
            relative = observed.relative_to(root).as_posix()
            if relative not in expected_files:
                raise ValueError(f"VimaBench checkout contains an extra file: {relative}")
    return {
        "root": str(root),
        "commit": VIMA_BENCH_COMMIT,
        "source_archive_bytes": archive.stat().st_size,
        "source_archive_sha256": VIMA_BENCH_ARCHIVE_SHA256,
        "tracked_files_match": True,
        "verified_file_count": verified_files,
    }


def load_vima_runtime(path: str | Path) -> dict[str, Any]:
    root_path = Path(path).resolve()
    root = str(root_path)
    if root not in sys.path:
        sys.path.insert(0, root)
    import gym  # pylint: disable=import-outside-toplevel
    import pybullet  # pylint: disable=import-outside-toplevel
    import vima_bench  # pylint: disable=import-outside-toplevel
    from vima_bench import PARTITION_TO_SPECS  # pylint: disable=import-outside-toplevel
    from vima_bench.env.wrappers.prompt_renderer import (  # pylint: disable=import-outside-toplevel
        PromptRenderer,
    )

    module_path = Path(vima_bench.__file__).resolve()
    try:
        module_path.relative_to(root_path)
    except ValueError as error:
        raise ValueError("loaded VimaBench module is outside the pinned checkout") from error

    return {
        "gym": gym,
        "pybullet": pybullet,
        "vima_bench": vima_bench,
        "partition_to_specs": PARTITION_TO_SPECS,
        "prompt_renderer": PromptRenderer,
    }


def install_xyz_action_schema(env: Any, gym_module: Any) -> None:
    """Widen only the erroneous public Gym validation schema from XY to XYZ."""

    env.position_bounds = gym_module.spaces.Box(
        low=np.array([0.25, -0.5, 0.0], dtype=np.float32),
        high=np.array([0.75, 0.5, 0.30], dtype=np.float32),
        shape=(3,),
        dtype=np.float32,
    )
    env.action_space = gym_module.spaces.Dict(
        {
            "pose0_position": env.position_bounds,
            "pose0_rotation": gym_module.spaces.Box(
                -1.0, 1.0, shape=(4,), dtype=np.float32
            ),
            "pose1_position": env.position_bounds,
            "pose1_rotation": gym_module.spaces.Box(
                -1.0, 1.0, shape=(4,), dtype=np.float32
            ),
        }
    )


def scaled_camera(config: dict[str, Any]) -> dict[str, Any]:
    source_height, source_width = config["image_size"]
    if SCENE_HEIGHT / source_height != SCENE_WIDTH / source_width:
        raise ValueError("Task 375 scene camera must preserve the source aspect ratio")
    scale = SCENE_HEIGHT / source_height
    result = copy.deepcopy(config)
    result["image_size"] = (SCENE_HEIGHT, SCENE_WIDTH)
    intrinsics = list(result["intrinsics"])
    intrinsics[0] *= scale
    result["intrinsics"] = tuple(intrinsics)
    result["noise"] = False
    return result


def fit_prompt(prompt_rgb: np.ndarray) -> np.ndarray:
    available_height = PROMPT_HEIGHT - 20
    height, width = prompt_rgb.shape[:2]
    scale = min(SCENE_WIDTH / width, available_height / height, 1.0)
    resized = cv2.resize(
        prompt_rgb,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    panel = np.full((PROMPT_HEIGHT, SCENE_WIDTH, 3), 248, dtype=np.uint8)
    y = (PROMPT_HEIGHT - resized.shape[0]) // 2
    x = (SCENE_WIDTH - resized.shape[1]) // 2
    panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return panel


def status_panel(
    family: str,
    phase: int,
    action_count: int,
    *,
    annotated: bool,
    restore_action_index: int | None = None,
) -> np.ndarray:
    labels = phase_labels(
        family,
        action_count,
        restore_action_index=restore_action_index,
    )
    phase_count = len(labels)
    panel = np.full((STATUS_HEIGHT, SCENE_WIDTH, 3), (24, 31, 46), dtype=np.uint8)
    cv2.putText(
        panel,
        "TASK PROGRESS",
        (24, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (239, 244, 255),
        2,
        cv2.LINE_AA,
    )
    gap = 10
    left = 24
    right = SCENE_WIDTH - 24
    segment_width = (right - left - gap * (phase_count - 1)) // phase_count
    for index in range(phase_count):
        x0 = left + index * (segment_width + gap)
        x1 = x0 + segment_width
        color = (78, 88, 105)
        if annotated and (phase >= phase_count or index < phase):
            color = (57, 167, 110)
        elif annotated and index == phase:
            color = (69, 139, 242)
        cv2.rectangle(panel, (x0, 48), (x1, 70), color, thickness=-1)
        cv2.putText(
            panel,
            str(index + 1),
            (x0 + 7, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if not annotated:
        description = "Progress states will appear in the generated video"
    elif phase >= phase_count:
        description = "COMPLETE - all ordered subgoals satisfied"
    else:
        description = f"ACTIVE {phase + 1}/{phase_count} - {labels[phase]}"
    cv2.putText(
        panel,
        description,
        (24, 103),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (236, 240, 248),
        1,
        cv2.LINE_AA,
    )
    return panel


def semantic_phase_index(env: Any, family: str, action_count: int) -> int:
    """Return the currently active semantic stage after goal updates.

    VIMA-Data can contain a repeated oracle attempt.  Goal state, rather than
    action ordinal, keeps that retry on the same visible stage.
    """

    goals = getattr(env.task, "goals", None)
    if goals is None:
        raise ValueError("VimaBench task does not expose goal state")
    if family == "follow_order":
        stage_count = len(phase_labels(family, action_count))
        return min(stage_count, max(0, stage_count - len(goals)))
    if family == "pick_in_order_then_restore":
        stage_count = len(phase_labels(family, action_count))
        return min(stage_count, max(0, stage_count - len(goals)))
    if family == "rearrange_then_restore":
        if len(goals) == 0:
            return 2
        if int(env.task._deduped_achieved) >= int(env.task._n_deduped_goals):
            return 1
        return 0
    raise ValueError("unsupported VIMA family")


def choose_frames(captures: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retain the native capture timeline without sampling or synthetic repeats."""

    if not captures:
        raise ValueError("cannot select frames from an empty replay")
    selected = list(captures)
    indices = list(range(len(captures)))
    selected_hashes = [hashlib.sha256(row["rgb"].tobytes()).hexdigest() for row in selected]
    selected_phase_aware = {
        (digest, int(row["phase"]))
        for digest, row in zip(selected_hashes, selected)
    }
    scene_count = len(set(selected_hashes))
    phase_aware_count = len(selected_phase_aware)
    return selected, {
        "raw_capture_count": len(captures),
        "unique_scene_count": scene_count,
        "phase_aware_unique_state_count": phase_aware_count,
        "selected_frame_count": len(selected),
        "selected_unique_scene_count": scene_count,
        "selected_unique_annotated_state_count": phase_aware_count,
        "repeated_frame_slots": 0,
        "dropped_frame_slots": 0,
        "interpolated_frame_slots": 0,
        "naturally_repeated_scene_slots": len(selected) - scene_count,
        "naturally_repeated_phase_aware_state_slots": len(selected) - phase_aware_count,
        "selected_capture_indices": indices,
    }


def encode(frame_directory: Path, output: Path, frame_rate: Fraction) -> None:
    frame_rate_text = f"{frame_rate.numerator}/{frame_rate.denominator}"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-framerate",
        frame_rate_text,
        "-i",
        str(frame_directory / "frame_%03d.png"),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(output),
    ]
    subprocess.run(command, check=True)


def _render_trajectory(
    *, family: str, trajectory_id: str, data_root: Path,
    runtime: dict[str, Any], temporary_root: Path,
) -> dict[str, Any]:
    source_directory = data_root / family / trajectory_id
    trajectory_path = source_directory / "trajectory.pkl"
    action_path = source_directory / "action.pkl"
    if not trajectory_path.is_file() or not action_path.is_file():
        raise FileNotFoundError(f"missing VIMA source row: {source_directory}")
    member_hashes = {
        "trajectory.pkl": sha256_file(trajectory_path),
        "action.pkl": sha256_file(action_path),
    }
    with trajectory_path.open("rb") as handle:
        trajectory = pickle.load(handle)  # noqa: S301 - explicit isolated trusted boundary
    with action_path.open("rb") as handle:
        actions = pickle.load(handle)  # noqa: S301 - explicit isolated trusted boundary

    seed = int(trajectory["seed"])
    steps = int(trajectory["steps"])
    started = time.monotonic()
    env = runtime["vima_bench"].make(
        task_name=family,
        task_kwargs=runtime["partition_to_specs"]["train"][family],
        modalities=["rgb", "segm"],
        seed=seed,
        display_debug_window=False,
        hide_arm_rgb=False,
    )
    captures: list[dict[str, Any]] = []
    try:
        install_xyz_action_schema(env, runtime["gym"])
        env.seed(seed)
        env.reset()
        if env.prompt != trajectory["prompt"]:
            raise ValueError("replayed environment prompt does not match the released trajectory")
        source_prompt_assets_sha256 = stable_digest(trajectory["prompt_assets"])
        replay_prompt_assets_sha256 = stable_digest(env.prompt_assets)
        if source_prompt_assets_sha256 != replay_prompt_assets_sha256:
            raise ValueError(
                "replayed prompt assets do not match the released trajectory"
            )
        scene_metadata_fields = (
            "difficulty",
            "end_effector_type",
            "n_objects",
            "seed",
            "views",
            "modalities",
            "robot_components",
            "obj_id_to_info",
        )
        source_scene_metadata_sha256 = stable_digest(
            {key: trajectory[key] for key in scene_metadata_fields}
        )
        replay_scene_metadata_sha256 = stable_digest(
            {key: env.meta_info[key] for key in scene_metadata_fields}
        )
        if source_scene_metadata_sha256 != replay_scene_metadata_sha256:
            raise ValueError(
                "replayed scene metadata does not match the released trajectory"
            )
        renderer = runtime["prompt_renderer"](env, render_img_height=100)
        prompt_panel = fit_prompt(renderer.get_multi_modal_prompt_img())
        camera = scaled_camera(env.agent_cams["front"])
        restore_action_index: int | None = None
        if (
            family == "rearrange_then_restore"
            and int(env.task._deduped_achieved) >= int(env.task._n_deduped_goals)
        ):
            restore_action_index = 0
        current_phase = semantic_phase_index(env, family, steps)
        action_stage_indices: list[int] = []
        tick = 0

        def capture(phase: int) -> None:
            captures.append(
                {
                    "state_id": int(
                        runtime["pybullet"].saveState(physicsClientId=env.client_id)
                    ),
                    "phase": int(phase),
                    "sim_step": int(env.step_counter),
                }
            )

        # The reset state is not necessarily the first semantic stage.  Rare
        # one-action rearrange trajectories start with the reference layout
        # already satisfied, so their first visible stage is restore.
        capture(current_phase)
        original_step_simulation = env.step_simulation

        def recording_step_simulation() -> None:
            nonlocal tick
            original_step_simulation()
            tick += 1
            if tick % CAPTURE_EVERY_SIM_STEPS == 0:
                capture(current_phase)

        env.step_simulation = recording_step_simulation
        final_info = env._get_info()
        for phase in range(steps):
            if (
                family == "rearrange_then_restore"
                and restore_action_index is None
                and int(env.task._deduped_achieved)
                >= int(env.task._n_deduped_goals)
            ):
                restore_action_index = phase
            current_phase = semantic_phase_index(env, family, steps)
            action_stage_indices.append(current_phase)
            action = {key: value[phase] for key, value in actions.items()}
            _, _, _, final_info = env.step(action=action, skip_oracle=False)
            if final_info["success"] and not final_info["failure"]:
                current_phase = len(
                    phase_labels(
                        family,
                        steps,
                        restore_action_index=restore_action_index,
                    )
                )
            else:
                current_phase = semantic_phase_index(env, family, steps)
            capture(current_phase)
        if not final_info["success"] or final_info["failure"]:
            raise ValueError("released oracle action replay did not finish successfully")
        labels = phase_labels(
            family,
            steps,
            restore_action_index=restore_action_index,
        )

        for row in captures:
            runtime["pybullet"].restoreState(
                row["state_id"], physicsClientId=env.client_id
            )
            color, _, _ = env.render_camera(camera)
            row["rgb"] = np.transpose(color, (1, 2, 0)).copy()
            runtime["pybullet"].removeState(
                row["state_id"], physicsClientId=env.client_id
            )
            del row["state_id"]

        selected, selection = choose_frames(captures)
        frame_rate = output_frame_rate(len(selected))
        input_frames = temporary_root / "input_frames"
        target_frames = temporary_root / "target_frames"
        input_frames.mkdir()
        target_frames.mkdir()
        input_pixels = hashlib.sha256()
        target_pixels = hashlib.sha256()
        reference_image = temporary_root / "reference_image.png"
        Image.fromarray(prompt_panel, mode="RGB").save(reference_image, compress_level=6)
        phase_counts: dict[str, int] = {}
        selected_phases: list[int] = []
        selected_sim_steps: list[int] = []
        for frame_index, row in enumerate(selected):
            phase = int(row["phase"])
            selected_phases.append(phase)
            selected_sim_steps.append(int(row["sim_step"]))
            phase_counts[str(phase)] = phase_counts.get(str(phase), 0) + 1
            input_rgb = np.concatenate(
                [
                    row["rgb"],
                    status_panel(
                        family,
                        phase,
                        steps,
                        annotated=False,
                        restore_action_index=restore_action_index,
                    ),
                ],
                axis=0,
            )
            target_rgb = np.concatenate(
                [
                    row["rgb"],
                    status_panel(
                        family,
                        phase,
                        steps,
                        annotated=True,
                        restore_action_index=restore_action_index,
                    ),
                ],
                axis=0,
            )
            input_pixels.update(input_rgb.tobytes())
            target_pixels.update(target_rgb.tobytes())
            Image.fromarray(input_rgb, mode="RGB").save(
                input_frames / f"frame_{frame_index:03d}.png", compress_level=6
            )
            Image.fromarray(target_rgb, mode="RGB").save(
                target_frames / f"frame_{frame_index:03d}.png", compress_level=6
            )

        input_video = temporary_root / "input_video.mp4"
        target_video = temporary_root / "target_video.mp4"
        encode(input_frames, input_video, frame_rate)
        encode(target_frames, target_video, frame_rate)
        shutil.rmtree(input_frames)
        shutil.rmtree(target_frames)
        return {
            "reference_image": reference_image,
            "input_video": input_video,
            "target_video": target_video,
            "seed": seed,
            "steps": steps,
            "phase_labels": list(labels),
            "action_stage_indices": action_stage_indices,
            "restore_action_index": restore_action_index,
            "member_hashes": member_hashes,
            "prompt_match": True,
            "prompt_assets_match": True,
            "source_prompt_assets_sha256": source_prompt_assets_sha256,
            "replay_prompt_assets_sha256": replay_prompt_assets_sha256,
            "scene_metadata_match": True,
            "source_scene_metadata_sha256": source_scene_metadata_sha256,
            "replay_scene_metadata_sha256": replay_scene_metadata_sha256,
            "success": True,
            "failure": False,
            "prompt_panel_pixel_sha256": hashlib.sha256(prompt_panel.tobytes()).hexdigest(),
            "reference_image_pixel_sha256": hashlib.sha256(prompt_panel.tobytes()).hexdigest(),
            "input_decoded_pixel_sha256": input_pixels.hexdigest(),
            "target_decoded_pixel_sha256": target_pixels.hexdigest(),
            "phase_frame_counts": phase_counts,
            "selected_phases": selected_phases,
            "selected_sim_steps": selected_sim_steps,
            "selection": selection,
            "frame_rate": frame_rate,
            "elapsed_seconds": time.monotonic() - started,
        }
    finally:
        env.close()


def _metadata(
    *, candidate: dict[str, Any], selection_record: dict[str, Any] | None,
    source_manifest: dict[str, Any], render: dict[str, Any], commit: str,
) -> dict[str, Any]:
    family = candidate["family"]
    trajectory_id = candidate["trajectory_id"]
    ordinal = candidate["population_ordinal"]
    sample_id = f"{TASK_PREFIX}_{ordinal:09d}"
    archive = source_manifest["archive"]
    relative_directory = f"vima_v6/{family}/{trajectory_id}"
    optional: dict[str, Any] = {
        "source_identity": {
            "revision": SOURCE_REVISION,
            "archive_bytes": archive["bytes"],
            "archive_sha256": archive["sha256"],
            "archive_version_id": archive["version_id"],
            "archive_etag": archive["etag"],
            "source_population_inventory_digest": POPULATION_INVENTORY_DIGEST,
            "eligible_population_inventory_sha256": source_manifest[
                "eligibility_inventory"
            ]["file_sha256"],
            "eligible_population_inventory_digest": source_manifest[
                "eligibility_inventory"
            ]["inventory_digest"],
            "trajectory_relative_directory": relative_directory,
            "member_sha256": render["member_hashes"],
        },
        "trajectory": {
            "family": family,
            "trajectory_id": trajectory_id,
            "population_ordinal": ordinal,
            "eligible_population_ordinal": candidate[
                "eligible_population_ordinal"
            ],
            "seed": render["seed"],
            "oracle_action_count": render["steps"],
            "oracle_replay_success": render["success"],
            "prompt_match": render["prompt_match"],
            "prompt_assets_match": render["prompt_assets_match"],
            "scene_metadata_match": render["scene_metadata_match"],
        },
        "temporal_mapping": {
            "policy": "retain every native replay capture in exact order without dropping, repeating, reordering, or interpolation; raise frame rate only as needed to cap playback at ten seconds",
            "capture_every_sim_steps": CAPTURE_EVERY_SIM_STEPS,
            **render["selection"],
            "selected_sim_steps": render["selected_sim_steps"],
            "selected_phase_indices": render["selected_phases"],
            "reference_image": "the exact resolved VIMA multimodal prompt shown once as a static image",
            "input_frame_i": "replayed scene state i plus a neutral bottom band",
            "target_frame_i": "the same scene state i plus its English progress annotation",
        },
        "annotation": {
            "phase_labels": render["phase_labels"],
            "action_stage_indices": render["action_stage_indices"],
            "restore_action_index": render["restore_action_index"],
            "phase_frame_counts": render["phase_frame_counts"],
            "completed_label": "COMPLETE - all ordered subgoals satisfied",
            "panel_position": "below the 960x480 robot scene",
            "language": "English",
        },
        "rendering": {
            "main_resolution": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
            "reference_resolution": [REFERENCE_WIDTH, REFERENCE_HEIGHT],
            "reference_prompt_band_height": PROMPT_HEIGHT,
            "scene_height": SCENE_HEIGHT,
            "status_band_height": STATUS_HEIGHT,
            "base_fps": BASE_FPS,
            "max_duration_seconds": MAX_DURATION_SECONDS,
            "fps": float(render["frame_rate"]),
            "frame_rate_rational": (
                f"{render['frame_rate'].numerator}/{render['frame_rate'].denominator}"
            ),
            "frame_count": render["selection"]["selected_frame_count"],
            "duration_seconds": (
                render["selection"]["selected_frame_count"]
                / float(render["frame_rate"])
            ),
            "visible_robot_arm": True,
            "camera_noise": False,
            "ffmpeg": "imageio-ffmpeg 0.4.9 bundled binary; libx264 CRF 17 slow; one thread; bitexact flags",
            "prompt_panel_pixel_sha256": render["prompt_panel_pixel_sha256"],
            "reference_image_pixel_sha256": render["reference_image_pixel_sha256"],
            "input_decoded_pixel_sha256": render["input_decoded_pixel_sha256"],
            "target_decoded_pixel_sha256": render["target_decoded_pixel_sha256"],
        },
        "replay_runtime": {
            "vima_bench_commit": VIMA_BENCH_COMMIT,
            "vima_bench_archive_sha256": VIMA_BENCH_ARCHIVE_SHA256,
            "vima_bench_archive_uri": source_manifest["runtime_source"]["s3_uri"],
            "vima_bench_archive_version_id": source_manifest["runtime_source"]["version_id"],
            "released_xyz_actions_preserved": True,
            "source_prompt_assets_sha256": render["source_prompt_assets_sha256"],
            "replay_prompt_assets_sha256": render["replay_prompt_assets_sha256"],
            "source_scene_metadata_sha256": render["source_scene_metadata_sha256"],
            "replay_scene_metadata_sha256": render["replay_scene_metadata_sha256"],
            "compatibility_shim": "widen only the public Gym action validation schema from XY to XYZ; PickPlace execution semantics are unchanged",
            "unsafe_pickle_boundary": "explicitly authorized isolated Task 375 EC2 worker only",
        },
    }
    if selection_record is not None:
        optional["gate_b_selection"] = {
            "oracle_action_count": selection_record["oracle_action_count"],
            "expected_restore_action_index": selection_record[
                "expected_restore_action_index"
            ],
            "strata": selection_record["strata"],
            "selection_reason": selection_record["selection_reason"],
        }
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": "VIMA/VIMA-Data",
            "split": family,
            "sample_id": f"{family}/{trajectory_id}",
            "uri": f"{archive['s3_uri']}?versionId={archive['version_id']}#{relative_directory}",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": OUTPUT_WIDTH,
                "height": OUTPUT_HEIGHT,
                "fps": float(render["frame_rate"]),
                "num_frames": render["selection"]["selected_frame_count"],
            },
            "target": {
                "file": "target_video.mp4",
                "width": OUTPUT_WIDTH,
                "height": OUTPUT_HEIGHT,
                "fps": float(render["frame_rate"]),
                "num_frames": render["selection"]["selected_frame_count"],
            },
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": "reference/reference_image.png",
                    "mime_type": "image/png",
                    "bytes": render["reference_image"].stat().st_size,
                    "sha256": sha256_file(render["reference_image"]),
                    "properties": {
                        "width": REFERENCE_WIDTH,
                        "height": REFERENCE_HEIGHT,
                    },
                }
            ],
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _resume_record(
    destination: Path, *, candidate: dict[str, Any], commit: str,
    source_manifest: dict[str, Any],
) -> dict[str, Any]:
    metadata = validate_sample(destination, expected_commit=commit)
    source = metadata["source"]
    archive = source_manifest["archive"]
    if source["sample_id"] != f"{candidate['family']}/{candidate['trajectory_id']}":
        raise ValueError("existing sample source identity collision")
    trajectory = metadata["optional"].get("trajectory")
    if not isinstance(trajectory, dict) or {
        "family": trajectory.get("family"),
        "trajectory_id": trajectory.get("trajectory_id"),
        "population_ordinal": trajectory.get("population_ordinal"),
        "eligible_population_ordinal": trajectory.get(
            "eligible_population_ordinal"
        ),
    } != {
        "family": candidate["family"],
        "trajectory_id": candidate["trajectory_id"],
        "population_ordinal": candidate["population_ordinal"],
        "eligible_population_ordinal": candidate[
            "eligible_population_ordinal"
        ],
    }:
        raise ValueError("existing sample trajectory identity collision")
    if "oracle_action_count" in candidate and (
        trajectory.get("oracle_action_count") != candidate["oracle_action_count"]
        or metadata["optional"].get("annotation", {}).get("restore_action_index")
        != candidate.get("restore_action_index", candidate.get("expected_restore_action_index"))
    ):
        raise ValueError("existing sample replay structure collision")
    source_identity = metadata["optional"]["source_identity"]
    if source_identity["archive_sha256"] != archive["sha256"]:
        raise ValueError("existing sample archive identity collision")
    if (
        source_identity.get("eligible_population_inventory_sha256")
        != source_manifest["eligibility_inventory"]["file_sha256"]
        or source_identity.get("eligible_population_inventory_digest")
        != source_manifest["eligibility_inventory"]["inventory_digest"]
    ):
        raise ValueError("existing sample eligible population identity collision")
    if metadata["optional"]["replay_runtime"]["vima_bench_commit"] != VIMA_BENCH_COMMIT:
        raise ValueError("existing sample runtime identity collision")
    if "strata" in candidate and metadata["optional"].get("gate_b_selection") != {
        "oracle_action_count": candidate["oracle_action_count"],
        "expected_restore_action_index": candidate["expected_restore_action_index"],
        "strata": candidate["strata"],
        "selection_reason": candidate["selection_reason"],
    }:
        raise ValueError("existing sample Gate B selection evidence collision")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("existing sample Prompt collision")
    return {
        "sample_id": metadata["sample_id"],
        "resumed": True,
        "path": str(destination),
        "source_sample_id": source["sample_id"],
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
    }


def validate_selection_replay(
    selection_record: dict[str, Any], render: dict[str, Any]
) -> None:
    if (
        selection_record["oracle_action_count"] != render["steps"]
        or selection_record["expected_restore_action_index"]
        != render["restore_action_index"]
    ):
        raise ValueError(
            "replayed action count or restore boundary differs from Gate B selection"
        )


def validate_eligible_replay(
    eligible_record: dict[str, Any], render: dict[str, Any]
) -> None:
    expected_boundary = eligible_record.get(
        "restore_action_index",
        eligible_record.get("expected_restore_action_index"),
    )
    if (
        eligible_record["oracle_action_count"] != render["steps"]
        or expected_boundary != render["restore_action_index"]
    ):
        raise ValueError(
            "fresh replay action count or restore boundary differs from the eligibility census"
        )


def generate(
    *, data_root: Path, source_archive: Path, source_manifest_path: Path,
    population_inventory_path: Path, eligible_population_path: Path,
    vima_bench_root: Path, vima_bench_archive: Path, output_root: Path, commit: str,
    allow_trusted_vima_pickle: bool, formal: bool,
    selection_path: Path | None = None, num_samples: int | None = None,
    source_extraction_report_path: Path | None = None,
) -> list[dict[str, Any]]:
    if not allow_trusted_vima_pickle:
        raise ValueError("VIMA pickle loading requires --allow-trusted-vima-pickle")
    if selection_path is not None and num_samples is not None:
        raise ValueError("selection_path and num_samples are mutually exclusive")
    source_manifest = load_source_manifest(source_manifest_path)
    population_inventory = load_population_inventory(population_inventory_path)
    eligible_population = load_eligible_population(
        eligible_population_path,
        source_manifest=source_manifest,
        population_inventory=population_inventory,
    )
    archive_identity = verify_source_archive(source_archive)
    verify_vima_bench_checkout(vima_bench_root, vima_bench_archive)
    runtime = load_vima_runtime(vima_bench_root)
    selection_records = (
        load_selection(selection_path, population_inventory, eligible_population)
        if selection_path
        else None
    )
    candidates: list[dict[str, Any]]
    if selection_records is not None:
        candidates = selection_records
    else:
        candidates = eligible_candidates(eligible_population, num_samples)
    if formal and source_extraction_report_path is None:
        raise ValueError("formal generation requires a source extraction report")
    if source_extraction_report_path is not None:
        validate_source_extraction(
            source_extraction_report_path,
            data_root=data_root,
            archive_identity=archive_identity,
            candidates=candidates,
            source_manifest=source_manifest,
        )
    expected_destinations = {
        f"{TASK_PREFIX}_{candidate['population_ordinal']:09d}": candidate
        for candidate in candidates
    }
    if len(expected_destinations) != len(candidates):
        raise ValueError("generation candidates contain duplicate population ordinals")
    resumed_records: dict[str, dict[str, Any]] = {}
    if os.path.lexists(output_root):
        if not output_root.is_dir() or output_root.is_symlink():
            raise ValueError("generation output root is not a real directory")
        observed_entries = sorted(output_root.iterdir(), key=lambda path: path.name)
        if any(
            not path.is_dir()
            or path.is_symlink()
            or path.name not in expected_destinations
            for path in observed_entries
        ):
            raise ValueError("generation output root contains an unexpected or partial entry")
        for path in observed_entries:
            resumed_records[path.name] = _resume_record(
                path,
                candidate=expected_destinations[path.name],
                commit=commit,
                source_manifest=source_manifest,
            )
    output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for candidate in candidates:
        ordinal = candidate["population_ordinal"]
        sample_id = f"{TASK_PREFIX}_{ordinal:09d}"
        destination = output_root / sample_id
        if sample_id in resumed_records:
            results.append(resumed_records[sample_id])
            continue
        with tempfile.TemporaryDirectory(prefix="task375-replay-") as directory:
            render = _render_trajectory(
                family=candidate["family"],
                trajectory_id=candidate["trajectory_id"],
                data_root=data_root,
                runtime=runtime,
                temporary_root=Path(directory),
            )
            validate_eligible_replay(candidate, render)
            if selection_records is not None:
                validate_selection_replay(candidate, render)
            metadata = _metadata(
                candidate=candidate,
                selection_record=candidate if selection_records is not None else None,
                source_manifest=source_manifest,
                render=render,
                commit=commit,
            )
            sample = TaskSample(
                sample_id=sample_id,
                input_video=render["input_video"],
                target_video=render["target_video"],
                reference_image=render["reference_image"],
                prompt=PROMPT,
                metadata=metadata,
            )
            path, resumed = write_sample(sample, output_root)
        results.append(
            {
                "sample_id": sample_id,
                "resumed": resumed,
                "path": str(path),
                "source_sample_id": metadata["source"]["sample_id"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "seed": render["seed"],
                "steps": render["steps"],
                "raw_capture_count": render["selection"]["raw_capture_count"],
                "unique_scene_count": render["selection"]["unique_scene_count"],
                "phase_aware_unique_state_count": render["selection"][
                    "phase_aware_unique_state_count"
                ],
                "selected_unique_scene_count": render["selection"][
                    "selected_unique_scene_count"
                ],
                "selected_unique_annotated_state_count": render["selection"][
                    "selected_unique_annotated_state_count"
                ],
                "repeated_frame_slots": render["selection"]["repeated_frame_slots"],
                "elapsed_seconds": render["elapsed_seconds"],
            }
        )
    return results
