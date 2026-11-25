"""Load the immutable CoinVE publisher-row and member inventory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .config import (
    DATASET,
    EXPECTED_ARCHIVE_CATALOG_SHA256,
    EXPECTED_ARCHIVES,
    EXPECTED_GATE_B_SAMPLES,
    EXPECTED_METADATA_BYTES,
    EXPECTED_METADATA_ROWS,
    EXPECTED_METADATA_SHA256,
    EXPECTED_VIDEO_ARCHIVE_BYTES,
    EXPECTED_VIDEO_ARCHIVES,
    FULL_RAW_SLICE,
    MIN_NATIVE_FRAMES,
    SOURCE_LICENSE,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)


SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")


def canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _require_sha(value: object, field: str) -> str:
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _validate_raw(
    record: object,
    expected_sha: str,
    expected_size: int,
    *,
    raw_slice: str,
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("source inventory Raw binding is absent")
    required = {
        "uri",
        "bucket",
        "key",
        "version_id",
        "etag",
        "size",
        "sha256",
        "encryption",
        "owner_tag",
    }
    if set(record) != required:
        raise ValueError("source inventory Raw binding fields differ")
    if (
        record["bucket"] != "__OMNI_TV2V_BUCKET__"
        or not str(record["key"]).startswith(
            "raw/taxonomy/Task_402_compositional_multi_instruction_video_editing_data-pipeline/"
            f"coinve-200k/{SOURCE_REVISION}/{raw_slice}/"
        )
        or not record["version_id"]
        or f"?versionId={record['version_id']}" not in str(record["uri"])
        or int(record["size"]) != expected_size
        or record["sha256"] != expected_sha
        or record["encryption"] != "AES256"
        or record["owner_tag"] != "task-owner"
    ):
        raise ValueError("source inventory Raw identity differs")
    return record


def _validate_catalog(value: object) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        raise ValueError("Task 402 archive catalog is absent")
    if set(value) != {
        "schema_version",
        "dataset",
        "revision",
        "archives",
        "archive_count",
        "total_bytes",
        "catalog_sha256",
    }:
        raise ValueError("Task 402 archive catalog fields differ")
    unsigned = dict(value)
    observed_digest = unsigned.pop("catalog_sha256")
    if observed_digest != canonical_digest(unsigned):
        raise ValueError("Task 402 archive catalog digest differs")
    archives = value.get("archives")
    if (
        value.get("schema_version") != "task402-coinve-archive-catalog/1"
        or value.get("dataset") != DATASET
        or value.get("revision") != SOURCE_REVISION
        or observed_digest != EXPECTED_ARCHIVE_CATALOG_SHA256
        or not isinstance(archives, list)
        or value.get("archive_count") != EXPECTED_VIDEO_ARCHIVES
        or len(archives) != EXPECTED_VIDEO_ARCHIVES
        or value.get("total_bytes") != EXPECTED_VIDEO_ARCHIVE_BYTES
    ):
        raise ValueError("Task 402 official video-archive census differs")
    by_path: dict[str, dict[str, Any]] = {}
    role_counts = {"input": 0, "target": 0}
    total_bytes = 0
    for archive in archives:
        if not isinstance(archive, dict) or set(archive) != {
            "role",
            "path",
            "bytes",
            "lfs_sha256",
            "xet_hash",
        }:
            raise ValueError("Task 402 archive catalog row fields differ")
        role = archive["role"]
        path = archive["path"]
        expected_prefix = "src_videos/src_video_" if role == "input" else (
            "tgt_videos/tgt_video_" if role == "target" else None
        )
        _require_sha(archive["lfs_sha256"], "archive.lfs_sha256")
        _require_sha(archive["xet_hash"], "archive.xet_hash")
        if (
            expected_prefix is None
            or not isinstance(path, str)
            or re.fullmatch(re.escape(expected_prefix) + r"[0-9]{3}\.tar", path) is None
            or path in by_path
            or not isinstance(archive["bytes"], int)
            or archive["bytes"] <= 0
        ):
            raise ValueError("Task 402 archive catalog identity differs")
        by_path[path] = archive
        role_counts[role] += 1
        total_bytes += archive["bytes"]
    if role_counts != {"input": 74, "target": 41} or total_bytes != EXPECTED_VIDEO_ARCHIVE_BYTES:
        raise ValueError("Task 402 archive role/byte totals differ")
    return by_path


def _legacy_archive_map() -> dict[str, dict[str, Any]]:
    return {
        str(archive["path"]): {"role": role, **archive}
        for role, archive in EXPECTED_ARCHIVES.items()
    }


def _validate_media(
    role: str,
    item: object,
    *,
    archives: dict[str, dict[str, Any]],
    raw_slice: str,
) -> dict[str, Any]:
    if not isinstance(item, dict) or set(item) != {"logical_path", "member", "media", "raw_s3"}:
        raise ValueError(f"invalid {role} inventory record")
    logical = item["logical_path"]
    if not isinstance(logical, str) or not logical.endswith(".mp4"):
        raise ValueError(f"invalid {role} logical path")
    prefix = "src_videos/" if role == "input" else "tgt_videos/"
    if not logical.startswith(prefix):
        raise ValueError(f"unexpected {role} logical path")
    member = item["member"]
    media = item["media"]
    if not isinstance(member, dict) or not isinstance(media, dict):
        raise ValueError(f"invalid {role} member/media facts")
    member_required = {
        "archive_path",
        "archive_bytes",
        "archive_lfs_sha256",
        "archive_xet_hash",
        "member_id",
        "member_index",
        "member_path",
        "header_offset",
        "data_offset",
        "size",
        "sha256",
    }
    if set(member) != member_required:
        raise ValueError(f"invalid {role} member fields")
    member_sha = _require_sha(member["sha256"], f"{role}.member.sha256")
    _require_sha(member["archive_lfs_sha256"], f"{role}.archive_lfs_sha256")
    _require_sha(member["archive_xet_hash"], f"{role}.archive_xet_hash")
    archive = archives.get(str(member["archive_path"]))
    if (
        archive is None
        or archive["role"] != role
        or int(member["archive_bytes"]) != archive["bytes"]
        or member["archive_lfs_sha256"] != archive["lfs_sha256"]
        or member["archive_xet_hash"] != archive["xet_hash"]
        or PurePosixPath(str(member["member_path"])).name != PurePosixPath(logical).name
        or int(member["member_index"]) < 0
        or int(member["header_offset"]) < 0
        or int(member["data_offset"]) != int(member["header_offset"]) + 512
        or int(member["size"]) <= 0
        or str(member["member_id"])
        != (
            f"{member['archive_path']}#{member['member_index']}:"
            f"{member['member_path']}@{member['data_offset']}+{member['size']}"
        )
    ):
        raise ValueError(f"invalid {role} exact member identity")
    media_sha = _require_sha(media.get("sha256"), f"{role}.media.sha256")
    _require_sha(media.get("timeline_sha256"), f"{role}.media.timeline_sha256")
    if (
        media_sha != member_sha
        or int(media.get("size", 0)) != int(member["size"])
        or int(media.get("num_frames", 0)) < MIN_NATIVE_FRAMES
        or min(int(media.get("width", 0)), int(media.get("height", 0))) <= 0
        or not media.get("avg_frame_rate")
        or media.get("full_decode") != "PASS"
    ):
        raise ValueError(f"invalid {role} native media facts")
    _validate_raw(
        item["raw_s3"],
        member_sha,
        int(member["size"]),
        raw_slice=raw_slice,
    )
    return item


def load_inventory(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    schema_version = value.get("schema_version")
    if schema_version not in {
        "task402-coinve-source-inventory/1",
        "task402-coinve-source-inventory/2",
    }:
        raise ValueError("unsupported Task 402 source inventory")
    unsigned = dict(value)
    observed_digest = unsigned.pop("inventory_sha256", None)
    if observed_digest != canonical_digest(unsigned):
        raise ValueError("Task 402 source inventory digest differs")
    if (
        value.get("task_id") != TASK_ID
        or value.get("task_name") != TASK_NAME
        or value.get("dataset") != DATASET
        or value.get("revision") != SOURCE_REVISION
        or value.get("license") != SOURCE_LICENSE
        or value.get("commercial_use_cleared") is not False
    ):
        raise ValueError("Task 402 source identity or rights status differs")
    metadata = value.get("metadata", {})
    if (
        metadata.get("path") != "metadata_coinve200k.jsonl"
        or metadata.get("sha256") != EXPECTED_METADATA_SHA256
        or metadata.get("rows") != EXPECTED_METADATA_ROWS
        or not isinstance(metadata.get("selected_rows_s3"), dict)
    ):
        raise ValueError("Task 402 metadata identity differs")
    selected_rows_sha = _require_sha(
        metadata.get("selected_rows_sha256"), "metadata.selected_rows_sha256"
    )
    scope = value.get("scope")
    if schema_version == "task402-coinve-source-inventory/1":
        raw_slice = "gate-b/eligible-v2"
        archives = _legacy_archive_map()
    else:
        raw_slice = value.get("raw_slice")
        if scope != "full" or raw_slice != FULL_RAW_SLICE:
            raise ValueError("Task 402 full inventory Raw slice differs")
        if not isinstance(value.get("builder_commit"), str) or COMMIT.fullmatch(
            value["builder_commit"]
        ) is None:
            raise ValueError("builder_commit must be a full lowercase commit SHA")
        archives = _validate_catalog(value.get("archive_catalog"))
        if (
            metadata.get("bytes") != EXPECTED_METADATA_BYTES
            or selected_rows_sha != EXPECTED_METADATA_SHA256
        ):
            raise ValueError("Task 402 full metadata byte identity differs")
    selected_rows_size = (
        EXPECTED_METADATA_BYTES
        if schema_version.endswith("/2")
        else int(metadata["selected_rows_s3"].get("size", 0))
    )
    _validate_raw(
        metadata["selected_rows_s3"],
        selected_rows_sha,
        selected_rows_size,
        raw_slice=raw_slice,
    )
    samples = value.get("samples")
    if (
        not isinstance(samples, list)
        or value.get("sample_count") != len(samples)
        or scope not in {"gate-b", "full"}
        or (scope == "gate-b" and len(samples) != EXPECTED_GATE_B_SAMPLES)
        or (schema_version.endswith("/1") and scope == "full" and len(samples) != EXPECTED_METADATA_ROWS)
    ):
        raise ValueError("Task 402 source inventory count differs")
    if schema_version.endswith("/2"):
        census = value.get("census")
        if not isinstance(census, dict) or set(census) != {
            "metadata_rows",
            "inspected_rows",
            "eligible_rows",
            "rejected_rows",
            "rejection_reason_counts",
            "accepted_indices_sha256",
            "status_receipt_sha256",
            "status_receipt_bytes",
            "status_receipt_s3",
        }:
            raise ValueError("Task 402 full census receipt fields differ")
        reasons = census["rejection_reason_counts"]
        if (
            census["metadata_rows"] != EXPECTED_METADATA_ROWS
            or census["inspected_rows"] != EXPECTED_METADATA_ROWS
            or census["eligible_rows"] != len(samples)
            or census["rejected_rows"] != EXPECTED_METADATA_ROWS - len(samples)
            or not isinstance(reasons, dict)
            or any(not isinstance(key, str) or not key for key in reasons)
            or any(not isinstance(count, int) or count <= 0 for count in reasons.values())
            or sum(reasons.values()) != census["rejected_rows"]
        ):
            raise ValueError("Task 402 full census totals differ")
        _require_sha(census["accepted_indices_sha256"], "census.accepted_indices_sha256")
        status_sha = _require_sha(census["status_receipt_sha256"], "census.status_receipt_sha256")
        if not isinstance(census["status_receipt_bytes"], int) or census["status_receipt_bytes"] <= 0:
            raise ValueError("Task 402 full census receipt byte count differs")
        _validate_raw(
            census["status_receipt_s3"],
            status_sha,
            census["status_receipt_bytes"],
            raw_slice=raw_slice,
        )
    candidate_indices: set[int] = set()
    targets: set[str] = set()
    instruction_counts: list[int] = []
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Task 402 sample inventory row is not an object")
        index = sample.get("candidate_index")
        line_number = sample.get("metadata_line_number")
        instructions = sample.get("instruction")
        operations = sample.get("instruction_operation")
        objects = sample.get("instruction_object")
        if (
            not isinstance(index, int)
            or line_number != index + 1
            or index in candidate_indices
            or not isinstance(instructions, list)
            or not 2 <= len(instructions) <= 5
            or any(
                not isinstance(item, str)
                or not item
                or item != item.strip()
                or "\n" in item
                or "\r" in item
                for item in instructions
            )
            or not isinstance(operations, list)
            or not isinstance(objects, list)
            or len(operations) != len(instructions)
            or len(objects) != len(instructions)
            or sample.get("instruction_count") != len(instructions)
        ):
            raise ValueError("Task 402 metadata row/instruction contract differs")
        candidate_indices.add(index)
        instruction_counts.append(len(instructions))
        _require_sha(sample.get("metadata_line_sha256"), "metadata_line_sha256")
        prompt = "\n".join(instructions)
        if sample.get("prompt_sha256") != hashlib.sha256(prompt.encode("utf-8")).hexdigest():
            raise ValueError("Task 402 ordered Prompt digest differs")
        input_item = _validate_media(
            "input", sample.get("input"), archives=archives, raw_slice=raw_slice
        )
        target_item = _validate_media(
            "target", sample.get("target"), archives=archives, raw_slice=raw_slice
        )
        if (
            sample.get("source_video_path") != input_item["logical_path"]
            or sample.get("edited_video_path") != target_item["logical_path"]
            or target_item["logical_path"] in targets
            or input_item["media"]["sha256"] == target_item["media"]["sha256"]
        ):
            raise ValueError("Task 402 publisher pair identity differs")
        source_stem = PurePosixPath(input_item["logical_path"]).stem
        if re.fullmatch(
            re.escape(source_stem) + r"_[0-9a-f]{8}\.mp4",
            PurePosixPath(target_item["logical_path"]).name,
        ) is None:
            raise ValueError("Task 402 publisher target naming relation differs")
        targets.add(target_item["logical_path"])
        for field in (
            "width",
            "height",
            "avg_frame_rate",
            "num_frames",
            "stream_duration",
            "format_duration",
            "timeline_sha256",
        ):
            if input_item["media"][field] != target_item["media"][field]:
                raise ValueError(f"Task 402 pair does not preserve {field}")
        required_pair_facts = {
            "same_metadata_row",
            "publisher_target_not_generated",
            "native_full_media_copied",
            "native_minimum_81_frames",
            "frame_count_equal",
            "timeline_equal",
            "geometry_equal",
            "no_reference",
            "no_transcode",
            "no_interpolation",
            "no_repeated_frame_padding",
        }
        pair = sample.get("pair_validation", {})
        if set(pair) != required_pair_facts or not all(pair.values()):
            raise ValueError("Task 402 pair-validation receipt differs")
    if scope == "gate-b" and sorted(instruction_counts) != [2, 2, 3, 3, 4, 4, 5, 5]:
        raise ValueError("Task 402 Gate B instruction-count coverage differs")
    if schema_version.endswith("/2"):
        accepted_indices_sha256 = hashlib.sha256(
            json.dumps(sorted(candidate_indices), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if value["census"]["accepted_indices_sha256"] != accepted_indices_sha256:
            raise ValueError("Task 402 full accepted-index digest differs")
    return value
