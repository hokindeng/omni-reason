"""Task-level source planning; real-source materialization remains fail closed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import config


SOURCE_CONTRACT_PATH = (
    Path(__file__).resolve().parents[2] / "manifests" / "source_contract_v2.json"
)


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_sha256(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} is not a lowercase hexadecimal SHA-256")
    return value


def _require_int(
    value: Any,
    field: str,
    *,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return value


def _committed_census_trust(
    contract_bytes: bytes | None = None,
) -> tuple[str, str | None]:
    """Load the reviewable trust root; a self-reported census is never its own root."""

    try:
        content = (
            SOURCE_CONTRACT_PATH.read_bytes()
            if contract_bytes is None
            else contract_bytes
        )
        contract = json.loads(content.decode("utf-8", errors="strict"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("cannot read committed Task 431 source contract") from error
    if not isinstance(contract, dict) or contract.get("schema_version") != (
        "task431-source-contract/2"
    ):
        raise ValueError("invalid committed Task 431 source contract")
    source_status = contract.get("source_status")
    trusted = contract.get("trusted_census_sha256")
    if source_status == "BLOCKED":
        if trusted is not None:
            raise ValueError("blocked source contract cannot contain a trusted census")
        return source_status, None
    if source_status == "PASS":
        return source_status, _require_sha256(
            trusted,
            "source_contract.trusted_census_sha256",
        )
    raise ValueError("committed source contract has unsupported source_status")


def _url_session_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty HTTPS URL")
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError(f"{field} is not a stable HTTPS source URL")
    name = Path(parsed.path).name
    if not name.lower().endswith(".mp4") or len(name) <= 4:
        raise ValueError(f"{field} is not an MP4 URL")
    return name[:-4]


def _load_census(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "task",
        "gate_a_design_status",
        "status",
        "gate_b_source_inventory_ready",
        "source",
        "aggregate",
        "candidate_contract",
        "sessions",
        "candidates",
        "blockers",
        "census_sha256",
    }:
        raise ValueError("census has missing or forbidden top-level fields")
    if value.get("schema_version") != "task431-source-census/2":
        raise ValueError("unsupported Task 431 census schema")
    task = value.get("task", {})
    if task != {"id": config.TASK_ID, "name": config.TASK_NAME}:
        raise ValueError("census Task identity mismatch")
    if value.get("gate_a_design_status") != "PASS":
        raise ValueError("census Gate A design status is not PASS")
    census_sha256 = _require_sha256(
        value.get("census_sha256"), "census.census_sha256"
    )
    unsigned = dict(value)
    unsigned.pop("census_sha256", None)
    if _canonical_digest(unsigned) != census_sha256:
        raise ValueError("census digest mismatch")

    status = value.get("status")
    if status not in {"PASS", "BLOCKED_VIDEO_INVENTORY"}:
        raise ValueError(f"unsupported census status: {status!r}")
    source = value.get("source")
    if not isinstance(source, dict):
        raise ValueError("census source must be an object")
    if set(source) != {
        "dataset",
        "session_count",
        "video_inventory_bound",
        "identity",
        "identity_sha256",
    }:
        raise ValueError("census source has missing or forbidden fields")
    if source.get("dataset") != config.DATASET_NAME:
        raise ValueError("census source dataset mismatch")
    identity = source.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("census source identity must be an object")
    if set(identity) != {"dataset", "gaze_archive", "video_links", "video_inventory"}:
        raise ValueError("source identity has missing or forbidden fields")
    if identity.get("dataset") != config.DATASET_NAME:
        raise ValueError("source identity dataset mismatch")
    source_identity_sha256 = _require_sha256(
        source.get("identity_sha256"), "source.identity_sha256"
    )
    if _canonical_digest(identity) != source_identity_sha256:
        raise ValueError("source identity digest mismatch")

    gaze_archive = identity.get("gaze_archive")
    video_links = identity.get("video_links")
    video_inventory = identity.get("video_inventory")
    if not isinstance(gaze_archive, dict) or not isinstance(video_links, dict):
        raise ValueError("census source identity lacks archive or video links")
    if set(gaze_archive) != {"bytes", "sha256"}:
        raise ValueError("gaze archive identity has missing or forbidden fields")
    gaze_bytes = gaze_archive.get("bytes")
    if isinstance(gaze_bytes, bool) or not isinstance(gaze_bytes, int) or gaze_bytes <= 0:
        raise ValueError("gaze archive byte count is invalid")
    if set(video_links) != {
        "bytes",
        "content_sha256",
        "uri_inventory_sha256",
        "rows",
    }:
        raise ValueError("video links identity has missing or forbidden fields")
    video_links_bytes = video_links.get("bytes")
    if (
        isinstance(video_links_bytes, bool)
        or not isinstance(video_links_bytes, int)
        or video_links_bytes <= 0
    ):
        raise ValueError("video links byte count is invalid")
    gaze_archive_sha256 = _require_sha256(
        gaze_archive.get("sha256"), "source.identity.gaze_archive.sha256"
    )
    video_links_content_sha256 = _require_sha256(
        video_links.get("content_sha256"),
        "source.identity.video_links.content_sha256",
    )
    video_links_uri_inventory_sha256 = _require_sha256(
        video_links.get("uri_inventory_sha256"),
        "source.identity.video_links.uri_inventory_sha256",
    )
    link_rows = video_links.get("rows")
    if not isinstance(link_rows, list) or not link_rows:
        raise ValueError("video link identity rows must be a non-empty list")
    if _canonical_digest(link_rows) != video_links_uri_inventory_sha256:
        raise ValueError("video link URI inventory digest mismatch")
    links_by_session: dict[str, str] = {}
    for row in link_rows:
        if not isinstance(row, dict):
            raise ValueError("video link identity row must be an object")
        if set(row) != {"session_id", "source_url"}:
            raise ValueError("video link identity row has missing or forbidden fields")
        session_id = row.get("session_id")
        source_url = row.get("source_url")
        if (
            not isinstance(session_id, str)
            or not session_id
            or not isinstance(source_url, str)
            or not source_url
            or session_id in links_by_session
        ):
            raise ValueError("invalid or duplicate video link identity row")
        if _url_session_id(source_url, "video link source_url") != session_id:
            raise ValueError("video link URL stem disagrees with session_id")
        links_by_session[session_id] = source_url
    if list(links_by_session) != sorted(links_by_session):
        raise ValueError("video link identity rows are not canonically ordered")
    source_session_count = _require_int(
        source.get("session_count"),
        "source.session_count",
        minimum=1,
    )
    if source_session_count != len(links_by_session):
        raise ValueError("source session count disagrees with video link rows")
    if len(links_by_session) != config.EXPECTED_SESSIONS:
        raise ValueError(
            f"source census must contain exactly {config.EXPECTED_SESSIONS} sessions"
        )

    inventory_document_sha256: str | None = None
    inventory_rows_sha256: str | None = None
    inventory_by_session: dict[str, dict[str, Any]] = {}
    if video_inventory is not None:
        if not isinstance(video_inventory, dict):
            raise ValueError("video inventory identity must be an object or null")
        if set(video_inventory) != {
            "schema_version",
            "bytes",
            "document_sha256",
            "rows_sha256",
            "rows",
        }:
            raise ValueError("video inventory identity has missing or forbidden fields")
        if video_inventory.get("schema_version") != "task431-video-inventory/2":
            raise ValueError("unsupported embedded video inventory schema")
        inventory_bytes = video_inventory.get("bytes")
        if (
            isinstance(inventory_bytes, bool)
            or not isinstance(inventory_bytes, int)
            or inventory_bytes <= 0
        ):
            raise ValueError("video inventory byte count is invalid")
        inventory_document_sha256 = _require_sha256(
            video_inventory.get("document_sha256"),
            "source.identity.video_inventory.document_sha256",
        )
        inventory_rows_sha256 = _require_sha256(
            video_inventory.get("rows_sha256"),
            "source.identity.video_inventory.rows_sha256",
        )
        inventory_rows = video_inventory.get("rows")
        if not isinstance(inventory_rows, list) or not inventory_rows:
            raise ValueError("video inventory identity rows must be non-empty")
        if _canonical_digest(inventory_rows) != inventory_rows_sha256:
            raise ValueError("video inventory rows digest mismatch")
        for row in inventory_rows:
            if not isinstance(row, dict):
                raise ValueError("video inventory identity row must be an object")
            if set(row) != {
                "session_id",
                "source_url",
                "bytes",
                "sha256",
                "width",
                "height",
                "fps",
                "num_frames",
            }:
                raise ValueError(
                    "video inventory identity row has missing or forbidden fields"
                )
            session_id = row.get("session_id")
            if (
                not isinstance(session_id, str)
                or not session_id
                or session_id in inventory_by_session
            ):
                raise ValueError("invalid or duplicate video inventory identity row")
            _require_sha256(row.get("sha256"), f"inventory[{session_id}].sha256")
            for field in ("bytes", "num_frames"):
                field_value = row.get(field)
                if (
                    isinstance(field_value, bool)
                    or not isinstance(field_value, int)
                    or field_value <= 0
                ):
                    raise ValueError(f"inventory[{session_id}].{field} is invalid")
            if row.get("source_url") != links_by_session.get(session_id):
                raise ValueError("video inventory source_url disagrees with video links")
            if row.get("width") != config.SOURCE_VIDEO_WIDTH:
                raise ValueError("video inventory width disagrees with Task contract")
            if row.get("height") != config.SOURCE_VIDEO_HEIGHT:
                raise ValueError("video inventory height disagrees with Task contract")
            fps = row.get("fps")
            if (
                isinstance(fps, bool)
                or not isinstance(fps, (int, float))
                or float(fps) != float(config.SOURCE_VIDEO_FPS)
            ):
                raise ValueError("video inventory FPS disagrees with Task contract")
            inventory_by_session[session_id] = row
        if list(inventory_by_session) != sorted(inventory_by_session):
            raise ValueError("video inventory identity rows are not canonically ordered")
        if set(inventory_by_session) != set(links_by_session):
            raise ValueError("video inventory session set disagrees with video links")
        canonical_inventory = {
            "schema_version": "task431-video-inventory/2",
            "videos": inventory_rows,
        }
        encoded_inventory = (
            json.dumps(
                canonical_inventory,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
        if len(encoded_inventory) != inventory_bytes:
            raise ValueError("video inventory canonical byte count mismatch")
        if hashlib.sha256(encoded_inventory).hexdigest() != inventory_document_sha256:
            raise ValueError("video inventory canonical document digest mismatch")
    inventory_bound = source.get("video_inventory_bound")
    if inventory_bound is not (video_inventory is not None):
        raise ValueError("video inventory binding flag disagrees with source identity")
    if (status == "PASS") is not (video_inventory is not None):
        raise ValueError("census status disagrees with video inventory identity")
    if value.get("gate_b_source_inventory_ready") is not (status == "PASS"):
        raise ValueError("Gate B source-ready flag disagrees with census status")
    blockers = value.get("blockers")
    if not isinstance(blockers, list) or any(
        not isinstance(item, str) or not item for item in blockers
    ):
        raise ValueError("census blockers must be a list of non-empty strings")
    if (status == "PASS" and blockers) or (
        status == "BLOCKED_VIDEO_INVENTORY" and not blockers
    ):
        raise ValueError("census blockers disagree with census status")

    sessions = value.get("sessions")
    if not isinstance(sessions, list) or len(sessions) != config.EXPECTED_SESSIONS:
        raise ValueError("census sessions do not match the expected session count")
    sessions_by_id: dict[str, dict[str, Any]] = {}
    for row in sessions:
        if not isinstance(row, dict):
            raise ValueError("census session row must be an object")
        if set(row) != {
            "session_id",
            "format_version",
            "source_rows",
            "malformed_rows",
            "first_frame",
            "last_frame",
            "annotation_extent_frames",
            "frames_with_rows",
            "frames_with_valid_point",
            "duplicate_observations",
            "maximum_observations_per_frame",
            "invalid_point_rows",
            "state_rows",
            "window_valid_counts",
        }:
            raise ValueError("census session row has missing or forbidden fields")
        session_id = row.get("session_id")
        if (
            not isinstance(session_id, str)
            or session_id not in links_by_session
            or session_id in sessions_by_id
        ):
            raise ValueError("invalid, unknown, or duplicate census session row")
        if row.get("format_version") not in {"BeGaze-3.1", "BeGaze-3.4"}:
            raise ValueError(f"{session_id}: unsupported BeGaze format")
        integer_fields = (
            "source_rows",
            "malformed_rows",
            "first_frame",
            "last_frame",
            "annotation_extent_frames",
            "frames_with_rows",
            "frames_with_valid_point",
            "duplicate_observations",
            "maximum_observations_per_frame",
            "invalid_point_rows",
        )
        if any(
            isinstance(row.get(field), bool) or not isinstance(row.get(field), int)
            for field in integer_fields
        ):
            raise ValueError(f"{session_id}: census session counters must be integers")
        if (
            row["source_rows"] <= 0
            or row["malformed_rows"] != 0
            or row["first_frame"] < 0
            or row["last_frame"] < row["first_frame"]
            or row["annotation_extent_frames"] != row["last_frame"] + 1
            or not 0 < row["frames_with_rows"] <= row["annotation_extent_frames"]
            or row["frames_with_rows"] > row["source_rows"]
            or not 0 <= row["frames_with_valid_point"] <= row["frames_with_rows"]
            or row["duplicate_observations"] < 0
            or row["duplicate_observations"]
            != row["source_rows"] - row["frames_with_rows"]
            or not (
                (row["source_rows"] + row["frames_with_rows"] - 1)
                // row["frames_with_rows"]
                <= row["maximum_observations_per_frame"]
                <= row["duplicate_observations"] + 1
            )
            or not 0 <= row["invalid_point_rows"] <= row["source_rows"]
        ):
            raise ValueError(f"{session_id}: inconsistent census session counters")
        state_rows = row.get("state_rows")
        if (
            not isinstance(state_rows, dict)
            or any(
                not isinstance(key, str)
                or not key
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                for key, count in state_rows.items()
            )
            or sum(state_rows.values()) != row["source_rows"]
        ):
            raise ValueError(f"{session_id}: invalid state-row census")
        window_valid_counts = row.get("window_valid_counts")
        expected_window_count = row["annotation_extent_frames"] // config.WINDOW_FRAMES
        if (
            not isinstance(window_valid_counts, list)
            or len(window_valid_counts) != expected_window_count
            or any(
                isinstance(count, bool)
                or not isinstance(count, int)
                or not 0 <= count <= config.WINDOW_FRAMES
                for count in window_valid_counts
            )
            or sum(window_valid_counts) > row["frames_with_valid_point"]
        ):
            raise ValueError(f"{session_id}: invalid per-window valid-gaze census")
        covered_valid_points = sum(window_valid_counts)
        tail_capacity = row["annotation_extent_frames"] % config.WINDOW_FRAMES
        if not (
            covered_valid_points
            <= row["frames_with_valid_point"]
            <= covered_valid_points + tail_capacity
        ):
            raise ValueError(
                f"{session_id}: valid-gaze total exceeds annotation-tail capacity"
            )
        sessions_by_id[session_id] = row
    if list(sessions_by_id) != sorted(sessions_by_id):
        raise ValueError("census session rows are not canonically ordered")

    expected_candidate_contract = {
        "window_frames": config.WINDOW_FRAMES,
        "stride_frames": config.WINDOW_STRIDE,
        "minimum_valid_gaze_frames": config.MINIMUM_VALID_GAZE_FRAMES,
        "ordering": "session_id_then_window_start",
    }
    if value.get("candidate_contract") != expected_candidate_contract:
        raise ValueError("candidate contract mismatch")

    candidates = value.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("census candidates must be a list")
    previous_order: tuple[str, int] | None = None
    for ordinal, row in enumerate(candidates):
        if not isinstance(row, dict):
            raise ValueError("census candidate row must be an object")
        if set(row) != {
            "ordinal",
            "sample_id",
            "source_id",
            "session_id",
            "window_start_frame",
            "window_end_frame_exclusive",
            "valid_gaze_frames",
            "begaze_format",
            "source_provenance",
        }:
            raise ValueError("census candidate row has missing or forbidden fields")
        expected = f"{config.TASK_SLUG}_{ordinal:09d}"
        candidate_ordinal = _require_int(
            row.get("ordinal"),
            f"candidate[{ordinal}].ordinal",
            minimum=0,
        )
        if candidate_ordinal != ordinal or row.get("sample_id") != expected:
            raise ValueError("census candidate order or sample ID is not canonical")
        session_id = row.get("session_id")
        if session_id not in links_by_session:
            raise ValueError("census candidate session is absent from video links")
        start = row.get("window_start_frame")
        end = row.get("window_end_frame_exclusive")
        valid_count = row.get("valid_gaze_frames")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or start < 0
            or start % config.WINDOW_STRIDE != 0
            or isinstance(end, bool)
            or not isinstance(end, int)
            or end != start + config.WINDOW_FRAMES
        ):
            raise ValueError("census candidate has invalid window bounds")
        session = sessions_by_id[session_id]
        frame_limit = session["annotation_extent_frames"]
        if session_id in inventory_by_session:
            frame_limit = min(
                frame_limit, inventory_by_session[session_id]["num_frames"]
            )
        if end > frame_limit:
            raise ValueError("census candidate exceeds the verified source frame bound")
        if (
            isinstance(valid_count, bool)
            or not isinstance(valid_count, int)
            or not config.MINIMUM_VALID_GAZE_FRAMES
            <= valid_count
            <= config.WINDOW_FRAMES
        ):
            raise ValueError("census candidate has invalid valid-gaze count")
        expected_valid_count = session["window_valid_counts"][
            start // config.WINDOW_STRIDE
        ]
        if valid_count != expected_valid_count:
            raise ValueError(
                "census candidate valid-gaze count disagrees with session census"
            )
        if row.get("begaze_format") != session["format_version"]:
            raise ValueError("census candidate BeGaze format disagrees with session")
        if row.get("source_id") != f"{session_id}:{start}:{end}":
            raise ValueError("census candidate source_id disagrees with window")
        order = (session_id, start)
        if previous_order is not None and order <= previous_order:
            raise ValueError("census candidates are not canonically ordered")
        previous_order = order
        provenance = row.get("source_provenance")
        if not isinstance(provenance, dict):
            raise ValueError("census candidate lacks source provenance")
        expected_provenance = {
            "source_identity_sha256": source_identity_sha256,
            "gaze_archive_sha256": gaze_archive_sha256,
            "video_links_content_sha256": video_links_content_sha256,
            "video_links_uri_inventory_sha256": (
                video_links_uri_inventory_sha256
            ),
            "video_inventory_document_sha256": inventory_document_sha256,
            "video_inventory_rows_sha256": inventory_rows_sha256,
            "source_video_sha256": (
                inventory_by_session[session_id]["sha256"]
                if session_id in inventory_by_session
                else None
            ),
            "source_url_sha256": _text_sha256(links_by_session[session_id]),
        }
        if provenance != expected_provenance:
            raise ValueError("census candidate source provenance mismatch")
    aggregate = value.get("aggregate")
    if not isinstance(aggregate, dict):
        raise ValueError("census aggregate must be an object")
    if set(aggregate) != {
        "source_rows",
        "malformed_rows",
        "annotation_extent_frames",
        "frames_with_rows",
        "frames_with_valid_point",
        "invalid_point_rows",
        "state_rows",
        "complete_windows",
        "eligible_candidates",
        "candidate_identity_sha256",
    }:
        raise ValueError("census aggregate has missing or forbidden fields")
    aggregate_counter_fields = (
        "source_rows",
        "malformed_rows",
        "annotation_extent_frames",
        "frames_with_rows",
        "frames_with_valid_point",
        "invalid_point_rows",
        "complete_windows",
        "eligible_candidates",
    )
    for field in aggregate_counter_fields:
        _require_int(aggregate.get(field), f"aggregate.{field}", minimum=0)
    aggregate_states = aggregate.get("state_rows")
    if not isinstance(aggregate_states, dict) or any(
        not isinstance(name, str)
        or not name
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
        for name, count in aggregate_states.items()
    ):
        raise ValueError("aggregate.state_rows must contain integer counters")
    if aggregate.get("candidate_identity_sha256") != _canonical_digest(candidates):
        raise ValueError("candidate identity digest mismatch")
    if aggregate.get("eligible_candidates") != len(candidates):
        raise ValueError("eligible candidate count mismatch")
    expected_candidates = []
    for session_id, session in sessions_by_id.items():
        frame_limit = session["annotation_extent_frames"]
        if session_id in inventory_by_session:
            frame_limit = min(
                frame_limit, inventory_by_session[session_id]["num_frames"]
            )
        for window_index, valid_count in enumerate(session["window_valid_counts"]):
            start = window_index * config.WINDOW_STRIDE
            end = start + config.WINDOW_FRAMES
            if end <= frame_limit and valid_count >= config.MINIMUM_VALID_GAZE_FRAMES:
                expected_candidates.append((session_id, start, end, valid_count))
    actual_candidates = [
        (
            row["session_id"],
            row["window_start_frame"],
            row["window_end_frame_exclusive"],
            row["valid_gaze_frames"],
        )
        for row in candidates
    ]
    if actual_candidates != expected_candidates:
        raise ValueError("census candidate set disagrees with per-session window census")
    expected_complete_windows = sum(
        min(
            row["annotation_extent_frames"],
            inventory_by_session[session_id]["num_frames"]
            if session_id in inventory_by_session
            else row["annotation_extent_frames"],
        )
        // config.WINDOW_FRAMES
        for session_id, row in sessions_by_id.items()
    )
    if aggregate.get("complete_windows") != expected_complete_windows:
        raise ValueError("complete-window count mismatch")
    aggregate_fields = (
        "source_rows",
        "malformed_rows",
        "annotation_extent_frames",
        "frames_with_rows",
        "frames_with_valid_point",
        "invalid_point_rows",
    )
    for field in aggregate_fields:
        if aggregate.get(field) != sum(row[field] for row in sessions_by_id.values()):
            raise ValueError(f"aggregate {field} disagrees with session rows")
    expected_states: dict[str, int] = {}
    for session in sessions_by_id.values():
        for state_name, count in session["state_rows"].items():
            expected_states[state_name] = expected_states.get(state_name, 0) + count
    if aggregate.get("state_rows") != dict(sorted(expected_states.items())):
        raise ValueError("aggregate state rows disagree with session rows")
    return value


def _plan_source_provenance(census: dict[str, Any]) -> dict[str, Any]:
    source = census["source"]
    identity = source["identity"]
    inventory = identity["video_inventory"]
    return {
        "source_identity_sha256": source["identity_sha256"],
        "gaze_archive_sha256": identity["gaze_archive"]["sha256"],
        "video_links_content_sha256": identity["video_links"]["content_sha256"],
        "video_links_uri_inventory_sha256": identity["video_links"][
            "uri_inventory_sha256"
        ],
        "video_inventory_document_sha256": (
            inventory["document_sha256"] if inventory is not None else None
        ),
        "video_inventory_rows_sha256": (
            inventory["rows_sha256"] if inventory is not None else None
        ),
    }


def select_candidate_rows(
    candidates: list[dict[str, Any]],
    num_samples: int | None,
    ordinals: tuple[int, ...] | None,
) -> list[dict[str, Any]]:
    """Keep first-N semantics; explicit canonical ordinals support risk coverage."""
    if ordinals is not None:
        if num_samples is not None:
            raise ValueError("num_samples and ordinals are mutually exclusive")
        if not isinstance(ordinals, tuple) or not ordinals:
            raise ValueError("ordinals must be a non-empty tuple")
        for ordinal in ordinals:
            _require_int(ordinal, "ordinal", minimum=0)
        if tuple(sorted(set(ordinals))) != ordinals:
            raise ValueError("ordinals must be unique and in ascending canonical order")
        if ordinals[-1] >= len(candidates):
            raise ValueError("ordinal is outside the complete census")
        return [candidates[index] for index in ordinals]
    if num_samples is not None:
        _require_int(num_samples, "num_samples", minimum=1)
    count = len(candidates) if num_samples is None else num_samples
    if count > len(candidates):
        raise ValueError(
            f"requested {count} samples but census has {len(candidates)} candidates"
        )
    return candidates[:count]


def plan_generation(
    census_path: Path | None,
    num_samples: int | None,
    *,
    contract_bytes: bytes | None = None,
    ordinals: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    if num_samples is not None:
        _require_int(num_samples, "num_samples", minimum=1)
    if census_path is None:
        if ordinals is not None:
            raise ValueError("explicit ordinals require a complete census")
        return {
            "status": "BLOCKED_SOURCE_CENSUS",
            "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
            "pipeline_version": config.PIPELINE_VERSION,
            "prompt": config.PROMPT,
            "requested_samples": num_samples,
            "selected_sample_ids": [],
            "blockers": [
                "Pass --census from scripts/source_census.py.",
                "Trusted Raw source materialization remains disabled.",
            ],
        }
    census = _load_census(census_path)
    candidates = census["candidates"]
    proposed = select_candidate_rows(candidates, num_samples, ordinals)
    count = len(proposed)
    source_status = census["status"]
    trust_source_status, trusted_digest = _committed_census_trust(contract_bytes)
    census_is_trusted = (
        trust_source_status == "PASS"
        and trusted_digest == census["census_sha256"]
    )
    source_is_ready = source_status == "PASS" and census_is_trusted
    selected = proposed if source_is_ready else []
    result = {
        "status": (
            "READY_GATE_B_GENERATION"
            if source_is_ready
            else "BLOCKED_SOURCE_PREFLIGHT"
        ),
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
        "pipeline_version": config.PIPELINE_VERSION,
        "source_census_status": source_status,
        "source_census_sha256": census["census_sha256"],
        "census_trust": {
            "origin": "committed-source-contract",
            "source_status": trust_source_status,
            "trusted_census_sha256": trusted_digest,
            "matches": census_is_trusted,
        },
        "source_provenance": _plan_source_provenance(census),
        "candidate_count": len(candidates),
        "requested_samples": count,
        "selected_sample_ids": [row["sample_id"] for row in selected],
        "selected_samples": [
            {
                "sample_id": row["sample_id"],
                "source_id": row["source_id"],
                "source_provenance": row["source_provenance"],
            }
            for row in selected
        ],
        "prompt": config.PROMPT,
    }
    if source_status != "PASS":
        result["blockers"] = [
            f"Source census status is {source_status}; production planning remains blocked.",
            *list(census.get("blockers", [])),
        ]
    elif not census_is_trusted:
        result["blockers"] = [
            "The committed source contract has no matching reviewed trusted_census_sha256; "
            "production candidate selection remains blocked."
        ]
    else:
        result["blockers"] = []
    return result


def load_trusted_generation_candidates(
    census_path: Path,
    num_samples: int | None,
    *,
    contract_bytes: bytes | None = None,
    ordinals: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return first-N rows only after census semantics and trust both pass."""

    plan = plan_generation(
        census_path,
        num_samples,
        contract_bytes=contract_bytes,
        ordinals=ordinals,
    )
    if plan["status"] != "READY_GATE_B_GENERATION":
        raise ValueError(
            "Task 431 source preflight is not ready: " + str(plan["status"])
        )
    census = _load_census(census_path)
    if census["census_sha256"] != plan["source_census_sha256"]:
        raise ValueError("Task 431 census changed after trusted source preflight")
    return tuple(dict(row) for row in select_candidate_rows(
        census["candidates"], num_samples, ordinals
    ))
