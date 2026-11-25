"""Immutable evidence binding for legacy privacy rescans."""

from __future__ import annotations

import hashlib
import ipaddress
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlparse

from .privacy import DETECTOR_SCHEMA, SCREEN_SCHEMA
from .source import canonical_json

PRIVACY_RESCAN_SCHEMA = "task305-tartanair-privacy-rescan/1"
PRIVACY_HUMAN_REVIEW_SCHEMA = "task305-tartanair-privacy-human-review/1"
PRIVACY_HUMAN_DISPOSITION = (
    "PASS-no-identifiable-real-person-or-license-plate"
)
PRIVACY_HUMAN_REVIEW_KEYS = [
    "schema_version",
    "task_id",
    "population_sha256",
    "reviewed_candidate_count",
    "reviewed_candidate_frame_count",
    "review_set_sha256",
    "review_bundle",
    "reviewer",
    "reviewed_at_utc",
    "candidates",
    "status",
]
PRIVACY_HUMAN_CANDIDATE_BINDING_KEYS = [
    "logical_id",
    "archive_official_path",
    "archive_version_id",
    "archive_sha256",
    "selected_frame_content_sha256",
    "face_candidate_box_count",
    "plate_candidate_box_count",
    "face_candidate_frame_paths",
    "plate_candidate_frame_paths",
]
PRIVACY_HUMAN_CANDIDATE_KEYS = [
    *PRIVACY_HUMAN_CANDIDATE_BINDING_KEYS,
    "disposition",
    "notes",
]


def census_without_privacy(census: dict[str, Any]) -> dict[str, Any]:
    value = {
        key: census[key]
        for key in (
            "zip",
            "trajectory_count",
            "eligible_count",
            "excluded_count",
        )
    }
    value["trajectories"] = [
        {
            key: item
            for key, item in row.items()
            if key != "privacy_technical_screen"
        }
        for row in census["trajectories"]
    ]
    return value


def census_without_privacy_sha256(census: dict[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json(census_without_privacy(census)).encode("utf-8")
    ).hexdigest()


def validate_privacy_rescan(
    value: dict[str, Any],
    *,
    official_path: str,
    raw_receipt_sha256: str,
    raw_uri: str,
    raw_version_id: str,
    raw_bytes: int,
    raw_sha256: str,
    census: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    detector = value.get("privacy_detector")
    raw = value.get("raw", {})
    screens = value.get("privacy_screens")
    eligible_ids = sorted(
        row["logical_id"]
        for row in census["trajectories"]
        if row.get("status") == "eligible"
    )
    if (
        value.get("schema_version") != PRIVACY_RESCAN_SCHEMA
        or value.get("task_id") != "Task_305"
        or value.get("official_path") != official_path
        or value.get("raw_receipt_sha256") != raw_receipt_sha256
        or raw.get("uri") != raw_uri
        or raw.get("version_id") != raw_version_id
        or raw.get("bytes") != raw_bytes
        or raw.get("sha256") != raw_sha256
        or value.get("census_without_privacy_sha256")
        != census_without_privacy_sha256(census)
        or value.get("status") != "PASS"
        or not isinstance(detector, dict)
        or detector.get("schema_version") != DETECTOR_SCHEMA
        or not isinstance(screens, list)
        or [row.get("logical_id") for row in screens] != eligible_ids
    ):
        raise ValueError(f"privacy rescan evidence disagrees for {official_path}")
    by_logical_id: dict[str, dict[str, Any]] = {}
    for row in screens:
        logical_id = row.get("logical_id")
        screen = row.get("privacy_technical_screen")
        if (
            not isinstance(logical_id, str)
            or not isinstance(screen, dict)
            or screen.get("schema_version") != SCREEN_SCHEMA
            or screen.get("frames_screened") != 60
            or screen.get("status") != "screen-complete"
        ):
            raise ValueError(f"privacy rescan screen is invalid for {official_path}")
        by_logical_id[logical_id] = screen
    range_read = value.get("range_read", {})
    if (
        not isinstance(range_read.get("request_count"), int)
        or range_read["request_count"] <= 0
        or not isinstance(range_read.get("bytes_downloaded"), int)
        or range_read["bytes_downloaded"] <= 0
    ):
        raise ValueError(f"privacy rescan range metrics are invalid for {official_path}")
    return detector, by_logical_id

def privacy_human_candidate_binding(
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Return the exact immutable fields a human reviewer must see."""
    screen = candidate.get("privacy_technical_screen")
    if not isinstance(screen, dict):
        raise ValueError("privacy candidate is missing its technical screen")
    face_paths = screen.get("face_candidate_frame_paths")
    plate_paths = screen.get("plate_candidate_frame_paths")
    for label, paths in (
        ("face", face_paths),
        ("plate", plate_paths),
    ):
        if (
            not isinstance(paths, list)
            or any(not isinstance(path, str) or not path for path in paths)
            or len(paths) != len(set(paths))
        ):
            raise ValueError(f"{label} candidate frame paths are invalid")
    face_count = screen.get("face_candidate_box_count")
    plate_count = screen.get("plate_candidate_box_count")
    if (
        not isinstance(face_count, int)
        or isinstance(face_count, bool)
        or face_count < 0
        or not isinstance(plate_count, int)
        or isinstance(plate_count, bool)
        or plate_count < 0
        or face_count + plate_count <= 0
        or (face_count > 0 and not face_paths)
        or (plate_count > 0 and not plate_paths)
        or candidate.get("privacy_candidate_box_count") != face_count + plate_count
    ):
        raise ValueError("privacy candidate box counts are invalid")
    return {
        "logical_id": candidate["logical_id"],
        "archive_official_path": candidate["archive_official_path"],
        "archive_version_id": candidate["archive_version_id"],
        "archive_sha256": candidate["archive_sha256"],
        "selected_frame_content_sha256": candidate["content"][
            "selected_frame_content_sha256"
        ],
        "face_candidate_box_count": face_count,
        "plate_candidate_box_count": plate_count,
        "face_candidate_frame_paths": list(face_paths),
        "plate_candidate_frame_paths": list(plate_paths),
    }


def privacy_human_review_set(
    population: dict[str, Any],
) -> list[dict[str, Any]]:
    candidates = population.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("population candidates are invalid")
    return [
        privacy_human_candidate_binding(candidate)
        for candidate in candidates
        if candidate.get("privacy_candidate_box_count", 0) > 0
    ]


def privacy_human_review_set_sha256(population: dict[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json(privacy_human_review_set(population)).encode("utf-8")
    ).hexdigest()


def _require_public_https(value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError("privacy review public URL must be HTTPS")
    parsed = urlparse(value)
    hostname = parsed.hostname
    if parsed.scheme != "https" or not hostname:
        raise ValueError("privacy review public URL must be HTTPS")
    if (
        hostname.lower() == "localhost"
        or hostname.lower().endswith(".local")
        or hostname.lower().endswith(".localhost")
    ):
        raise ValueError("privacy review URL must be public")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return
    if not address.is_global:
        raise ValueError("privacy review URL must be public")


def validate_privacy_human_review(
    value: dict[str, Any],
    *,
    population: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Validate complete human dispositions against one sealed population."""
    if not isinstance(value, dict) or list(value) != PRIVACY_HUMAN_REVIEW_KEYS:
        raise ValueError("privacy human review top-level schema drifted")
    expected = privacy_human_review_set(population)
    expected_frame_count = sum(
        len(
            set(row["face_candidate_frame_paths"])
            | set(row["plate_candidate_frame_paths"])
        )
        for row in expected
    )
    bundle = value.get("review_bundle")
    if not isinstance(bundle, dict) or list(bundle) != [
        "public_url",
        "manifest_sha256",
    ]:
        raise ValueError("privacy human review bundle schema drifted")
    _require_public_https(bundle["public_url"])
    manifest_sha256 = bundle["manifest_sha256"]
    reviewed_at = value.get("reviewed_at_utc")
    try:
        parsed_time = datetime.fromisoformat(reviewed_at[:-1] + "+00:00")
    except (TypeError, ValueError):
        raise ValueError(
            "privacy review time must be UTC ISO-8601 with Z"
        ) from None
    if (
        not isinstance(reviewed_at, str)
        or not reviewed_at.endswith("Z")
        or parsed_time.utcoffset() != timedelta(0)
        or value.get("schema_version") != PRIVACY_HUMAN_REVIEW_SCHEMA
        or value.get("task_id") != "Task_305"
        or value.get("population_sha256") != population.get("population_sha256")
        or value.get("reviewed_candidate_count") != len(expected)
        or value.get("reviewed_candidate_frame_count") != expected_frame_count
        or value.get("review_set_sha256")
        != privacy_human_review_set_sha256(population)
        or not isinstance(manifest_sha256, str)
        or len(manifest_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in manifest_sha256
        )
        or not isinstance(value.get("reviewer"), str)
        or not value["reviewer"].strip()
        or value.get("status") != "PASS"
    ):
        raise ValueError("privacy human review identity or totals disagree")
    rows = value.get("candidates")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("privacy human review does not cover every candidate")
    by_logical_id: dict[str, dict[str, Any]] = {}
    for observed, binding in zip(rows, expected, strict=True):
        if (
            not isinstance(observed, dict)
            or list(observed) != PRIVACY_HUMAN_CANDIDATE_KEYS
        ):
            raise ValueError("privacy human review candidate schema drifted")
        if {
            key: observed[key]
            for key in PRIVACY_HUMAN_CANDIDATE_BINDING_KEYS
        } != binding:
            raise ValueError("privacy human review candidate binding disagrees")
        if (
            observed["disposition"] != PRIVACY_HUMAN_DISPOSITION
            or not isinstance(observed["notes"], str)
            or not observed["notes"].strip()
        ):
            raise ValueError(
                "privacy human review candidate is not explicitly cleared"
            )
        by_logical_id[observed["logical_id"]] = observed
    if len(by_logical_id) != len(expected):
        raise ValueError("privacy human review repeats a candidate")
    return by_logical_id
