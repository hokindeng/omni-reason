"""Deterministic, content-addressed training-signal selection for Task 278."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from . import config


POLICY_VERSION = "task278-scene-representative/2"
MANIFEST_SCHEMA = "task278-training-selection-manifest/1"
LEDGER_SCHEMA = "task278-training-selection-row/2"
SOFT_TARGET = 80_000
PLANNING_RANGE = (70_000, 90_000)
MOTION_DIFFICULTY_BINS = frozenset(("low", "medium", "high"))
TEMPORAL_REGIONS = frozenset(("early", "middle", "late"))


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_json_bytes(row) + b"\n" for row in rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path, *, expected_sha256: str) -> list[dict[str, Any]]:
    path = Path(path)
    if len(expected_sha256) != 64 or sha256_file(path) != expected_sha256:
        raise ValueError(f"JSONL SHA-256 mismatch: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"blank JSONL row at {path}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(value)
    return rows


def _validate_artifact_identity(identity: dict[str, Any], *, label: str) -> None:
    if not isinstance(identity, dict):
        raise ValueError(f"{label} identity must be an object")
    if not isinstance(identity.get("uri"), str) or not identity["uri"]:
        raise ValueError(f"{label} identity requires an immutable URI")
    sha256 = identity.get("sha256")
    if (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(character not in "0123456789abcdef" for character in sha256)
    ):
        raise ValueError(f"{label} identity requires a lowercase SHA-256")
    if not isinstance(identity.get("version_id"), str) or not identity["version_id"]:
        raise ValueError(f"{label} identity requires an immutable VersionId")
    if not isinstance(identity.get("rows"), int) or int(identity["rows"]) < 1:
        raise ValueError(f"{label} identity requires a positive row count")


def _nonempty_string(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"feature row requires non-empty {key}")
    return value


def _score(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"feature row requires numeric {key}")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"feature row {key} must be between zero and one")
    return result


def _validate_candidate_row(row: dict[str, Any], previous_index: int | None) -> None:
    required = (
        "sample_id",
        "candidate_index",
        "episode_id",
        "source_ordinal",
        "action_category",
        "dominant_keys",
        "freeze_length",
        "interval_mean_mad",
        "interval_min_mad",
    )
    if any(key not in row for key in required):
        raise ValueError("candidate ledger row is incomplete")
    candidate_index = row["candidate_index"]
    source_ordinal = row["source_ordinal"]
    if (
        isinstance(candidate_index, bool)
        or not isinstance(candidate_index, int)
        or candidate_index < 0
        or isinstance(source_ordinal, bool)
        or not isinstance(source_ordinal, int)
        or source_ordinal < 0
    ):
        raise ValueError("candidate ledger index/ordinal is invalid")
    if previous_index is not None and candidate_index <= previous_index:
        raise ValueError("candidate ledger is not in strict canonical index order")
    if candidate_index // config.SAMPLE_INDEX_EPISODE_FACTOR != source_ordinal:
        raise ValueError("candidate ledger index disagrees with source ordinal")
    if not isinstance(row["dominant_keys"], list) or not all(
        isinstance(value, str) and value for value in row["dominant_keys"]
    ):
        raise ValueError("candidate ledger dominant_keys is invalid")


def _validate_feature_row(
    feature: dict[str, Any],
    candidate: dict[str, Any],
    *,
    screening_policy_id: str,
) -> dict[str, Any]:
    for key in ("candidate_index", "sample_id", "episode_id", "source_ordinal"):
        if feature.get(key) != candidate.get(key):
            raise ValueError(f"feature/candidate identity drift: {key}")
    scene_cluster_id = _nonempty_string(feature, "scene_cluster_id")
    visual_cluster_id = _nonempty_string(feature, "visual_similarity_cluster_id")
    if feature.get("screening_policy_id") != screening_policy_id:
        raise ValueError("feature row screening policy identity drifted")
    motion_bin = _nonempty_string(feature, "motion_difficulty_bin")
    temporal_region = _nonempty_string(feature, "temporal_region")
    if motion_bin not in MOTION_DIFFICULTY_BINS:
        raise ValueError("unexpected motion_difficulty_bin")
    if temporal_region not in TEMPORAL_REGIONS:
        raise ValueError("unexpected temporal_region")
    if not isinstance(feature.get("staging_pass"), bool):
        raise ValueError("feature row requires boolean staging_pass")
    if not isinstance(feature.get("composition_pass"), bool):
        raise ValueError("feature row requires boolean composition_pass")
    return {
        "scene_cluster_id": scene_cluster_id,
        "visual_similarity_cluster_id": visual_cluster_id,
        "motion_difficulty_bin": motion_bin,
        "temporal_region": temporal_region,
        "staging_score": _score(feature, "staging_score"),
        "composition_score": _score(feature, "composition_score"),
        "staging_pass": feature["staging_pass"],
        "composition_pass": feature["composition_pass"],
    }


def _quality_key(row: dict[str, Any]) -> tuple[float, float, float, float, int]:
    staging = float(row["staging_score"])
    composition = float(row["composition_score"])
    return (
        -min(staging, composition),
        -(staging + composition),
        -float(row["interval_min_mad"]),
        -float(row["interval_mean_mad"]),
        int(row["candidate_index"]),
    )


def _control_signature(row: dict[str, Any]) -> str:
    keys = tuple(str(value) for value in row["dominant_keys"])
    return "+".join(keys) if keys else "none"


def _selection_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": LEDGER_SCHEMA,
        "sample_id": row["sample_id"],
        "candidate_index": row["candidate_index"],
        "episode_id": row["episode_id"],
        "source_ordinal": row["source_ordinal"],
        "scene_cluster_id": row["scene_cluster_id"],
        "visual_similarity_cluster_id": row["visual_similarity_cluster_id"],
        "action_category": row["action_category"],
        "control_signature": _control_signature(row),
        "freeze_length": row["freeze_length"],
        "motion_difficulty_bin": row["motion_difficulty_bin"],
        "temporal_region": row["temporal_region"],
        "staging_score": row["staging_score"],
        "composition_score": row["composition_score"],
        "selection_reason": "highest-quality representative for episode-local scene",
    }


def _planning_status(count: int) -> str:
    if count < PLANNING_RANGE[0]:
        return "below-planning-range"
    if count > PLANNING_RANGE[1]:
        return "above-planning-range"
    return "within-planning-range"


def build_training_selection(
    candidate_rows: Iterable[dict[str, Any]],
    feature_rows: Iterable[dict[str, Any]],
    *,
    candidate_ledger_identity: dict[str, Any],
    feature_ledger_identity: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a natural-size selection; the planning target never changes membership."""

    _validate_artifact_identity(candidate_ledger_identity, label="candidate ledger")
    _validate_artifact_identity(feature_ledger_identity, label="feature ledger")
    screening_policy_id = feature_ledger_identity.get("screening_policy_id")
    if (
        not isinstance(screening_policy_id, str)
        or len(screening_policy_id) != 64
        or any(character not in "0123456789abcdef" for character in screening_policy_id)
    ):
        raise ValueError("feature ledger identity requires a screening_policy_id")
    candidates = list(candidate_rows)
    features = list(feature_rows)
    if len(candidates) != int(candidate_ledger_identity["rows"]):
        raise ValueError("candidate ledger row count disagrees with identity")
    if len(features) != int(feature_ledger_identity["rows"]):
        raise ValueError("feature ledger row count disagrees with identity")
    if len(features) != len(candidates):
        raise ValueError("feature ledger must cover every candidate exactly once")

    eligible: list[dict[str, Any]] = []
    staging_rejected = composition_rejected = 0
    previous_index: int | None = None
    for candidate, feature in zip(candidates, features, strict=True):
        _validate_candidate_row(candidate, previous_index)
        previous_index = int(candidate["candidate_index"])
        normalized_feature = _validate_feature_row(
            feature,
            candidate,
            screening_policy_id=screening_policy_id,
        )
        if not normalized_feature["staging_pass"]:
            staging_rejected += 1
        if not normalized_feature["composition_pass"]:
            composition_rejected += 1
        if not (
            normalized_feature["staging_pass"]
            and normalized_feature["composition_pass"]
        ):
            continue
        eligible.append({**candidate, **normalized_feature})

    visual_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        visual_groups[
            (
                str(row["episode_id"]),
                str(row["scene_cluster_id"]),
                str(row["visual_similarity_cluster_id"]),
            )
        ].append(row)
    deduplicated = [min(rows, key=_quality_key) for rows in visual_groups.values()]

    scene_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in deduplicated:
        scene_groups[(str(row["episode_id"]), str(row["scene_cluster_id"]))].append(row)
    selected_internal = [
        min(scene_groups[scene_key], key=_quality_key)
        for scene_key in sorted(scene_groups)
    ]
    selected = sorted(
        (_selection_row(row) for row in selected_internal),
        key=lambda row: int(row["candidate_index"]),
    )
    ledger_body = canonical_jsonl_bytes(selected)
    selected_per_episode: dict[str, int] = defaultdict(int)
    for row in selected:
        selected_per_episode[str(row["episode_id"])] += 1

    identity = {
        "schema": MANIFEST_SCHEMA,
        "policy_version": POLICY_VERSION,
        "task_id": "Task_278",
        "candidate_ledger": dict(candidate_ledger_identity),
        "feature_ledger": dict(feature_ledger_identity),
        "selection_policy": {
            "quality_filter": "staging-pass-and-composition-pass",
            "near_duplicate_rule": ("one-per-episode-scene-visual-similarity-cluster"),
            "scene_representative_rule": (
                "one-highest-quality-candidate-per-episode-scene"
            ),
            "episode_hard_cap": None,
            "soft_target": SOFT_TARGET,
            "planning_range": list(PLANNING_RANGE),
            "target_changes_membership": False,
        },
        "counts": {
            "candidate_rows": len(candidates),
            "staging_rejected_rows": staging_rejected,
            "composition_rejected_rows": composition_rejected,
            "quality_eligible_rows": len(eligible),
            "visual_duplicate_rows_removed": len(eligible) - len(deduplicated),
            "within_scene_candidate_rows_removed": len(deduplicated)
            - len(scene_groups),
            "retained_scene_count": len(scene_groups),
            "retained_episode_count": len(selected_per_episode),
            "selected_candidate_count": len(selected),
            "maximum_selected_per_episode": max(
                selected_per_episode.values(), default=0
            ),
        },
        "planning_status": _planning_status(len(selected)),
        "selected_ledger": {
            "schema": LEDGER_SCHEMA,
            "rows": len(selected),
            "bytes": len(ledger_body),
            "sha256": hashlib.sha256(ledger_body).hexdigest(),
        },
    }
    return {
        **identity,
        "selection_id": hashlib.sha256(_canonical_json_bytes(identity)).hexdigest(),
    }, selected


def validate_selected_ledger(
    manifest: dict[str, Any], rows: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unexpected training selection manifest schema")
    identity = {key: value for key, value in manifest.items() if key != "selection_id"}
    if hashlib.sha256(_canonical_json_bytes(identity)).hexdigest() != manifest.get(
        "selection_id"
    ):
        raise ValueError("training selection manifest identity drifted")
    selected = list(rows)
    ledger = manifest.get("selected_ledger")
    counts = manifest.get("counts")
    if not isinstance(ledger, dict):
        raise ValueError("training selection manifest has no selected ledger")
    if not isinstance(counts, dict) or counts.get("selected_candidate_count") != len(
        selected
    ):
        raise ValueError("training selection manifest count drifted")
    body = canonical_jsonl_bytes(selected)
    if (
        ledger.get("schema") != LEDGER_SCHEMA
        or ledger.get("rows") != len(selected)
        or ledger.get("bytes") != len(body)
        or ledger.get("sha256") != hashlib.sha256(body).hexdigest()
    ):
        raise ValueError("selected training ledger identity drifted")
    previous = -1
    seen_sample_ids: set[str] = set()
    for row in selected:
        if row.get("schema") != LEDGER_SCHEMA:
            raise ValueError("unexpected selected training ledger row schema")
        index = row.get("candidate_index")
        sample_id = row.get("sample_id")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index <= previous
            or not isinstance(sample_id, str)
            or not sample_id
            or sample_id in seen_sample_ids
        ):
            raise ValueError("selected training ledger order/identity is invalid")
        if index // config.SAMPLE_INDEX_EPISODE_FACTOR != row.get("source_ordinal"):
            raise ValueError("selected candidate index disagrees with source ordinal")
        previous = index
        seen_sample_ids.add(sample_id)
    return selected
