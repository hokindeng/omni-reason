"""Bounded, non-approving mapped-output exposure manifest for Task 279.

This legacy v1 module remains bound to the immutable 6x6 sampled proposal. It
only projects reviewed annotation metadata.  It does not read an
HDF5 payload, decode media, run a scanner, approve privacy, or make the
structural proposal available to the generation path.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG
from .models import FormalEpisodeRecord
from .selection import (
    EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256,
    FORMAL_EPISODE_COUNT,
)
from .upstream_census import EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256


SCHEMA_VERSION = "task279-mapped-output-exposure-manifest/1"
LEGACY_STRUCTURAL_CANDIDATE_COUNT = 586
EXPECTED_OFFICIAL_SAMPLED_EXPOSURE_COUNT = 15_609
EXPECTED_STRUCTURAL_MAPPED_EXPOSURE_COUNT = 6_740
EXPECTED_STRUCTURAL_CANDIDATE_USE_OCCURRENCE_COUNT = 7_032
EXPECTED_SINGLE_USE_EXPOSURE_COUNT = 6_448
EXPECTED_DOUBLE_USE_EXPOSURE_COUNT = 292
EXPECTED_MAX_CANDIDATE_USE_COUNT = 2
EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SHA256 = (
    "5280ba78f5926b0b2a0e033406b4080f23f3e397eaf9f1148591b44570b61670"
)
EXPECTED_FORMAL_EPISODE_EVIDENCE_FILE_SHA256 = (
    "75482adc2a15b13958dfee519db45a053c328df55a77625e7bd5779bd861ee9f"
)
EXPECTED_FORMAL_EPISODE_EVIDENCE_SIZE_BYTES = 509_959
EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_FILE_SHA256 = (
    "3d4bcc20b65979f5780645073ff657a9abc63d2e3e234e5dc96d68a8c83fe90e"
)
EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SIZE_BYTES = 1_039_987
EXPECTED_UPSTREAM_POINTER_CENSUS_FILE_SHA256 = (
    "7ef1a3585f455ae1ac3553a77f5bc4bc9d0fe2cf1111e6b1e7fbffaf84c07401"
)
EXPECTED_UPSTREAM_POINTER_CENSUS_SIZE_BYTES = 55_320

CLAIMS = {
    "human_review_completed": False,
    "privacy_review_completed": False,
    "privacy_approved": False,
    "payload_content_verified": False,
    "hdf5_structure_verified": False,
    "multiview_media_verified": False,
    "mapped_output_media_verified": False,
    "automated_scanner_run": False,
    "automated_scanner_clear": False,
    "trusted_evidence": False,
    "formal_candidate_count_derived": False,
    "formal_gate_b_evidence": False,
}
BLOCKERS = (
    "mapped-output-human-privacy-review-pending",
    "mapped-output-media-not-inspected",
    "automated-privacy-scanner-not-run",
    "corpus-privacy-not-verified",
    "structural-candidate-rule-not-approved",
    "formal-candidate-count-not-derived",
)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _load_locked_json(
    path: str | Path,
    *,
    label: str,
    expected_size_bytes: int,
    expected_file_sha256: str,
) -> Any:
    source = Path(os.path.abspath(path))
    try:
        metadata = source.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"{label} is missing") from error
    if (
        source.parent.is_symlink()
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_size <= 0
    ):
        raise ValueError(f"{label} must be a non-empty regular non-symlink file")
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as handle:
        opened_metadata = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(opened_metadata.st_mode)
            or opened_metadata.st_size != metadata.st_size
            or (opened_metadata.st_dev, opened_metadata.st_ino)
            != (metadata.st_dev, metadata.st_ino)
        ):
            raise ValueError(f"{label} changed during its metadata-only read")
        payload = handle.read()
    if (
        len(payload) != expected_size_bytes
        or hashlib.sha256(payload).hexdigest() != expected_file_sha256
    ):
        raise ValueError(f"{label} bytes differ from the reviewed artifact")
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not strict UTF-8 JSON") from error


def _validate_canonical_digest(
    value: Any,
    *,
    field: str,
    expected: str,
    label: str,
) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unsigned = dict(value)
    observed = unsigned.pop(field, None)
    if observed != expected or canonical_sha256(unsigned) != expected:
        raise ValueError(f"{label} canonical digest differs from review")


def _task_record() -> dict[str, str]:
    return {
        "id": DEFAULT_CONFIG.task_id,
        "name": DEFAULT_CONFIG.task_name,
        "modality": "v2v",
    }


def _load_authorities(
    *,
    upstream_pointer_census_path: str | Path,
    formal_episode_evidence_path: str | Path,
    structural_candidate_proposal_path: str | Path,
) -> tuple[dict[str, Any], tuple[FormalEpisodeRecord, ...], dict[str, Any]]:
    census = _load_locked_json(
        upstream_pointer_census_path,
        label="upstream pointer census",
        expected_size_bytes=EXPECTED_UPSTREAM_POINTER_CENSUS_SIZE_BYTES,
        expected_file_sha256=EXPECTED_UPSTREAM_POINTER_CENSUS_FILE_SHA256,
    )
    _validate_canonical_digest(
        census,
        field="upstream_pointer_census_sha256",
        expected=EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256,
        label="upstream pointer census",
    )

    evidence = _load_locked_json(
        formal_episode_evidence_path,
        label="formal episode evidence",
        expected_size_bytes=EXPECTED_FORMAL_EPISODE_EVIDENCE_SIZE_BYTES,
        expected_file_sha256=EXPECTED_FORMAL_EPISODE_EVIDENCE_FILE_SHA256,
    )
    _validate_canonical_digest(
        evidence,
        field="formal_episode_evidence_sha256",
        expected=EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256,
        label="formal episode evidence",
    )
    raw_episodes = evidence.get("episodes")
    if not isinstance(raw_episodes, list):
        raise ValueError("formal episode evidence episodes are missing")
    episodes = tuple(FormalEpisodeRecord.from_record(item) for item in raw_episodes)
    expected_episode_ids = [
        f"grab_blue_tray_and_place_on_right_shelf_{index:06d}"
        for index in range(FORMAL_EPISODE_COUNT)
    ]
    if (
        evidence.get("task") != _task_record()
        or evidence.get("source_revision") != DEFAULT_CONFIG.source_revision
        or evidence.get("official_sidecar")
        != {
            "relative_path": DEFAULT_CONFIG.annotation_raw_relative_path,
            "sha256": DEFAULT_CONFIG.expected_annotation_sha256,
            "size_bytes": DEFAULT_CONFIG.expected_annotation_size_bytes,
        }
        or evidence.get("upstream_pointer_census_sha256")
        != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
        or evidence.get("episode_count") != FORMAL_EPISODE_COUNT
        or evidence.get("privacy_counts")
        != {"pending": FORMAL_EPISODE_COUNT, "approved": 0, "excluded": 0}
        or evidence.get("formal_ready") is not False
        or evidence.get("valid") is not True
        or len(episodes) != FORMAL_EPISODE_COUNT
        or [episode.episode_id for episode in episodes] != expected_episode_ids
        or any(episode.privacy_status != "pending" for episode in episodes)
    ):
        raise ValueError("formal episode evidence is not the reviewed pending scope")

    census_pointers = {
        entry["path"]: (
            entry["lfs_oid_sha256"],
            entry["lfs_declared_size_bytes"],
        )
        for entry in census.get("entries", ())
        if isinstance(entry, dict)
    }
    evidence_pointers = {
        episode.source_pointer.relative_path: (
            episode.source_pointer.sha256,
            episode.source_pointer.size_bytes,
        )
        for episode in episodes
    }
    if (
        census.get("entry_count") != FORMAL_EPISODE_COUNT
        or len(census_pointers) != FORMAL_EPISODE_COUNT
        or census_pointers != evidence_pointers
    ):
        raise ValueError("formal episode source pointers differ from the census")

    proposal = _load_locked_json(
        structural_candidate_proposal_path,
        label="structural candidate proposal",
        expected_size_bytes=EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SIZE_BYTES,
        expected_file_sha256=EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_FILE_SHA256,
    )
    _validate_canonical_digest(
        proposal,
        field="structural_candidate_proposal_sha256",
        expected=EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SHA256,
        label="structural candidate proposal",
    )
    if (
        proposal.get("formal_ready") is not False
        or proposal.get("generation_compatible") is not False
        or proposal.get("eligible_candidate_count") != 0
        or proposal.get("structural_candidate_count")
        != LEGACY_STRUCTURAL_CANDIDATE_COUNT
    ):
        raise ValueError("structural candidate proposal is not the reviewed boundary")
    return evidence, episodes, proposal


def derive_mapped_output_exposure_manifest(
    *,
    evidence: dict[str, Any],
    episodes: tuple[FormalEpisodeRecord, ...],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    """Enumerate every official mapping and the proposal-only subset."""

    _validate_canonical_digest(
        evidence,
        field="formal_episode_evidence_sha256",
        expected=EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256,
        label="formal episode evidence",
    )
    _validate_canonical_digest(
        proposal,
        field="structural_candidate_proposal_sha256",
        expected=EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SHA256,
        label="structural candidate proposal",
    )
    if (
        evidence.get("formal_episode_evidence_sha256")
        != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256
        or proposal.get("structural_candidate_proposal_sha256")
        != EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SHA256
        or evidence.get("episodes") != [episode.safe_record() for episode in episodes]
    ):
        raise ValueError("exposure derivation inputs are not exactly rebound")

    mapping_by_episode = {
        episode.episode_id: episode.sampled_frame_mapping for episode in episodes
    }
    candidate_uses: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for structural_index, candidate in enumerate(proposal.get("candidates", ())):
        if (
            not isinstance(candidate, dict)
            or candidate.get("structural_index") != structural_index
            or candidate.get("privacy_status") != "pending"
            or candidate.get("eligible") is not False
        ):
            raise ValueError("structural candidate sequence or status is invalid")
        episode_id = candidate.get("episode_id")
        mapping = mapping_by_episode.get(episode_id)
        if mapping is None:
            raise ValueError("structural candidate references an unknown episode")
        for role in ("input", "target"):
            sampled_range = candidate.get(f"{role}_sampled_range")
            raw_indices = candidate.get(f"{role}_raw_indices")
            if (
                not isinstance(sampled_range, list)
                or len(sampled_range) != 2
                or not isinstance(raw_indices, list)
            ):
                raise ValueError("structural candidate mapped range is malformed")
            start, stop = sampled_range
            sampled_indices = list(range(start, stop))
            expected_raw_indices = list(mapping[start:stop])
            if raw_indices != expected_raw_indices or len(sampled_indices) != 6:
                raise ValueError("structural candidate mapping differs from evidence")
            for offset, (sampled_index, raw_index) in enumerate(
                zip(sampled_indices, raw_indices)
            ):
                candidate_uses[(episode_id, sampled_index, raw_index)].append(
                    {
                        "structural_index": structural_index,
                        "structural_candidate_id": candidate["structural_candidate_id"],
                        "role": role,
                        "window_offset": offset,
                    }
                )

    exposures: list[dict[str, Any]] = []
    structural_mapped_exposures: list[dict[str, Any]] = []
    for episode_index, episode in enumerate(episodes):
        for sampled_index, raw_index in enumerate(episode.sampled_frame_mapping):
            uses = candidate_uses.pop(
                (episode.episode_id, sampled_index, raw_index), []
            )
            record = {
                "exposure_index": len(exposures),
                "episode_index": episode_index,
                "episode_id": episode.episode_id,
                "sampled_index": sampled_index,
                "raw_index": raw_index,
                "candidate_use_count": len(uses),
                "candidate_uses": uses,
                "privacy_status": "pending",
                "human_reviewed": False,
                "privacy_approved": False,
            }
            exposures.append(record)
            if uses:
                structural_mapped_exposures.append(
                    {
                        "structural_mapped_index": len(structural_mapped_exposures),
                        "official_exposure_index": record["exposure_index"],
                        "episode_id": episode.episode_id,
                        "sampled_index": sampled_index,
                        "raw_index": raw_index,
                        "candidate_use_count": len(uses),
                        "candidate_uses": uses,
                        "privacy_status": "pending",
                        "human_reviewed": False,
                        "privacy_approved": False,
                    }
                )
    if candidate_uses:
        raise ValueError("structural candidates contain unmapped exposures")

    use_histogram = Counter(
        exposure["candidate_use_count"] for exposure in structural_mapped_exposures
    )
    occurrence_count = sum(
        exposure["candidate_use_count"] for exposure in structural_mapped_exposures
    )
    expected_histogram = {
        1: EXPECTED_SINGLE_USE_EXPOSURE_COUNT,
        2: EXPECTED_DOUBLE_USE_EXPOSURE_COUNT,
    }
    if (
        len(exposures) != EXPECTED_OFFICIAL_SAMPLED_EXPOSURE_COUNT
        or len(structural_mapped_exposures) != EXPECTED_STRUCTURAL_MAPPED_EXPOSURE_COUNT
        or occurrence_count != EXPECTED_STRUCTURAL_CANDIDATE_USE_OCCURRENCE_COUNT
        or dict(use_histogram) != expected_histogram
        or max(use_histogram) != EXPECTED_MAX_CANDIDATE_USE_COUNT
    ):
        raise ValueError("mapped-output exposure census differs from review")

    value: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": _task_record(),
        "scope": "metadata-only-mapped-output-privacy-review-foundation",
        "exposure_definition": {
            "unit": "one-planned-synchronized-three-view-mosaic",
            "mapping": "one unit per official sampled-frame mapping entry",
            "ordered_views": list(DEFAULT_CONFIG.ordered_views),
            "media_inspected": False,
        },
        "bindings": {
            "source_revision": DEFAULT_CONFIG.source_revision,
            "official_sidecar": {
                "relative_path": DEFAULT_CONFIG.annotation_raw_relative_path,
                "sha256": DEFAULT_CONFIG.expected_annotation_sha256,
                "size_bytes": DEFAULT_CONFIG.expected_annotation_size_bytes,
            },
            "upstream_pointer_census_sha256": (EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256),
            "formal_episode_evidence_sha256": (EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256),
            "structural_candidate_proposal_sha256": (
                EXPECTED_STRUCTURAL_CANDIDATE_PROPOSAL_SHA256
            ),
        },
        "census": {
            "episode_count": FORMAL_EPISODE_COUNT,
            "official_sampled_exposure_count": len(exposures),
            "structural_candidate_count": LEGACY_STRUCTURAL_CANDIDATE_COUNT,
            "structural_mapped_exposure_count": len(structural_mapped_exposures),
            "structural_candidate_use_occurrence_count": occurrence_count,
            "candidate_use_count_histogram": {
                "1": use_histogram[1],
                "2": use_histogram[2],
            },
            "maximum_candidate_use_count": max(use_histogram),
        },
        "official_sampled_exposures": exposures,
        "structural_mapped_exposures": structural_mapped_exposures,
        "privacy_status": "pending",
        "eligible_exposure_count": 0,
        "claims": dict(CLAIMS),
        "formal_ready": False,
        "generation_compatible": False,
        "blockers": list(BLOCKERS),
        "valid": True,
    }
    value["mapped_output_exposure_manifest_sha256"] = canonical_sha256(value)
    return value


def build_mapped_output_exposure_manifest(
    *,
    upstream_pointer_census_path: str | Path,
    formal_episode_evidence_path: str | Path,
    structural_candidate_proposal_path: str | Path,
) -> dict[str, Any]:
    evidence, episodes, proposal = _load_authorities(
        upstream_pointer_census_path=upstream_pointer_census_path,
        formal_episode_evidence_path=formal_episode_evidence_path,
        structural_candidate_proposal_path=structural_candidate_proposal_path,
    )
    return derive_mapped_output_exposure_manifest(
        evidence=evidence,
        episodes=episodes,
        proposal=proposal,
    )


def manifest_payload(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def write_create_only_manifest(path: str | Path, value: Any) -> bool:
    """Create a manifest atomically; an identical existing file is idempotent."""

    output = Path(os.path.abspath(path))
    payload = manifest_payload(value)
    if output.is_symlink():
        raise FileExistsError(f"refusing output symlink: {output}")
    if output.exists():
        if output.is_file() and output.read_bytes() == payload:
            return False
        raise FileExistsError(f"refusing to overwrite different output: {output}")
    if not output.parent.is_dir() or output.parent.is_symlink():
        raise FileExistsError(
            f"output parent must be a real directory: {output.parent}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    linked = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output appeared during staging: {output}")
        os.link(temporary, output, follow_symlinks=False)
        linked = True
        directory_descriptor = os.open(
            output.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
        return True
    except BaseException:
        if linked:
            try:
                if output.lstat().st_ino == temporary.lstat().st_ino:
                    output.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
