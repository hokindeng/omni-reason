"""Metadata 1.2 binding for the verified, shared ArchVizTinyHouseDay Raw subset.

Call during new generation, not to relabel retained media with a newer commit.
The source receipt is a historical exact-version readback, not a Stage PASS.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .catalog import Candidate, trajectory_split
from .config import DEFAULT_CONFIG


TASK_ROOT = Path(__file__).resolve().parents[2]
SOURCE_RECEIPT = TASK_ROOT / "design/2026-09-23_gate-b-replacement/shared-raw-readback.json"
SOURCE_GROUP = "ArchVizTinyHouseDay/Data_easy"
ARCHIVES = ("image_lcam_front.zip", "image_rcam_front.zip", "depth_lcam_front.zip")


def verify_local_sources(raw_root: Path, receipt: dict | None = None) -> dict:
    """Require local bytes to match every exact archive in a source receipt.

    The Gate B receipt contains one shared Raw group and uses ``name``.  The
    Full receipt covers the complete census and uses a source-relative
    ``path`` for each archive.  Both forms are intentionally validated here so
    Full generation cannot silently fall back to the Gate B subset.
    """
    receipt = receipt or json.loads(SOURCE_RECEIPT.read_text(encoding="utf-8"))
    objects = receipt.get("objects") or receipt.get("archives")
    if not isinstance(objects, list) or not objects:
        raise ValueError("source receipt must contain non-empty objects/archives")
    upstream = (
        receipt.get("retained_archive_upstream_revision")
        or receipt.get("upstream", {}).get("frozen_revision")
        or receipt.get("upstream", {}).get("revision")
    )
    if upstream != DEFAULT_CONFIG.upstream_revision:
        raise ValueError("source receipt does not bind the frozen upstream revision")
    for item in objects:
        relative = item.get("path") or f"{SOURCE_GROUP}/{item['name']}"
        path = raw_root / relative
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"Raw archive differs from exact source receipt: {relative}")
        if not item.get("version_id") or item["version_id"] == "null":
            raise ValueError("source receipt must bind concrete VersionIds")
    return receipt


def _group_objects(receipt: dict, source_group: str) -> list[dict]:
    objects = receipt.get("objects") or receipt.get("archives") or []
    selected = []
    for item in objects:
        relative = item.get("path") or f"{SOURCE_GROUP}/{item['name']}"
        if str(Path(relative).parent) == source_group:
            selected.append({**item, "path": relative})
    names = {Path(item["path"]).name for item in selected}
    if names != set(ARCHIVES):
        raise ValueError(f"source receipt does not contain exactly three archives for {source_group}")
    return sorted(selected, key=lambda item: ARCHIVES.index(Path(item["path"]).name))


def build_metadata(
    *,
    repository_root: Path,
    raw_root: Path,
    candidate: Candidate,
    media: dict,
    source_receipt: dict | None = None,
    verify_sources: bool = True,
    producing_commit: str | None = None,
) -> dict:
    """Build a record from a clean producing checkout and measured video facts.

    The generation caller must supply decoded media facts and enforce source
    pairing/render semantics. This function does not assert those checks passed.
    Only the three byte-verified archives are covered by the source receipt.
    """
    if repository_root.resolve() != TASK_ROOT.parents[2]:
        raise ValueError("repository_root must be the checkout containing this builder")
    commit = producing_commit or resolve_clean_commit(repository_root)
    source_group = candidate.source_id.rsplit("/", 1)[0]
    if source_receipt is None and (
        source_group != SOURCE_GROUP
        or candidate.source_id.rsplit("/", 1)[-1] not in {f"P{i:03d}" for i in range(7)}
    ):
        raise ValueError("candidate is outside the verified shared Raw subset")
    if candidate.split != trajectory_split(candidate.source_id):
        raise ValueError("candidate split differs from trajectory-isolated policy")
    count = candidate.end_frame_id_exclusive - candidate.start_frame_id
    if candidate.ordinal < 0 or candidate.ordinal > 999999999:
        raise ValueError("candidate ordinal must fit canonical sample ID")
    if candidate.start_frame_id < 0 or not 50 <= count <= 100:
        raise ValueError("candidate window violates the frozen contract")
    for role, width in (("input", 1280), ("target", 640)):
        observed = media[role]
        if (observed["width"], observed["height"], observed["fps"], observed["num_frames"]) != (
            width, 640, 10.0, count
        ):
            raise ValueError(f"measured {role} media differs from candidate/contract")
    receipt = source_receipt or json.loads(SOURCE_RECEIPT.read_text(encoding="utf-8"))
    if verify_sources:
        receipt = verify_local_sources(raw_root, receipt)
    group_objects = _group_objects(receipt, source_group)
    frozen_revision = (
        receipt.get("retained_archive_upstream_revision")
        or receipt.get("upstream", {}).get("frozen_revision")
        or receipt.get("upstream", {}).get("revision")
    )
    raw_ingest_revision = receipt.get("s3_recorded_upstream_revision") or receipt.get("upstream", {}).get("raw_ingest_revision")
    raw_objects = [
        {
            "uri": item.get("uri") or receipt["s3_prefix"] + Path(item["path"]).name,
            "version_id": item["version_id"],
            "bytes": item["bytes"],
            "sha256": item["sha256"],
            "upstream_path": item["path"],
        }
        for item in group_objects
    ]
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": "Task_538", "name": DEFAULT_CONFIG.task_name, "modality": "v2v"},
        "source": {
            "dataset": DEFAULT_CONFIG.source_dataset,
            "split": candidate.split,
            "sample_id": candidate.source_id,
            "uri": next(item["uri"] for item in raw_objects if item["upstream_path"].endswith("/image_lcam_front.zip")),
        },
        "media": copy.deepcopy(media),
        "pipeline": {
            "name": DEFAULT_CONFIG.task_name,
            "version": DEFAULT_CONFIG.pipeline_version,
            "commit": commit,
        },
        "optional": {
            "source_window": {
                "start_frame_id": candidate.start_frame_id,
                "end_frame_id_exclusive": candidate.end_frame_id_exclusive,
            },
            "raw_objects": raw_objects,
            "upstream": {
                "repository": DEFAULT_CONFIG.upstream_repository,
                "frozen_revision": frozen_revision,
                "raw_ingest_revision": raw_ingest_revision,
                "equivalence_scope": "byte-identical for the three listed archives only",
            },
            "license": {
                "publisher_dataset_license": "CC-BY-4.0",
                "publisher_statement": "https://tartanair.org/#license",
                "license_url": DEFAULT_CONFIG.dataset_license_url,
                "mirror_license_label": "bsd-3-clause",
                "mirror_discrepancy": "unresolved; no publisher clarification claimed",
                "attribution": "TartanAir V2, AirLab, Carnegie Mellon University",
                "modifications": "Stereo RGB concatenation; left depth rendered with fixed 0-80 m TURBO scale; temporal windowing.",
            },
            "calibration": {"fx_px": 320, "fy_px": 320, "cx_px": 320, "cy_px": 320, "baseline_m": 0.25},
            "depth_render": {"range_m": [0, 80], "colormap": "TURBO", "invalid": "black"},
        },
        "identity": {},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, expected_commit=commit, require_1_2=True)
    return metadata
