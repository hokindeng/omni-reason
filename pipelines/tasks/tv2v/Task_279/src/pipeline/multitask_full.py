"""Formal exhaustive Full generation primitives for Task 279 v0.8.

The Full run consumes the complete-upstream v0.8 plan and a matching immutable
Raw inventory. It has no selection/count arguments. Source objects are fetched
by exact S3 VersionId, verified before use, grouped by trajectory, and
discarded after that trajectory's candidates finish.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .cadence import SourceCadenceError
from .multitask_design import (
    ANNOTATION_REVISION,
    PIPELINE_VERSION,
    SOURCE_REVISION,
    GateBTaskSpec,
    build_prompt,
)
from .upstream_full_plan import canonical_sha256, validate_upstream_full_plan
from .upstream_raw import validate_upstream_raw_inventory
from .multitask_pipeline import (
    CANONICAL_FILES,
    TASK_ID,
    TASK_NAME,
    MultiTaskCandidate,
    generate_candidate,
    load_candidate,
)
from .source import sha256_file


FULL_STAGING_AUDIT_SCHEMA = "task279-multitask-full-staging-audit/2"
FULL_PROGRESS_SCHEMA = "task279-multitask-full-progress/2"
BUCKET = "__OMNI_TV2V_BUCKET__"
EXPECTED_FULL_UNITS = 16_434
EXPECTED_SOURCE_EPISODES = 7_104
EXPECTED_ANNOTATION_OBJECTS = 50
EXPECTED_CANONICAL_FILES = tuple(sorted(CANONICAL_FILES))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"required JSON is not a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"required JSON is not an object: {path}")
    return value


def load_bound_full_inputs(
    *,
    full_plan_path: Path,
    raw_transfer_plan_path: Path,
    raw_inventory_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and cross-bind the exact Gate-B-reviewed Full inputs."""

    plan = _read_json(full_plan_path)
    transfer_plan = _read_json(raw_transfer_plan_path)
    inventory = _read_json(raw_inventory_path)
    validate_upstream_full_plan(plan)
    validate_upstream_raw_inventory(
        inventory,
        transfer_plan=transfer_plan,
        full_plan=plan,
    )
    if (
        plan.get("pipeline_version") != PIPELINE_VERSION
        or plan.get("source", {}).get("revision") != SOURCE_REVISION
        or plan.get("annotations", {}).get("revision") != ANNOTATION_REVISION
        or plan.get("pairing", {}).get("paired_trajectory_count")
        != EXPECTED_SOURCE_EPISODES
        or plan.get("expected_full_units") != EXPECTED_FULL_UNITS
        or len(plan.get("candidates", [])) != EXPECTED_FULL_UNITS
    ):
        raise ValueError("Full plan is not bound to the complete-upstream Raw snapshot")
    indexes = [item.get("index") for item in plan["candidates"]]
    sample_ids = [item.get("sample_id") for item in plan["candidates"]]
    if indexes != list(range(EXPECTED_FULL_UNITS)) or len(set(sample_ids)) != len(
        sample_ids
    ):
        raise ValueError("Full plan candidate order is not canonical")
    return plan, inventory


def _source_suffix(relative_path: str) -> str:
    marker = f"/{SOURCE_REVISION}/"
    if marker not in relative_path:
        raise ValueError("Raw trajectory path is not bound to the source revision")
    suffix = relative_path.split(marker, 1)[1]
    if not suffix.startswith("data/agilex_mobile/"):
        raise ValueError("Raw trajectory path is outside the Task 279 data tree")
    return suffix


def index_generation_sources(
    inventory: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    trajectories: dict[str, dict[str, Any]] = {}
    annotations: dict[str, dict[str, Any]] = {}
    for item in inventory["objects"]:
        role = item["role"]
        if role == "trajectory_hdf5":
            suffix = _source_suffix(str(item["relative_path"]))
            if suffix in trajectories:
                raise ValueError("canonical Raw contains a duplicate trajectory")
            trajectories[suffix] = item
        elif role == "official_sidecar_annotation":
            family = str(item["task_family"])
            if family in annotations:
                raise ValueError("canonical Raw contains a duplicate family sidecar")
            annotations[family] = item
        elif role != "auxiliary_aggregate_annotation":
            raise ValueError(f"unsupported canonical Raw object role: {role}")
    if (
        len(trajectories) != EXPECTED_SOURCE_EPISODES
        or len(annotations) != EXPECTED_ANNOTATION_OBJECTS
    ):
        raise ValueError("full-upstream Raw generation source counts are wrong")
    return trajectories, annotations


def safe_source_object(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": item["role"],
        "relative_path": item["relative_path"],
        "s3_uri": item["s3_uri"],
        "s3_key": item["s3_key"],
        "version_id": item["version_id"],
        "etag": item["etag"],
        "size_bytes": item["size_bytes"],
        "sha256": item["sha256"],
    }


def _checksum_b64(sha256: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256)).decode("ascii")


def _iter_body(body: Any, *, block_size: int = 8 * 1024 * 1024) -> Iterable[bytes]:
    while True:
        block = body.read(block_size)
        if not block:
            return
        if not isinstance(block, bytes):
            raise ValueError("S3 response body returned non-byte content")
        yield block


def download_exact_source(
    client: Any,
    item: dict[str, Any],
    destination: Path,
) -> None:
    """Download one immutable Raw version and verify size plus SHA-256."""

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing existing source cache path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = client.get_object(
        Bucket=BUCKET,
        Key=item["s3_key"],
        VersionId=item["version_id"],
        ChecksumMode="ENABLED",
    )
    if (
        response.get("VersionId") != item["version_id"]
        or int(response.get("ContentLength", -1)) != item["size_bytes"]
        or response.get("ChecksumSHA256") not in (None, _checksum_b64(item["sha256"]))
    ):
        raise ValueError("S3 exact-version response differs from canonical Raw")
    digest = hashlib.sha256()
    written = 0
    body = response["Body"]
    try:
        with destination.open("xb") as stream:
            for block in _iter_body(body):
                stream.write(block)
                digest.update(block)
                written += len(block)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()
    if written != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
        raise ValueError("downloaded Raw payload differs from canonical identity")


def candidate_from_plan_row(
    row: dict[str, Any],
    *,
    annotation_path: Path,
) -> MultiTaskCandidate:
    """Reconstruct and re-prove a candidate rather than trusting stored ranges."""

    spec = GateBTaskSpec(
        task_family=str(row["task_family"]),
        category=str(row["risk_stratum"]),
        episode_id=str(row["episode_id"]),
        segment_ordinal=int(row["segment_ordinal"]),
        expected_source_step=str(row["source_step_description"]),
        prompt_action=str(row["prompt_action"]),
        source_relative_path=str(row["source_relative_path"]),
        source_size_bytes=int(row["source_size_bytes"]),
        source_sha256=str(row["source_sha256"]),
        annotation_size_bytes=int(row["annotation_size_bytes"]),
        annotation_sha256=str(row["annotation_sha256"]),
    )
    candidate = load_candidate(
        index=int(row["index"]),
        spec=spec,
        annotation_path=annotation_path,
    )
    observed = {
        "sample_id": candidate.sample_id,
        "prompt": build_prompt(spec.prompt_action),
        "source_fps": candidate.source_fps,
        "trajectory_length": candidate.trajectory_length,
        "semantic_segment_sampled_range": list(candidate.segment_sampled_range),
        "input_source_raw_range": list(candidate.input_raw_range),
        "target_source_raw_range": list(candidate.target_raw_range),
        "state_raw_index": candidate.state_raw_index,
    }
    for field, value in observed.items():
        if row.get(field) != value:
            raise ValueError(f"Full plan candidate drifted at {field}")
    return candidate


def validate_output_root(output_root: Path, expected_sample_ids: set[str]) -> None:
    if output_root.exists():
        if not output_root.is_dir() or output_root.is_symlink():
            raise ValueError("Full output root must be a real directory")
        entries = {entry.name for entry in output_root.iterdir()}
        unexpected = sorted(entries - expected_sample_ids)
        if unexpected:
            raise ValueError(f"Full output root has unexpected entries: {unexpected}")
    else:
        output_root.mkdir(parents=True)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"refusing JSON symlink: {path}")
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"refusing existing temporary record: {temporary}")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _progress_record(
    *,
    plan: dict[str, Any],
    inventory: dict[str, Any],
    commit: str,
    results: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
) -> dict[str, Any]:
    processed = len(results) + len(exclusions)
    return {
        "schema_version": FULL_PROGRESS_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "generation_commit": commit,
        "full_plan_sha256": plan["full_plan_sha256"],
        "raw_inventory_sha256": inventory["raw_inventory_sha256"],
        "expected_full_units": EXPECTED_FULL_UNITS,
        "completed_sample_count": len(results),
        "excluded_sample_count": len(exclusions),
        "processed_candidate_count": processed,
        "generated_count": sum(item["state"] == "generated" for item in results),
        "verified_existing_count": sum(
            item["state"] == "verified-existing" for item in results
        ),
        "last_completed_sample_id": results[-1]["sample_id"] if results else None,
        "last_excluded_sample_id": (
            exclusions[-1]["sample_id"] if exclusions else None
        ),
        "complete": processed == EXPECTED_FULL_UNITS,
    }


def _write_new_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing existing final audit: {path}")
    _atomic_write_json(path, value)


def generate_full_staging(
    *,
    client: Any,
    full_plan: dict[str, Any],
    raw_inventory: dict[str, Any],
    output_root: Path,
    cache_parent: Path,
    progress_output: Path,
    audit_output: Path,
    commit: str,
) -> dict[str, Any]:
    """Generate or strictly resume every candidate in the exhaustive plan."""

    if audit_output.exists() or audit_output.is_symlink():
        raise FileExistsError(f"refusing existing Full audit: {audit_output}")
    expected_ids = {str(row["sample_id"]) for row in full_plan["candidates"]}
    validate_output_root(output_root, expected_ids)
    if not cache_parent.is_dir() or cache_parent.is_symlink():
        raise ValueError("cache parent must be an existing real directory")
    trajectories, annotations = index_generation_sources(raw_inventory)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in full_plan["candidates"]:
        source_path = str(row["source_relative_path"])
        if source_path not in trajectories:
            raise ValueError("Full candidate source is absent from canonical Raw")
        by_source[source_path].append(row)
    if len(by_source) > EXPECTED_SOURCE_EPISODES:
        raise ValueError("Full plan references too many source episodes")

    results: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    annotation_cache: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory(prefix="task279-full-", dir=cache_parent) as name:
        cache_root = Path(name)
        for source_path in sorted(by_source):
            rows = sorted(by_source[source_path], key=lambda item: int(item["index"]))
            family = str(rows[0]["task_family"])
            if any(row["task_family"] != family for row in rows):
                raise ValueError("one trajectory was assigned to multiple task families")
            trajectory_item = trajectories[source_path]
            annotation_item = annotations[family]
            trajectory_path = cache_root / "trajectory.hdf5"
            annotation_path = cache_root / f"{family}.json"
            download_exact_source(client, trajectory_item, trajectory_path)
            if family in annotation_cache:
                annotation_path.write_bytes(annotation_cache[family])
            else:
                download_exact_source(client, annotation_item, annotation_path)
                annotation_cache[family] = annotation_path.read_bytes()
            if (
                annotation_path.stat().st_size != annotation_item["size_bytes"]
                or sha256_file(annotation_path) != annotation_item["sha256"]
            ):
                raise ValueError("cached annotation differs from canonical Raw")
            source_inventory = {
                "trajectory": safe_source_object(trajectory_item),
                "annotation": safe_source_object(annotation_item),
            }
            try:
                for row in rows:
                    candidate = candidate_from_plan_row(
                        row,
                        annotation_path=annotation_path,
                    )
                    try:
                        result = generate_candidate(
                            candidate=candidate,
                            source_hdf5=trajectory_path,
                            annotation_path=annotation_path,
                            output_root=output_root,
                            commit=commit,
                            source_inventory=source_inventory,
                            run_scope="full",
                            source_payload_identity_preverified=True,
                        )
                    except SourceCadenceError as error:
                        exclusions.append(
                            {
                                "sample_id": candidate.sample_id,
                                "episode_id": candidate.episode_id,
                                "task_family": candidate.spec.task_family,
                                "risk_stratum": candidate.stratum,
                                "source_relative_path": candidate.spec.source_relative_path,
                                "source_sha256": candidate.spec.source_sha256,
                                "disposition": "excluded-unusable-source-view-cadence",
                                "finding": error.finding,
                            }
                        )
                    else:
                        results.append(result)
                    _atomic_write_json(
                        progress_output,
                        _progress_record(
                            plan=full_plan,
                            inventory=raw_inventory,
                            commit=commit,
                            results=results,
                            exclusions=exclusions,
                        ),
                    )
            finally:
                trajectory_path.unlink(missing_ok=True)
                annotation_path.unlink(missing_ok=True)

    results.sort(key=lambda item: item["sample_id"])
    exclusions.sort(key=lambda item: item["sample_id"])
    result_ids = {item["sample_id"] for item in results}
    exclusion_ids = {item["sample_id"] for item in exclusions}
    if (
        len(results) + len(exclusions) != EXPECTED_FULL_UNITS
        or result_ids & exclusion_ids
        or result_ids | exclusion_ids != expected_ids
        or len({item["sample_fingerprint"] for item in results})
        != len(results)
        or any(item.get("valid") is not True for item in results)
    ):
        raise ValueError("Full generation did not produce the exact exhaustive set")
    samples = [
        {
            "sample_id": item["sample_id"],
            "episode_id": item["episode_id"],
            "task_family": item["task_family"],
            "risk_stratum": item["risk_stratum"],
            "sample_fingerprint": item["sample_fingerprint"],
            "files": item["files"],
        }
        for item in results
    ]
    payload_count = sum(len(item["files"]) for item in samples)
    payload_bytes = sum(
        int(file_record["bytes"])
        for item in samples
        for file_record in item["files"].values()
    )
    audit: dict[str, Any] = {
        "schema_version": FULL_STAGING_AUDIT_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "pipeline_version": PIPELINE_VERSION,
        "generation_commit": commit,
        "full_plan_sha256": full_plan["full_plan_sha256"],
        "raw_inventory_sha256": raw_inventory["raw_inventory_sha256"],
        "selection_rule": full_plan["selection_rule"],
        "selection_parameters": full_plan["selection_parameters"],
        "source_episode_count": full_plan["source_episode_count"],
        "planned_candidate_count": EXPECTED_FULL_UNITS,
        "sample_count": len(samples),
        "excluded_sample_count": len(exclusions),
        "excluded_samples": exclusions,
        "payload_object_count": payload_count,
        "payload_bytes": payload_bytes,
        "generated_count": sum(item["state"] == "generated" for item in results),
        "verified_existing_count": sum(
            item["state"] == "verified-existing" for item in results
        ),
        "samples": samples,
        "complete_decode_and_source_match_verified": True,
        "available_upstream_only": True,
        "valid": True,
    }
    audit["audit_sha256"] = canonical_sha256(audit)
    _write_new_json(audit_output, audit)
    _atomic_write_json(
        progress_output,
        _progress_record(
            plan=full_plan,
            inventory=raw_inventory,
            commit=commit,
            results=results,
            exclusions=exclusions,
        ),
    )
    return audit
