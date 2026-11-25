#!/usr/bin/env python3
"""Build Task 293's reviewed seven-episode formal Full inventory.

The builder never scans for episodes and never truncates an eligible frontier.
The Owner supplies the exact episode order and an upper safety budget; every
eligible boundary in that ordered scope is emitted or the command fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    CANDIDATE_INVENTORY_SCHEMA,
    DEFAULT_CONFIG,
    EXPECTED_FULL_CANDIDATE_COUNT,
    EXPECTED_FULL_CANDIDATE_INVENTORY_SHA256,
    EXPECTED_FULL_EPISODE_COUNT,
    EXPECTED_FULL_SOURCE_MANIFEST_SHA256,
    SOURCE_MANIFEST_SCHEMA,
)
from src.pipeline.manifests import (  # noqa: E402
    CandidateInventory,
    SourceManifest,
    canonical_sha256,
    loads_unique_json,
)
from src.pipeline.video import probe_video  # noqa: E402


DATA_REVISION = "2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278"
SOURCE_TASK_ID = "465"
FULL_EPISODE_IDS = (
    "690835",
    "733594",
    "738723",
    "738953",
    "756790",
    "772595",
    "870426",
)
RAW_S3_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_293_action_conditioned_multiview_robot_world_rollout_data-pipeline/"
    f"agibot-world/{DATA_REVISION}"
)
STATE_ACTION_RELATIONSHIP_EVIDENCE_SHA256 = (
    "53937ca46ab88ec6df686d41cba2762a6fd30fd2218834d83243896e519f0c17"
)
FEATURE_ORDER = tuple(
    f"{side}_joint_{joint}" for side in ("left", "right") for joint in range(7)
)
UNCONDITIONED = (
    ("head", "/state/head/position", "float64", 0.0001),
    ("robot", "/state/robot/position", "float64", 0.0001),
    ("waist", "/state/waist/position", "float64", 0.0001),
)


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError(f"{label} must be a non-empty regular non-symlink file")
    value = loads_unique_json(path.read_text(encoding="utf-8"), label=label)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def checked_file(raw_root: Path, relative_path: str) -> Path:
    unresolved = raw_root / relative_path
    if unresolved.is_symlink():
        raise ValueError(f"Raw input must not be a symlink: {relative_path}")
    path = unresolved.resolve()
    try:
        path.relative_to(raw_root)
    except ValueError as error:
        raise ValueError(f"Raw input escapes --raw-root: {relative_path}") from error
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError(f"missing Raw input: {relative_path}")
    return path


def identity(raw_root: Path, relative_path: str) -> dict[str, object]:
    path = checked_file(raw_root, relative_path)
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError(f"Raw input changed while hashing: {relative_path}")
    return {
        "relative_path": relative_path,
        "size_bytes": after.st_size,
        "sha256": digest,
        "container_uri": f"{RAW_S3_ROOT}/{relative_path}",
        "container_sha256": digest,
        "member_name": relative_path,
    }


def write_create_only(path: Path, value: dict[str, Any]) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if path.exists() or path.is_symlink():
        if (
            path.is_file()
            and not path.is_symlink()
            and path.read_text("utf-8") == encoded
        ):
            return
        raise FileExistsError(f"refusing to replace artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def validate_approval_evidence(
    raw_root: Path, episode_ids: tuple[str, ...]
) -> tuple[str, str]:
    access_path = checked_file(raw_root, "evidence/gated-access.json")
    access = load_object(access_path, label="gated-access evidence")
    if (
        access.get("schema_version") != "task293-gated-access-evidence/1"
        or access.get("repository") != DEFAULT_CONFIG.source_repository
        or access.get("revision") != DATA_REVISION
        or access.get("exact_revision_read_verified") is not True
        or access.get("credential_material_recorded") is not False
    ):
        raise ValueError(
            "gated-access evidence does not approve the exact source revision"
        )

    privacy_path = checked_file(raw_root, "evidence/privacy-review-full-scope.json")
    privacy = load_object(privacy_path, label="full-scope privacy evidence")
    if (
        privacy.get("schema_version") != "task293-full-scope-privacy-review/1"
        or tuple(str(item) for item in privacy.get("episode_ids", [])) != episode_ids
        or privacy.get("disposition")
        != "approved-for-seven-episode-full-inventory-scope"
    ):
        raise ValueError(
            "privacy evidence does not approve the exact ordered episode scope"
        )
    observations = privacy.get("observations")
    if not isinstance(observations, dict) or any(
        observations.get(field) is not False
        for field in ("visible_face", "personal_identifier", "private_screen_content")
    ):
        raise ValueError(
            "privacy evidence contains an unsafe or incomplete disposition"
        )
    return sha256_file(access_path), sha256_file(privacy_path)


def validate_catalog(
    raw_root: Path,
) -> tuple[dict[str, object], dict[str, object], str]:
    upstream = identity(raw_root, "publisher/README.md")
    export = identity(raw_root, "publisher/gripper-eligibility-export-v1.json")
    payload = load_object(
        checked_file(raw_root, "publisher/gripper-eligibility-export-v1.json"),
        label="Task Catalog export",
    )
    if (
        tuple(payload)
        != (
            "schema_version",
            "upstream_relative_path",
            "upstream_sha256",
            "record_count",
            "records",
            "task_catalog_export_sha256",
        )
        or payload.get("schema_version") != "task293-task-catalog-export/1"
    ):
        raise ValueError("Task Catalog export schema mismatch")
    unsigned = dict(payload)
    observed_digest = unsigned.pop("task_catalog_export_sha256", None)
    if observed_digest != canonical_sha256(unsigned):
        raise ValueError("Task Catalog export digest mismatch")
    if payload.get("upstream_sha256") != upstream["sha256"]:
        raise ValueError("Task Catalog export is not bound to publisher/README.md")
    records = payload.get("records")
    if (
        not isinstance(records, list)
        or isinstance(payload.get("record_count"), bool)
        or payload.get("record_count") != len(records)
        or len(
            {
                record.get("task_id")
                for record in records
                if isinstance(record, dict) and isinstance(record.get("task_id"), str)
            }
        )
        != len(records)
    ):
        raise ValueError("Task Catalog export records are incomplete or duplicated")
    matches = [
        record
        for record in records
        if isinstance(record, dict) and record.get("task_id") == SOURCE_TASK_ID
    ]
    if len(matches) != 1 or matches[0].get("end_effector") != "grippers":
        raise ValueError("Task 465 is not uniquely approved for grippers")
    return upstream, export, canonical_sha256(matches[0])


def video_facts(
    raw_root: Path, episode_id: str, *, ffprobe: str
) -> tuple[int, dict[str, Any]]:
    files = (
        ("head", "head_color.mp4"),
        ("left_wrist", "hand_left_color.mp4"),
        ("right_wrist", "hand_right_color.mp4"),
    )
    probes = []
    cameras: dict[str, Any] = {}
    for view, basename in files:
        relative = f"episodes/{SOURCE_TASK_ID}/{episode_id}/{basename}"
        probe = probe_video(checked_file(raw_root, relative), ffprobe=ffprobe)
        if (
            abs(probe.fps - DEFAULT_CONFIG.rate_hz) > 1e-9
            or probe.audio_streams != 0
            or probe.data_streams != 0
        ):
            raise ValueError(
                f"episode {episode_id} {view} is not native silent 30 FPS video"
            )
        probes.append(probe)
        cameras[view] = {
            "file": identity(raw_root, relative),
            "fps": probe.fps,
            "frame_count": probe.num_frames,
            "width": probe.width,
            "height": probe.height,
        }
    signatures = {(p.num_frames, p.width, p.height) for p in probes}
    if len(signatures) != 1:
        raise ValueError(
            f"episode {episode_id} camera frame counts/geometries disagree"
        )
    tolerance = DEFAULT_CONFIG.timestamp_tolerance_ns / 1_000_000_000.0
    reference = probes[0].frame_timestamps_seconds
    for probe in probes:
        if len(probe.frame_timestamps_seconds) != len(reference):
            raise ValueError(f"episode {episode_id} camera timestamp counts disagree")
        if (
            max(
                abs(left - right)
                for left, right in zip(reference, probe.frame_timestamps_seconds)
            )
            > tolerance
        ):
            raise ValueError(
                f"episode {episode_id} camera timestamps are not synchronized"
            )
    return probes[0].num_frames, cameras


def hard_dataset(
    handle: h5py.File, path: str, *, dtype: str, shape: tuple[int, ...] | None
) -> np.ndarray:
    prefix = ""
    for component in path.strip("/").split("/"):
        prefix += f"/{component}"
        if not isinstance(handle.get(prefix, getlink=True), h5py.HardLink):
            raise ValueError(f"HDF5 path traverses a non-hard link: {path}")
    if path not in handle or not isinstance(handle[path], h5py.Dataset):
        raise ValueError(f"missing HDF5 dataset: {path}")
    dataset = handle[path]
    if dataset.is_virtual or dataset.external or str(dataset.dtype) != dtype:
        raise ValueError(f"HDF5 dataset storage/dtype mismatch: {path}")
    if shape is not None and tuple(dataset.shape) != shape:
        raise ValueError(f"HDF5 dataset shape mismatch: {path}")
    values = np.asarray(dataset[...])
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError(f"HDF5 dataset contains non-finite values: {path}")
    return values


def task_info_record(
    task_info: list[Any], episode_id: str
) -> tuple[int, dict[str, Any]]:
    matches = [
        (index, record)
        for index, record in enumerate(task_info)
        if isinstance(record, dict) and str(record.get("episode_id")) == episode_id
    ]
    if len(matches) != 1:
        raise ValueError(f"task_info has no unique record for episode {episode_id}")
    index, record = matches[0]
    if record.get("task_name") != "Wash clothes in the washing machine.":
        raise ValueError(f"episode {episode_id} has an unexpected task_name")
    return index, record


def audit_hdf5_and_candidates(
    path: Path,
    *,
    episode_id: str,
    frame_count: int,
    action_configs: list[Any],
) -> list[tuple[int, int]]:
    with h5py.File(path, "r") as handle:
        timestamps = hard_dataset(
            handle, "/timestamp", dtype="int64", shape=(frame_count,)
        )
        state = hard_dataset(
            handle, "/state/joint/position", dtype="float64", shape=(frame_count, 14)
        )
        action = hard_dataset(
            handle, "/action/joint/position", dtype="float64", shape=(frame_count, 14)
        )
        if (
            h5py.h5o.get_info(handle["/state/joint/position"].id).addr
            == h5py.h5o.get_info(handle["/action/joint/position"].id).addr
        ):
            raise ValueError("state and action resolve to the same HDF5 object")
        if not np.array_equal(state, action):
            raise ValueError(
                "released joint action does not exactly equal published joint state"
            )
        action_index = hard_dataset(
            handle, "/action/joint/index", dtype="int64", shape=None
        )
        if (
            action_index.ndim != 1
            or len(action_index) == 0
            or np.any(np.diff(action_index) <= 0)
            or int(action_index[0]) < 0
            or int(action_index[-1]) >= frame_count
        ):
            raise ValueError("action index is not a strict in-range audit stream")
        controls = {
            name: hard_dataset(handle, dataset, dtype=dtype, shape=None)
            for name, dataset, dtype, _ in UNCONDITIONED
        }

    timestamp_deltas = np.diff(timestamps.astype(np.float64))
    ideal = 1_000_000_000.0 / DEFAULT_CONFIG.rate_hz
    if (
        np.any(timestamp_deltas <= 0)
        or abs(float(np.median(timestamp_deltas)) - ideal)
        > DEFAULT_CONFIG.timestamp_tolerance_ns
        or float(np.max(timestamp_deltas)) > 2.1 * ideal
    ):
        raise ValueError(f"episode {episode_id} timestamps are not nominal 30 Hz")
    for name, values in controls.items():
        if values.ndim < 1 or values.shape[0] != frame_count:
            raise ValueError(f"episode {episode_id} {name} state is not frame-aligned")

    eligible: list[tuple[int, int]] = []
    first = DEFAULT_CONFIG.input_frames - 1
    stop = frame_count - DEFAULT_CONFIG.target_frames
    for boundary in range(first, stop):
        covering = []
        for segment_index, segment in enumerate(action_configs):
            if not isinstance(segment, dict):
                raise ValueError("action_config entries must be objects")
            start = segment.get("start_frame")
            end = segment.get("end_frame")
            text = segment.get("action_text")
            if (
                isinstance(start, bool)
                or not isinstance(start, int)
                or isinstance(end, bool)
                or not isinstance(end, int)
                or start < 0
                or end <= start
                or not isinstance(text, str)
                or not text
                or text != text.strip()
            ):
                raise ValueError("action_config entry is malformed")
            if start <= boundary and boundary + DEFAULT_CONFIG.action_frames <= end:
                covering.append(segment_index)
        if len(covering) != 1:
            continue
        action_window = action[boundary : boundary + DEFAULT_CONFIG.action_frames]
        if float(np.max(np.abs(action_window - action_window[0]))) <= 1e-9:
            continue
        control_end = boundary + DEFAULT_CONFIG.target_frames + 1
        stable = True
        for name, _, _, max_delta in UNCONDITIONED:
            window = controls[name][boundary:control_end].astype(np.float64)
            if float(np.max(np.abs(window - window[0]))) > max_delta:
                stable = False
                break
        if stable:
            eligible.append((boundary, covering[0]))
    if not eligible:
        raise ValueError(
            f"episode {episode_id} has no fully eligible action-conditioned window"
        )
    return eligible


def proprio_record(file_identity: dict[str, object]) -> dict[str, Any]:
    return {
        "file": file_identity,
        "timestamp_dataset": "/timestamp",
        "timestamp_dtype": "int64",
        "timestamp_unit": "ns",
        "state_dataset": "/state/joint/position",
        "state_dtype": "float64",
        "action_dataset": "/action/joint/position",
        "action_dtype": "float64",
        "action_index_dataset": "/action/joint/index",
        "action_index_dtype": "int64",
        "action_index_mode": "frame-aligned-released-trajectory",
        "action_timestamp_mode": "frame-timestamp",
        "action_semantics": "released-joint-position-action-equals-state",
        "state_action_relationship_evidence_sha256": STATE_ACTION_RELATIONSHIP_EVIDENCE_SHA256,
        "state_feature_order": list(FEATURE_ORDER),
        "state_units": ["rad"] * 14,
        "action_feature_order": list(FEATURE_ORDER),
        "action_units": ["rad"] * 14,
        "unconditioned_state_datasets": [
            {"name": name, "dataset": dataset, "dtype": dtype, "max_delta": maximum}
            for name, dataset, dtype, maximum in UNCONDITIONED
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--episode-id", action="append", required=True)
    parser.add_argument("--max-candidates", type=positive_integer, required=True)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--candidate-output", type=Path, required=True)
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args(argv)

    raw_root = args.raw_root.resolve()
    if not raw_root.is_dir() or args.raw_root.is_symlink():
        raise ValueError("--raw-root must be a real non-symlink directory")
    episode_ids = tuple(args.episode_id)
    if episode_ids != FULL_EPISODE_IDS or len(set(episode_ids)) != len(episode_ids):
        raise ValueError(
            "--episode-id order must exactly match the reviewed seven-episode scope"
        )

    access_digest, privacy_digest = validate_approval_evidence(raw_root, episode_ids)
    catalog_upstream, catalog_export, catalog_record_digest = validate_catalog(raw_root)
    task_info_relative = f"task_info/task_{SOURCE_TASK_ID}.json"
    task_info_identity = identity(raw_root, task_info_relative)
    task_info_payload = loads_unique_json(
        checked_file(raw_root, task_info_relative).read_text(encoding="utf-8"),
        label="task_info",
    )
    if not isinstance(task_info_payload, list):
        raise ValueError("task_info root must be a list")

    split = "publisher-task-465-seven-episode-complete-full-inventory"
    episodes: list[dict[str, Any]] = []
    eligible_by_episode: list[tuple[str, list[tuple[int, int]]]] = []
    for episode_id in episode_ids:
        pointer_index, info = task_info_record(task_info_payload, episode_id)
        frame_count, cameras = video_facts(raw_root, episode_id, ffprobe=args.ffprobe)
        proprio_relative = f"episodes/{SOURCE_TASK_ID}/{episode_id}/proprio_stats.h5"
        action_configs = info.get("label_info", {}).get("action_config")
        if not isinstance(action_configs, list) or not action_configs:
            raise ValueError(f"episode {episode_id} has no action_config")
        eligible = audit_hdf5_and_candidates(
            checked_file(raw_root, proprio_relative),
            episode_id=episode_id,
            frame_count=frame_count,
            action_configs=action_configs,
        )
        eligible_by_episode.append((episode_id, eligible))
        episodes.append(
            {
                "episode_id": episode_id,
                "task_id": SOURCE_TASK_ID,
                "task_catalog_record_sha256": catalog_record_digest,
                "task_info_file": task_info_identity,
                "task_info_record_pointer": f"/{pointer_index}",
                "task_info_record_sha256": canonical_sha256(info),
                "source_uri": f"{RAW_S3_ROOT}/episodes/{SOURCE_TASK_ID}/{episode_id}",
                "split": split,
                "catalog_end_effector": "grippers",
                "frame_count": frame_count,
                "cameras": cameras,
                "proprio": proprio_record(identity(raw_root, proprio_relative)),
            }
        )

    total_candidates = sum(len(items) for _, items in eligible_by_episode)
    if total_candidates > args.max_candidates:
        raise ValueError(
            f"eligible candidate count {total_candidates} exceeds explicit budget {args.max_candidates}"
        )

    source: dict[str, Any] = {
        "schema_version": SOURCE_MANIFEST_SCHEMA,
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "scope": "reviewed-seven-episode-complete-eligible-full-source",
        "formal_ready": True,
        "formal_blockers": [],
        "source": {
            "dataset": DEFAULT_CONFIG.source_dataset,
            "repository": DEFAULT_CONFIG.source_repository,
            "data_revision": DATA_REVISION,
            "code_repository": DEFAULT_CONFIG.source_code_repository,
            "code_revision": DEFAULT_CONFIG.source_code_revision,
            "license": DEFAULT_CONFIG.source_license,
            "gated_access_verified": True,
            "gated_access_evidence_sha256": access_digest,
            "privacy_status": "approved",
            "privacy_evidence_sha256": privacy_digest,
            "task_catalog_upstream_file": catalog_upstream,
            "task_catalog_export_file": catalog_export,
        },
        "episode_count": len(episodes),
        "episodes": episodes,
    }
    source["source_manifest_sha256"] = canonical_sha256(source)
    parsed_source = SourceManifest.from_record(source, require_formal=False)

    candidates: list[dict[str, Any]] = []
    for episode_id, eligible in eligible_by_episode:
        for episode_position, (boundary, segment_index) in enumerate(eligible):
            ordinal = len(candidates)
            if len(eligible) == 1:
                position = "only"
            elif episode_position == 0:
                position = "first"
            elif episode_position == len(eligible) - 1:
                position = "last"
            else:
                position = "interior"
            candidates.append(
                {
                    "index": ordinal,
                    "sample_id": DEFAULT_CONFIG.sample_id(ordinal),
                    "episode_id": episode_id,
                    "boundary_frame": boundary,
                    "split": split,
                    "selection_stratum": (
                        f"episode-{episode_id}-action-config-{segment_index:02d}-{position}"
                    ),
                    "instruction_source": {
                        "kind": "action_config",
                        "text_pointer": f"/label_info/action_config/{segment_index}/action_text",
                        "start_pointer": f"/label_info/action_config/{segment_index}/start_frame",
                        "end_pointer": f"/label_info/action_config/{segment_index}/end_frame",
                        "end_semantics": "exclusive",
                    },
                }
            )
    inventory: dict[str, Any] = {
        "schema_version": CANDIDATE_INVENTORY_SCHEMA,
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "scope": "reviewed-seven-episode-complete-eligible-full-frontier",
        "source_manifest_sha256": parsed_source.source_manifest_sha256,
        "formal_ready": True,
        "formal_blockers": [],
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    inventory["candidate_inventory_sha256"] = canonical_sha256(inventory)
    CandidateInventory.from_record(
        inventory, source_manifest=parsed_source, require_formal=False
    )
    observed_lock = (
        len(episodes),
        len(candidates),
        source["source_manifest_sha256"],
        inventory["candidate_inventory_sha256"],
    )
    expected_lock = (
        EXPECTED_FULL_EPISODE_COUNT,
        EXPECTED_FULL_CANDIDATE_COUNT,
        EXPECTED_FULL_SOURCE_MANIFEST_SHA256,
        EXPECTED_FULL_CANDIDATE_INVENTORY_SHA256,
    )
    if observed_lock != expected_lock:
        raise ValueError("generated Full inventory differs from the frozen lock")
    write_create_only(args.source_output, source)
    write_create_only(args.candidate_output, inventory)
    print(
        json.dumps(
            {
                "source_manifest_sha256": source["source_manifest_sha256"],
                "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
                "episode_count": len(episodes),
                "candidate_count": len(candidates),
                "episode_candidate_counts": {
                    episode_id: len(items) for episode_id, items in eligible_by_episode
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
