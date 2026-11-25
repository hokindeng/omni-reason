"""Executable tests for Task 256's deterministic lane-topology renderer."""

from __future__ import annotations

import importlib
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
from botocore.exceptions import ClientError
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

catalog_module = importlib.import_module("src.pipeline.catalog")
config_module = importlib.import_module("src.pipeline.config")
geometry_module = importlib.import_module("src.pipeline.geometry")
render_module = importlib.import_module("src.pipeline.render")
sample_io_module = importlib.import_module("src.pipeline.sample_io")
run_batch_module = importlib.import_module("scripts.run_batch")
storage_module = importlib.import_module("src.pipeline.storage")


class _FakeListClient:
    def __init__(self, key_count: int) -> None:
        self.key_count = key_count

    def list_objects_v2(self, **_kwargs: object) -> dict[str, int]:
        return {"KeyCount": self.key_count}


class _RetryDownloadClient:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def get_object(self, **_kwargs: object) -> dict[str, object]:
        self.calls += 1
        if self.calls == 1:
            return {"Body": _FailingBody()}
        return {"Body": io.BytesIO(self.payload)}


class _ConditionalPutClient:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.put_calls: list[dict[str, object]] = []
        self.head_calls = 0

    def put_object(self, **kwargs: object) -> dict[str, object]:
        self.put_calls.append(kwargs)
        raise ClientError(
            {
                "Error": {"Code": "PreconditionFailed"},
                "ResponseMetadata": {"HTTPStatusCode": 412},
            },
            "PutObject",
        )

    def head_object(self, **_kwargs: object) -> dict[str, object]:
        self.head_calls += 1
        digest = hashlib.sha256(self.payload).hexdigest()
        return {
            "ContentLength": len(self.payload),
            "Metadata": {"sha256": digest},
            "VersionId": "existing-version",
            "ETag": '"existing-etag"',
        }


class _FinalPreflightClient:
    def __init__(
        self,
        *,
        keys: list[str],
        inventory_payload: bytes,
        commit: str,
        registered: bool,
    ) -> None:
        self.keys = keys
        self.inventory_payload = inventory_payload
        self.commit = commit
        self.registered = registered

    def list_objects_v2(self, **_kwargs: object) -> dict[str, object]:
        return {
            "KeyCount": len(self.keys),
            "Contents": [{"Key": key} for key in self.keys],
            "IsTruncated": False,
        }

    def head_object(self, **kwargs: object) -> dict[str, object]:
        if not self.registered:
            raise ClientError(
                {
                    "Error": {"Code": "404"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                },
                "HeadObject",
            )
        digest = hashlib.sha256(self.inventory_payload).hexdigest()
        return {
            "ContentLength": len(self.inventory_payload),
            "Metadata": {
                "sha256": digest,
                "mode": "full",
                "generation-commit": self.commit,
            },
            "VersionId": "registered-version",
            "ETag": '"registered-etag"',
        }


class _FailingBody:
    def read(self, _size: int) -> bytes:
        raise OSError("synthetic interrupted response")

    def close(self) -> None:
        return None


def _rotation_camera_to_ego() -> list[list[float]]:
    return [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]


def _annotation_document(timestamp: int, ego_x: float) -> dict[str, object]:
    lane_a = [[5.0 - ego_x, 0.0, 0.0], [12.0 - ego_x, 0.0, 0.0], [20.0 - ego_x, 0.0, 0.0]]
    lane_b = [[20.0 - ego_x, 0.0, 0.0], [27.0 - ego_x, 1.0, 0.0], [35.0 - ego_x, 2.0, 0.0]]
    return {
        "version": "OpenLaneV2_V2.0",
        "segment_id": "00000",
        "meta_data": {"source": "ArgoverseV2", "source_id": "synthetic-log"},
        "timestamp": timestamp,
        "sensor": {
            "ring_front_center": {
                "image_path": f"train/00000/image/ring_front_center/{timestamp}.jpg",
                "intrinsic": {
                    "K": [[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]],
                    "distortion": [0.0, 0.0, 0.0],
                },
                "extrinsic": {
                    "rotation": _rotation_camera_to_ego(),
                    "translation": [0.0, 0.0, 0.0],
                },
            }
        },
        "annotation": {
            "lane_segment": [
                {
                    "id": "100",
                    "centerline": lane_a,
                    "left_laneline": lane_a,
                    "right_laneline": lane_a,
                    "left_laneline_type": 0,
                    "right_laneline_type": 0,
                    "is_intersection_or_connector": False,
                },
                {
                    "id": "200",
                    "centerline": lane_b,
                    "left_laneline": lane_b,
                    "right_laneline": lane_b,
                    "left_laneline_type": 0,
                    "right_laneline_type": 0,
                    "is_intersection_or_connector": True,
                },
            ],
            "traffic_element": [],
            "topology_lsls": [[0, 1], [0, 0]],
            "topology_lste": [[], []],
            "area": [],
        },
        "pose": {
            "rotation": np.eye(3).tolist(),
            "translation": [ego_x, 0.0, 0.0],
        },
    }


def _write_synthetic_source(root: Path) -> tuple[Path, Path]:
    annotation_root = root / "annotations"
    info = annotation_root / "train" / "00000" / "info"
    info.mkdir(parents=True)
    for timestamp, ego_x in ((0, 0.0), (6_000_000_000, 12.0)):
        (info / f"{timestamp}-ls.json").write_text(
            json.dumps(_annotation_document(timestamp, ego_x)), encoding="utf-8"
        )
    av2_root = root / "av2"
    log_root = av2_root / "train" / "synthetic-log"
    camera = log_root / "sensors" / "cameras" / "ring_front_center"
    camera.mkdir(parents=True)
    pose_timestamps = np.arange(0, 6_000_000_001, 50_000_000, dtype=np.int64)
    for index, timestamp in enumerate(pose_timestamps):
        image = np.full((120, 160, 3), 64 + index, dtype=np.uint8)
        image[:, :, 1] = 96
        image[:, :, 2] = 128
        Image.fromarray(image).save(camera / f"{int(timestamp)}.jpg", quality=95)
    pose_table = pa.table(
        {
            "timestamp_ns": pose_timestamps,
            "qw": np.ones(len(pose_timestamps)),
            "qx": np.zeros(len(pose_timestamps)),
            "qy": np.zeros(len(pose_timestamps)),
            "qz": np.zeros(len(pose_timestamps)),
            "tx_m": np.linspace(0.0, 12.0, len(pose_timestamps)),
            "ty_m": np.zeros(len(pose_timestamps)),
            "tz_m": np.zeros(len(pose_timestamps)),
        }
    )
    feather.write_feather(pose_table, log_root / "city_SE3_egovehicle.feather")
    return annotation_root, av2_root


def test_frozen_prompt_bytes_and_population() -> None:
    config = config_module.DEFAULT_CONFIG
    expected = (
        "Identify the lane structure of the road in the driving video. In every frame, "
        "draw each lane centerline in a consistent color, and mark lane connectivity with "
        "short arrows from the end of each lane to the start of its successor lane. Keep "
        "the same color for the same lane across frames and keep everything else in the "
        "video unchanged."
    ).encode("utf-8")
    assert config.prompt.encode("utf-8") == expected
    assert len(expected) == 334
    assert hashlib.sha256(expected).hexdigest() == (
        "061606d6390654197bccf4eb0ca00c3cc6ef07ff0575002892702ed63d634e50"
    )
    assert not expected.endswith(b"\n")
    assert (config.source_scene_count, config.annotated_scene_count) == (1000, 850)


def test_pose_interpolation_is_linear_translation_and_slerp() -> None:
    timestamps = np.array([0, 10_000_000], dtype=np.int64)
    quaternions = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    translations = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    pose, method, bracket = geometry_module.interpolate_pose(
        5_000_000, timestamps, quaternions, translations
    )
    assert method == "linear-translation+slerp-rotation"
    assert bracket == 10_000_000
    assert np.allclose(pose.translation, [5.0, 0.0, 0.0])
    assert np.allclose(pose.rotation @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-7)


def test_projection_and_roi_clipping() -> None:
    config = config_module.DEFAULT_CONFIG
    points = np.array([[-60.0, 0.0, 0.0], [10.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    pieces = geometry_module.clip_polyline_to_roi(points)
    assert len(pieces) == 1
    assert np.allclose(pieces[0][0], [-50.0, 0.0, 0.0])
    assert np.allclose(pieces[0][-1], [50.0, 0.0, 0.0])
    visible = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 10.0]])
    segments = geometry_module.project_camera_polyline(
        visible,
        {"K": [[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]]},
        width=160,
        height=120,
        config=config,
    )
    assert segments == (((80, 60), (90, 60)),)


def test_scene_palette_is_stable_and_unique() -> None:
    first = render_module.scene_palette(["3", "1", "2"], "scene")
    second = render_module.scene_palette(["2", "3", "1"], "scene")
    assert first == second
    assert len(set(first.values())) == 3


def test_balanced_clip_ranges_and_final_collision_guard() -> None:
    assert catalog_module.balanced_clip_ranges(155) == ((0, 78), (78, 155))
    assert catalog_module.balanced_clip_ranges(195) == (
        (0, 65),
        (65, 130),
        (130, 195),
    )
    run_batch_module._assert_canonical_final_empty(_FakeListClient(0))
    try:
        run_batch_module._assert_canonical_final_empty(_FakeListClient(1))
    except FileExistsError as error:
        assert "repair plan" in str(error)
    else:
        raise AssertionError("Final collision unexpectedly passed")


def test_staged_camera_cadence_tolerance_is_frozen(tmp_path: Path) -> None:
    camera = tmp_path / "sensors" / "cameras" / "ring_front_center"
    camera.mkdir(parents=True)
    accepted = [0, 100_002_533, 200_005_066]
    for timestamp in accepted:
        (camera / f"{timestamp}.jpg").write_bytes(b"jpeg")
    assert [
        path.stem
        for path in catalog_module.camera_frame_paths(
            tmp_path,
            first_annotation_timestamp_ns=0,
            last_annotation_timestamp_ns=accepted[-1],
        )
    ] == [str(timestamp) for timestamp in accepted]

    rejected_root = tmp_path / "rejected"
    rejected_camera = rejected_root / "sensors" / "cameras" / "ring_front_center"
    rejected_camera.mkdir(parents=True)
    rejected = [0, 100_005_001, 200_010_002]
    for timestamp in rejected:
        (rejected_camera / f"{timestamp}.jpg").write_bytes(b"jpeg")
    try:
        catalog_module.camera_frame_paths(
            rejected_root,
            first_annotation_timestamp_ns=0,
            last_annotation_timestamp_ns=rejected[-1],
        )
    except ValueError as error:
        assert "cadence" in str(error)
    else:
        raise AssertionError("camera cadence above the frozen tolerance unexpectedly passed")


def test_review_prefix_is_content_addressed_and_stage_scoped() -> None:
    run_id = "b" * 64
    root = config_module.DEFAULT_CONFIG.validation_s3_root
    assert run_batch_module._review_prefix("validation", run_id) == (
        f"{root}{run_id}/gate-b/"
    )
    assert run_batch_module._review_prefix("full", run_id) == (
        f"{root}{run_id}/gate-c/"
    )
    run_batch_module._validate_output_prefix(
        "validation", f"{root}{run_id}/gate-b/", run_id
    )
    try:
        run_batch_module._review_prefix("validation", "human-label")
    except ValueError as error:
        assert "generation_run_id" in str(error)
    else:
        raise AssertionError("non-content-addressed review prefix unexpectedly passed")


def test_ephemeral_cleanup_must_remain_under_work_root(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    sample = work_root / "generated" / "sample"
    sample.mkdir(parents=True)
    (sample / "derived.bin").write_bytes(b"derived")
    run_batch_module._remove_ephemeral_tree(sample, work_root=work_root)
    assert not sample.exists()
    try:
        run_batch_module._remove_ephemeral_tree(tmp_path, work_root=work_root)
    except ValueError as error:
        assert "outside work root" in str(error)
    else:
        raise AssertionError("cleanup outside work root unexpectedly passed")


def test_full_preflight_allows_only_registered_canonical_resume(tmp_path: Path) -> None:
    commit = "c" * 40
    run_id = "d" * 64
    inventory = tmp_path / "inventory.json"
    inventory.write_bytes(b'{"inventory":"exact"}\n')
    evidence_prefix = (
        "s3://__OMNI_RV2V_BUCKET__/evidence/Task_256_lane_topology_annotation/runs/"
        f"{run_id}/gate-c/"
    )
    sample_id = "Task_256_lane_topology_annotation_000000000"
    prefix = "final/taxonomy/Task_256_lane_topology_annotation/"

    empty_store = storage_module.S3Store(
        _FinalPreflightClient(
            keys=[],
            inventory_payload=inventory.read_bytes(),
            commit=commit,
            registered=False,
        )
    )
    assert run_batch_module._final_preflight(
        empty_store,
        commit=commit,
        inventory_path=inventory,
        evidence_prefix=evidence_prefix,
        expected_sample_ids={sample_id},
    ) == "empty"

    registered_store = storage_module.S3Store(
        _FinalPreflightClient(
            keys=[f"{prefix}{sample_id}/input_video.mp4"],
            inventory_payload=inventory.read_bytes(),
            commit=commit,
            registered=True,
        )
    )
    assert run_batch_module._final_preflight(
        registered_store,
        commit=commit,
        inventory_path=inventory,
        evidence_prefix=evidence_prefix,
        expected_sample_ids={sample_id},
    ) == "registered-resume"

    unregistered_store = storage_module.S3Store(
        _FinalPreflightClient(
            keys=[f"{prefix}{sample_id}/input_video.mp4"],
            inventory_payload=inventory.read_bytes(),
            commit=commit,
            registered=False,
        )
    )
    try:
        run_batch_module._final_preflight(
            unregistered_store,
            commit=commit,
            inventory_path=inventory,
            evidence_prefix=evidence_prefix,
            expected_sample_ids={sample_id},
        )
    except FileExistsError as error:
        assert "repair plan" in str(error)
    else:
        raise AssertionError("unregistered Final collision unexpectedly passed")

    divergent_store = storage_module.S3Store(
        _FinalPreflightClient(
            keys=[f"{prefix}{sample_id}/unexpected.bin"],
            inventory_payload=inventory.read_bytes(),
            commit=commit,
            registered=True,
        )
    )
    try:
        run_batch_module._final_preflight(
            divergent_store,
            commit=commit,
            inventory_path=inventory,
            evidence_prefix=evidence_prefix,
            expected_sample_ids={sample_id},
        )
    except FileExistsError as error:
        assert "repair plan" in str(error)
    else:
        raise AssertionError("divergent Final object unexpectedly passed")


def test_versioned_download_retries_interrupted_body(tmp_path: Path) -> None:
    payload = b"version-locked-payload"
    identity = storage_module.S3Identity(
        uri="s3://bucket/key",
        version_id="version-1",
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        etag="etag",
        checksum_sha256_base64="checksum",
    )
    client = _RetryDownloadClient(payload)
    destination = tmp_path / "download.bin"
    observed = storage_module.S3Store(client).download_version(
        identity=identity, destination=destination
    )
    assert observed == identity
    assert client.calls == 2
    assert destination.read_bytes() == payload


def test_create_only_upload_resumes_without_new_version(tmp_path: Path) -> None:
    payload = b"already-uploaded-payload"
    source = tmp_path / "payload.bin"
    source.write_bytes(payload)
    client = _ConditionalPutClient(payload)
    observed = storage_module.S3Store(client).put_file_no_overwrite(
        source,
        uri="s3://bucket/key",
        content_type="application/octet-stream",
    )
    assert len(client.put_calls) == 1
    assert client.put_calls[0]["IfNoneMatch"] == "*"
    assert client.head_calls == 1
    assert observed.version_id == "existing-version"
    assert observed.sha256 == hashlib.sha256(payload).hexdigest()


def test_synthetic_inventory_and_lossless_end_to_end(tmp_path: Path) -> None:
    annotation_root, av2_root = _write_synthetic_source(tmp_path)
    row = catalog_module.scan_scene(
        annotation_root, av2_root, split="train", segment_id="00000"
    )
    assert row["av2_log_id"] == "synthetic-log"
    assert row["output_frame_count"] == 61
    inventory = catalog_module.build_inventory([row], complete_population=False)
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
    loaded = catalog_module.load_inventory(inventory_path)
    candidates = catalog_module.catalog(
        loaded, annotation_root=annotation_root, av2_root=av2_root
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    scene = render_module.load_scene_map(candidate)
    assert len(scene.lanes) == 2
    assert scene.topology_edges == (("100", "200"),)
    assert np.allclose(scene.lanes["100"].centerline_city[0], [5.0, 0.0, 0.0])
    output_root = tmp_path / "output"
    result = sample_io_module.generate_candidate(
        candidate,
        output_root=output_root,
        commit="a" * 40,
        verify_raw=True,
    )
    assert result["valid"] is True
    assert result["decoded_input_raw_max_abs_channel_error"] <= 2
    assert result["decoded_target_rerender_max_abs_channel_error"] <= 2
    assert result["decoded_input_raw_channel_error_over_limit_count"] == 0
    assert result["decoded_target_rerender_channel_error_over_limit_count"] == 0
    assert result["outside_overlay_input_target_channel_mismatch_count"] == 0
    sample = output_root / candidate.sample_id
    assert {path.name for path in sample.iterdir()} == sample_io_module.ROOT_ENTRIES
    assert (sample / "prompt.txt").read_bytes() == config_module.PROMPT.encode("utf-8")
    input_probe = sample_io_module.probe_video(sample / "input_video.mp4")
    assert (
        input_probe.codec_name,
        input_probe.profile,
        input_probe.pixel_format,
        input_probe.color_range,
        input_probe.color_space,
        input_probe.color_transfer,
        input_probe.color_primaries,
    ) == (
        "h264",
        "High 4:4:4 Predictive",
        "yuv444p",
        "tv",
        "bt709",
        "iec61966-2-1",
        "bt709",
    )
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["schema_version"] == "1.0"
    assert metadata["task"]["modality"] == "rv2v"
    assert metadata["pipeline"]["version"] == "2.1.0"
    assert [asset["path"] for asset in metadata["reference"]["assets"]] == list(
        config_module.REFERENCE_PATHS
    )
    assert result["reference_relationship_verified"] is True
    assert result["reference_object_count"] == 3
    assert result["payload_object_count"] == 7
    assert metadata["optional"]["evaluation"] == {
        "excluded_known_target_frame_indices": [0, 30, 60],
        "scored_target_frame_count": 58,
        "all_other_target_frames_scored": True,
    }
    assert metadata["optional"]["geometry_contract"]["media_packaging"] == {
        "codec": "H.264 High 4:4:4 Predictive lossless",
        "pixel_format": "yuv444p",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "iec61966-2-1",
        "color_primaries": "bt709",
        "raw_roundtrip_max_abs_channel_error": 2,
        "outside_overlay_input_target_equality": "byte-exact RGB decode",
    }
    assert metadata["optional"]["source_window"]["lane_instance_count"] == 2
    assert metadata["optional"]["source_window"]["topology_edge_count"] == 1
    resumed = sample_io_module.generate_candidate(
        candidate,
        output_root=output_root,
        commit="a" * 40,
        verify_raw=False,
    )
    assert resumed["reference_relationship_verified"] is True

    tampered_root = tmp_path / "tampered-output"
    shutil.copytree(output_root, tampered_root)
    tampered_reference = (
        tampered_root
        / candidate.sample_id
        / config_module.REFERENCE_PATHS[0]
    )
    with Image.open(tampered_reference) as image:
        changed = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    changed[0, 0, 0] ^= 1
    Image.fromarray(changed).save(tampered_reference)
    try:
        sample_io_module.generate_candidate(
            candidate,
            output_root=tampered_root,
            commit="a" * 40,
            verify_raw=False,
        )
    except ValueError as error:
        assert "reference" in str(error).lower()
    else:
        raise AssertionError("tampered Reference unexpectedly passed resume")


def test_reference_inventory_changes_logical_fingerprint() -> None:
    metadata = {
        "task": {
            "id": "Task_256",
            "name": "lane_topology_annotation",
            "modality": "rv2v",
        },
        "source": {
            "dataset": "OpenLane-V2 subset_A",
            "split": "train",
            "sample_id": "scene-window",
            "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/task256/scene-window",
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": "reference/annotated_frame_00_start.png",
                    "mime_type": "image/png",
                    "bytes": 1,
                    "sha256": "1" * 64,
                    "properties": {"width": 1, "height": 1},
                }
            ],
        },
        "optional": {},
    }
    first = sample_io_module.compute_sample_fingerprint(metadata)
    metadata["reference"]["assets"][0]["sha256"] = "2" * 64
    assert first != sample_io_module.compute_sample_fingerprint(metadata)


def test_inventory_digest_rejects_tampering(tmp_path: Path) -> None:
    annotation_root, av2_root = _write_synthetic_source(tmp_path)
    row = catalog_module.scan_scene(
        annotation_root, av2_root, split="train", segment_id="00000"
    )
    inventory = catalog_module.build_inventory([row], complete_population=False)
    inventory["output_frame_count"] += 1
    try:
        catalog_module.validate_inventory(
            inventory, require_complete=False, require_raw_identity=False
        )
    except ValueError as error:
        assert "digest mismatch" in str(error)
    else:
        raise AssertionError("tampered inventory unexpectedly validated")


def test_gate_b_selection_is_frozen_and_coverage_backed() -> None:
    selection = json.loads(
        (TASK_ROOT / "eval" / "2026-08-12_gate-b-selection.json").read_text(
            encoding="utf-8"
        )
    )
    samples = selection["samples"]
    assert selection["formal_validation_sample_count"] == 8 == len(samples)
    assert [row["candidate_index"] for row in samples] == [
        0,
        1,
        208,
        209,
        1404,
        1455,
        1456,
        1457,
    ]
    assert {row["split"] for row in samples} == {"train", "val"}
    strata = {stratum for row in samples for stratum in row["strata"]}
    assert {"scene-start", "scene-middle", "scene-end"} <= strata
    assert {"lane-count-maximum", "topology-edge-maximum"} <= strata


def test_readback_directory_must_retain_sample_id(tmp_path: Path) -> None:
    sample_id = "Task_256_lane_topology_annotation_000000000"
    readback = run_batch_module._new_readback_directory(tmp_path, sample_id)
    assert readback.name == sample_id
    assert readback.parent.name.startswith(f".readback-{sample_id}.")
