from __future__ import annotations

import json
import runpy
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
import pytest

from src.pipeline import (
    config,
    full_shards,
    media,
    sample_io,
    sources,
    training_feature_shards,
    training_features,
    training_selection,
)
from src.pipeline import pipeline as pipeline_module

_SCREENING_POLICY_ID = "c" * 64


def _screening_policy() -> dict[str, object]:
    return training_features.freeze_screening_policy(
        {
            "schema": training_features.POLICY_SCHEMA,
            "staging_min_interval_mean_mad": 0.5,
            "staging_motion_reference": 2.0,
            "staging_max_dark_frame_fraction": 0.2,
            "staging_max_flat_frame_fraction": 0.2,
            "staging_max_histogram_jump": 0.5,
            "composition_min_mean_luma": 20.0,
            "composition_max_mean_luma": 235.0,
            "composition_min_mean_luma_std": 10.0,
            "composition_contrast_reference": 40.0,
            "composition_min_edge_energy": 2.0,
            "composition_edge_reference": 10.0,
            "scene_distance_threshold": 0.1,
            "visual_distance_threshold": 0.03,
            "motion_bin_boundaries": [1.0, 3.0],
        }
    )


def _metric_row(
    candidate_index: int,
    *,
    scene_value: float,
    visual_value: float,
    motion: float = 2.0,
    dark_fraction: float = 0.0,
) -> dict[str, object]:
    candidate = _candidate_row(candidate_index)
    return {
        "schema": training_features.METRIC_ROW_SCHEMA,
        "candidate_index": candidate["candidate_index"],
        "sample_id": candidate["sample_id"],
        "episode_id": candidate["episode_id"],
        "source_ordinal": candidate["source_ordinal"],
        "decoded_frame_count": 81,
        "mean_luma": 100.0,
        "mean_luma_std": 30.0,
        "mean_edge_energy": 8.0,
        "dark_frame_fraction": dark_fraction,
        "flat_frame_fraction": 0.0,
        "maximum_histogram_jump": 0.1,
        "interval_mean_mad": motion,
        "scene_descriptor": [scene_value] * 32,
        "visual_descriptor": [visual_value] * 96,
        "temporal_region": "middle",
    }


def _descriptor(ordinal: int) -> sources.SourceDescriptor:
    episode_id = f"{ordinal:032x}"
    return sources.SourceDescriptor(
        ordinal=ordinal,
        episode_id=episode_id,
        video_uri=f"s3://raw/{episode_id}/video.mp4",
        annotations_uri=f"s3://raw/{episode_id}/annotations.tar",
        video_sha256="0" * 64,
        annotations_sha256="1" * 64,
        video_version_id="video-version",
        annotations_version_id="annotations-version",
        video_bytes=1,
        annotations_bytes=1,
    )


def _episode_row(ordinal: int, eligible: int, blocked: int) -> dict[str, object]:
    return {
        "episode_id": f"{ordinal:032x}",
        "source_ordinal": ordinal,
        "frames": 81 * (eligible + blocked),
        "structural_windows": eligible + blocked,
        "eligible_windows": eligible,
        "blocked_windows": blocked,
        "prompt_incompatible_windows": 0,
        "rejections_by_reason": {},
    }


def _candidate_row(
    candidate_index: int,
    *,
    action_category: str = "locomotion",
    dominant_keys: list[str] | None = None,
    freeze_length: int = 8,
) -> dict[str, object]:
    source_ordinal = candidate_index // 100
    episode_id = f"{source_ordinal:032x}"
    return {
        "sample_id": f"Task_278_action-conditioned_gameplay_stutter_repair_{candidate_index:09d}",
        "candidate_index": candidate_index,
        "episode_id": episode_id,
        "source_ordinal": source_ordinal,
        "structural_window_index": candidate_index % 100,
        "window_start_frame": (candidate_index % 100) * 81,
        "window_end_frame_exclusive": (candidate_index % 100 + 1) * 81,
        "freeze_start_frame": (candidate_index % 100) * 81 + 20,
        "freeze_end_frame_exclusive": (candidate_index % 100) * 81 + 28,
        "freeze_length": freeze_length,
        "action_category": action_category,
        "dominant_keys": dominant_keys or ["W"],
        "interval_mean_mad": 2.0 + candidate_index / 1000,
        "interval_min_mad": 1.0 + candidate_index / 1000,
        "action_rle_segments": 1,
    }


def _feature_row(
    candidate: dict[str, object],
    *,
    scene: str,
    visual_cluster: str,
    motion: str = "medium",
    temporal: str = "middle",
    staging_pass: bool = True,
    composition_pass: bool = True,
    score: float = 0.8,
) -> dict[str, object]:
    return {
        "candidate_index": candidate["candidate_index"],
        "sample_id": candidate["sample_id"],
        "episode_id": candidate["episode_id"],
        "source_ordinal": candidate["source_ordinal"],
        "screening_policy_id": _SCREENING_POLICY_ID,
        "scene_cluster_id": scene,
        "visual_similarity_cluster_id": visual_cluster,
        "motion_difficulty_bin": motion,
        "temporal_region": temporal,
        "staging_pass": staging_pass,
        "composition_pass": composition_pass,
        "staging_score": score,
        "composition_score": score,
    }


def _artifact_identity(label: str, rows: int) -> dict[str, object]:
    identity: dict[str, object] = {
        "uri": f"s3://immutable/{label}.jsonl",
        "sha256": ("a" if label == "candidate" else "b") * 64,
        "version_id": f"{label}-version",
        "rows": rows,
    }
    if label == "feature":
        identity["screening_policy_id"] = _SCREENING_POLICY_ID
    return identity


def _selection_for_candidates(
    candidates: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    features = [
        _feature_row(
            candidate,
            scene=f"scene-{candidate['candidate_index']}",
            visual_cluster=f"visual-{candidate['candidate_index']}",
        )
        for candidate in candidates
    ]
    return training_selection.build_training_selection(
        candidates,
        features,
        candidate_ledger_identity=_artifact_identity("candidate", len(candidates)),
        feature_ledger_identity=_artifact_identity("feature", len(features)),
    )


def test_candidate_indices_resolve_only_their_source_ordinals() -> None:
    assert sources.candidate_source_ordinals(
        [2_049_620, 531_908, 2_208_701, 2_653_007]
    ) == (5319, 20496, 22087, 26530)
    with pytest.raises(ValueError, match="outside the complete Raw catalog"):
        sources.candidate_source_ordinals([config.EXPECTED_SOURCE_EPISODES * 100])


def test_training_feature_policy_is_content_addressed_and_clusters_per_scene() -> None:
    policy = _screening_policy()
    metrics = [
        _metric_row(0, scene_value=0.0, visual_value=0.0, motion=0.8),
        _metric_row(1, scene_value=0.01, visual_value=0.01, motion=2.0),
        _metric_row(
            2,
            scene_value=0.8,
            visual_value=0.8,
            motion=4.0,
            dark_fraction=0.5,
        ),
    ]
    features = training_features.apply_screening_policy(metrics, policy)

    assert training_features.validate_screening_policy(policy) == policy
    assert [row["scene_cluster_id"] for row in features] == [
        "scene-000",
        "scene-000",
        "scene-001",
    ]
    assert [row["visual_similarity_cluster_id"] for row in features] == [
        "scene-000-visual-000",
        "scene-000-visual-000",
        "scene-001-visual-000",
    ]
    assert [row["motion_difficulty_bin"] for row in features] == [
        "low",
        "medium",
        "high",
    ]
    assert features[0]["staging_pass"] is True
    assert features[2]["staging_pass"] is False
    drifted = deepcopy(policy)
    drifted["scene_distance_threshold"] = 0.2
    with pytest.raises(ValueError, match="identity drifted"):
        training_features.validate_screening_policy(drifted)


def test_committed_training_screening_policy_matches_calibration_record() -> None:
    task_root = Path(__file__).resolve().parents[1]
    policy = training_features.load_screening_policy(
        task_root / "eval" / "training_screening_policy.json"
    )
    calibration = json.loads(
        (task_root / "eval" / "training_screening_calibration.json").read_text(
            encoding="utf-8"
        )
    )

    assert policy["policy_id"] == (
        "dc200d65075ede97d47fe7c71c84b3503e50d04185e4e10889602fadc612a99c"
    )
    assert calibration["benchmark"]["metric_rows"] == 87
    assert calibration["benchmark"]["workers"] == 1
    assert calibration["parallel_throughput_pilot"]["metric_rows"] == 87
    assert calibration["parallel_throughput_pilot"]["workers"] == 4
    assert calibration["parallel_throughput_pilot"]["metric_ledger_sha256"] == (
        calibration["benchmark"]["metric_ledger_sha256"]
    )
    assert calibration["parallel_throughput_pilot"][
        "fixed_scope_verification"
    ] == {
        "before": "PASS",
        "after": "PASS",
        "publication_allowed": False,
    }
    assert calibration["benchmark"]["source_ordinals"] == [
        5319,
        20496,
        22087,
        26530,
    ]
    assert calibration["chosen_policy"]["policy_id"] == policy["policy_id"]
    assert calibration["benchmark_policy_outcome"] == {
        "quality_pass_rows": 75,
        "quality_rejected_rows": 12,
        "rejections_by_check": {
            "staging_min_interval_mean_mad": 9,
            "staging_max_histogram_jump": 3,
        },
        "scene_clusters": 12,
        "visual_similarity_clusters": 80,
        "quality_pass_visual_similarity_clusters": 72,
    }


def test_training_feature_plan_binds_exact_candidate_weighted_shards() -> None:
    candidates = [_candidate_row(index * 100) for index in range(5)]
    with (
        patch.object(config, "EXPECTED_SOURCE_EPISODES", 5),
        patch.object(config, "EXPECTED_FULL_CANDIDATES", 5),
    ):
        plan = training_feature_shards.build_training_feature_plan(
            candidates,
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            screening_policy_id=_SCREENING_POLICY_ID,
            shard_count=2,
            workers_per_shard=4,
        )
        repeated = training_feature_shards.build_training_feature_plan(
            candidates,
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            screening_policy_id=_SCREENING_POLICY_ID,
            shard_count=2,
            workers_per_shard=4,
        )

        assert plan == repeated
        assert [shard["candidate_count"] for shard in plan["shards"]] == [2, 3]
        assert training_feature_shards.select_training_feature_shard(plan, 0) == (
            0,
            2,
        )
        assert training_feature_shards.select_training_feature_shard(plan, 1) == (
            2,
            5,
        )
        with pytest.raises(ValueError, match="outside the plan"):
            training_feature_shards.select_training_feature_shard(plan, 2)
        changed_workers = training_feature_shards.build_training_feature_plan(
            candidates,
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            screening_policy_id=_SCREENING_POLICY_ID,
            shard_count=2,
            workers_per_shard=2,
        )
        assert changed_workers["run_id"] != plan["run_id"]


def test_training_feature_metrics_decode_the_complete_candidate_window() -> None:
    frames = [
        av.VideoFrame.from_ndarray(
            np.full((36, 64, 3), 32 + index, dtype=np.uint8),
            format="rgb24",
        )
        for index in range(config.WINDOW_FRAMES)
    ]

    class _CodecContext:
        width = 64
        height = 36

    class _Stream:
        codec_context = _CodecContext()
        average_rate = Fraction(config.FPS, 1)

    class _Streams:
        video = [_Stream()]  # noqa: RUF012

    class _Container:
        streams = _Streams()

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, _stream: object):
            return iter(frames)

    candidate = _candidate_row(0)
    with (
        patch.object(config, "WIDTH", 64),
        patch.object(config, "HEIGHT", 36),
        patch.object(training_features.av, "open", return_value=_Container()),
    ):
        metrics = training_features.extract_candidate_metrics(
            Path("unused.mp4"), [candidate]
        )

    assert len(metrics) == 1
    assert metrics[0]["decoded_frame_count"] == config.WINDOW_FRAMES
    assert metrics[0]["temporal_region"] == "middle"
    assert len(metrics[0]["scene_descriptor"]) == 32
    assert len(metrics[0]["visual_descriptor"]) == 96


def test_training_selection_keeps_one_representative_per_scene_without_episode_cap() -> None:
    candidates = [
        _candidate_row(0, action_category="locomotion", dominant_keys=["W"]),
        _candidate_row(
            1,
            action_category="rotation",
            dominant_keys=["J"],
            freeze_length=12,
        ),
        _candidate_row(
            2,
            action_category="combined",
            dominant_keys=["W", "J"],
            freeze_length=16,
        ),
        _candidate_row(3),
        _candidate_row(4),
        _candidate_row(5),
        _candidate_row(6, action_category="locomotion", dominant_keys=["W"]),
    ]
    features = [
        _feature_row(
            candidates[0],
            scene="scene-a",
            visual_cluster="duplicate-a",
            motion="low",
            temporal="early",
            score=0.7,
        ),
        _feature_row(
            candidates[1],
            scene="scene-a",
            visual_cluster="visual-a1",
            motion="medium",
            temporal="middle",
        ),
        _feature_row(
            candidates[2],
            scene="scene-a",
            visual_cluster="visual-a2",
            motion="high",
            temporal="late",
        ),
        _feature_row(candidates[3], scene="scene-b", visual_cluster="visual-b"),
        _feature_row(candidates[4], scene="scene-c", visual_cluster="visual-c"),
        _feature_row(candidates[5], scene="scene-d", visual_cluster="visual-d"),
        _feature_row(
            candidates[6],
            scene="scene-a",
            visual_cluster="duplicate-a",
            motion="low",
            temporal="early",
            score=0.95,
        ),
    ]
    manifest, selected = training_selection.build_training_selection(
        candidates,
        features,
        candidate_ledger_identity=_artifact_identity("candidate", len(candidates)),
        feature_ledger_identity=_artifact_identity("feature", len(features)),
    )
    repeated_manifest, repeated_selected = training_selection.build_training_selection(
        candidates,
        features,
        candidate_ledger_identity=_artifact_identity("candidate", len(candidates)),
        feature_ledger_identity=_artifact_identity("feature", len(features)),
    )

    assert manifest == repeated_manifest
    assert selected == repeated_selected
    assert [row["candidate_index"] for row in selected] == [3, 4, 5, 6]
    assert manifest["counts"]["visual_duplicate_rows_removed"] == 1
    assert manifest["counts"]["within_scene_candidate_rows_removed"] == 2
    assert manifest["counts"]["maximum_selected_per_episode"] == 4
    assert manifest["counts"]["retained_scene_count"] == 4
    assert manifest["selection_policy"]["scene_representative_rule"] == (
        "one-highest-quality-candidate-per-episode-scene"
    )
    assert manifest["selection_policy"]["episode_hard_cap"] is None
    assert manifest["planning_status"] == "below-planning-range"
    assert training_selection.validate_selected_ledger(manifest, selected) == selected


def test_training_selection_quality_checks_fail_closed_without_quota_backfill() -> None:
    candidates = [_candidate_row(0), _candidate_row(1), _candidate_row(2)]
    features = [
        _feature_row(candidates[0], scene="scene", visual_cluster="visual-0"),
        _feature_row(
            candidates[1],
            scene="scene",
            visual_cluster="visual-1",
            staging_pass=False,
        ),
        _feature_row(
            candidates[2],
            scene="scene",
            visual_cluster="visual-2",
            composition_pass=False,
        ),
    ]
    manifest, selected = training_selection.build_training_selection(
        candidates,
        features,
        candidate_ledger_identity=_artifact_identity("candidate", len(candidates)),
        feature_ledger_identity=_artifact_identity("feature", len(features)),
    )

    assert [row["candidate_index"] for row in selected] == [0]
    assert manifest["counts"]["staging_rejected_rows"] == 1
    assert manifest["counts"]["composition_rejected_rows"] == 1
    assert manifest["selection_policy"]["target_changes_membership"] is False


def test_full_plan_is_complete_disjoint_deterministic_and_drift_bound() -> None:
    descriptors = [_descriptor(index) for index in range(5)]
    audit = [
        _episode_row(0, 2, 1),
        _episode_row(1, 3, 0),
        _episode_row(2, 1, 1),
        _episode_row(3, 4, 0),
        _episode_row(4, 2, 1),
    ]
    selected_candidates = [
        _candidate_row(0),
        _candidate_row(100),
        _candidate_row(303),
        _candidate_row(401),
    ]
    selection_manifest, selected_rows = _selection_for_candidates(selected_candidates)
    with (
        patch.object(config, "EXPECTED_SOURCE_EPISODES", 5),
        patch.object(config, "EXPECTED_FULL_CANDIDATES", 12),
        patch.object(config, "EXPECTED_STRUCTURAL_WINDOWS", 15),
        patch.object(config, "EXPECTED_BLOCKED_WINDOWS", 3),
    ):
        first = full_shards.build_full_plan(
            descriptors,
            audit,
            selection_manifest=selection_manifest,
            selected_candidates=selected_rows,
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            shard_count=3,
            workers_per_shard=2,
        )
        second = full_shards.build_full_plan(
            reversed(descriptors),
            audit,
            selection_manifest=selection_manifest,
            selected_candidates=selected_rows,
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            shard_count=3,
            workers_per_shard=2,
        )
        selected = [
            full_shards.select_full_shard(descriptors, audit, first, index)[0]
            for index in range(3)
        ]
        drifted = deepcopy(first)
        drifted["shards"][0]["candidate_count"] += 1
        with pytest.raises(ValueError, match="identity drifted"):
            full_shards.select_full_shard(descriptors, audit, drifted, 0)

    assert first == second
    assert [row.ordinal for shard in selected for row in shard] == list(range(5))
    assert sum(row["candidate_count"] for row in first["shards"]) == 4
    assert sum(row["census_candidate_count"] for row in first["shards"]) == 12
    assert first["candidate_count"] == 4
    assert first["census_candidate_count"] == 12
    assert len(first["plan_id"]) == 64


class _FakeRangeS3:
    def __init__(self, keys: list[tuple[str, int]]) -> None:
        self.keys = keys
        self.calls: list[dict[str, object]] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        start_after = str(kwargs.get("StartAfter", ""))
        prefix = str(kwargs["Prefix"])
        contents = [
            {"Key": key, "Size": size}
            for key, size in self.keys
            if key.startswith(prefix) and key > start_after
        ]
        return {"Contents": contents, "IsTruncated": False}


def test_remote_inventory_is_one_bounded_range_listing() -> None:
    root = config.FINAL_S3_URI.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
    stem = f"{config.TASK_ID}_{config.TASK_NAME}_"
    client = _FakeRangeS3(
        [
            (f"{root}/{stem}000000199/prompt.txt", 9),
            (f"{root}/{stem}000000200/prompt.txt", 10),
            (f"{root}/{stem}000000200/metadata.json", 20),
            (f"{root}/{stem}000000300/prompt.txt", 30),
        ]
    )
    observed = sample_io.list_remote_sample_objects(
        config.FINAL_S3_URI,
        first_candidate_index=200,
        last_candidate_index=299,
        client=client,
    )

    assert observed == {f"{stem}000000200": {"prompt.txt": 10, "metadata.json": 20}}
    assert len(client.calls) == 1


def test_size_ceiling_exclusion_does_not_abort_other_candidates(
    tmp_path: Path,
) -> None:
    runner = object.__new__(pipeline_module.TaskPipeline)
    runner.output_root = tmp_path / "output"
    runner.cache_root = tmp_path / "cache"
    runner.cache_root.mkdir()
    runner.remote_output_uri = "s3://validation/task278"
    runner.producing_commit = "a" * 40
    runner.generation_workers = 2
    runner._client = object()
    excluded = SimpleNamespace(index=1, sample_id="sample-1")
    existing = SimpleNamespace(index=2, sample_id="sample-2")

    def remote_exists(sample_id: str, *_args: object, **_kwargs: object) -> bool:
        return sample_id == "sample-2"

    with (
        patch.object(
            pipeline_module,
            "remote_sample_exists",
            side_effect=remote_exists,
        ),
        patch.object(
            pipeline_module,
            "render_sample",
            side_effect=media.SizeCeilingExceededError(
                input_bytes=config.OUTPUT_MAX_BYTES + 1,
                target_bytes=config.OUTPUT_MAX_BYTES - 1,
            ),
        ),
    ):
        records = runner._process_candidates(
            [(excluded, "boundary"), (existing, "existing")]
        )

    assert [record["status"] for record in records] == [
        "EXCLUDED_SIZE_CEILING",
        "SKIPPED_VALID_REMOTE",
    ]
    assert records[0]["exclusion"]["allowed_common_qps"] == [
        "30",
        "31",
        "32",
        "33",
        "34",
    ]
    assert records[0]["published_objects"] == []
    assert records[0]["local_audit"] is None
    assert not runner.output_root.exists()
    assert runner._record_counts(records) == {
        "processed_candidate_count": 2,
        "materialized_sample_count": 1,
        "excluded_size_ceiling_count": 1,
    }


def test_audit_accepts_only_exact_qp34_exclusion_records(tmp_path: Path) -> None:
    task_root = Path(__file__).resolve().parents[1]
    load_exclusions = runpy.run_path(str(task_root / "scripts" / "audit.py"))[
        "_load_size_ceiling_exclusions"
    ]
    expected_commit = "a" * 40
    sample_id = f"{config.TASK_ID}_{config.TASK_NAME}_000000001"
    result = {
        "schema": "task278-generation-result/1",
        "result": "PASS",
        "producing_commit": expected_commit,
        "requested_candidate_count": 1,
        "output_counts": {
            "processed_candidate_count": 1,
            "materialized_sample_count": 0,
            "excluded_size_ceiling_count": 1,
        },
        "records": [
            {
                "candidate_index": 1,
                "sample_id": sample_id,
                "selection_reason": "test boundary",
                "status": "EXCLUDED_SIZE_CEILING",
                "exclusion": {
                    "reason": "encoded-pair-exceeds-size-ceiling",
                    "allowed_common_qps": ["30", "31", "32", "33", "34"],
                    "input_video_bytes_at_final_qp": config.OUTPUT_MAX_BYTES + 1,
                    "target_video_bytes_at_final_qp": config.OUTPUT_MAX_BYTES - 1,
                    "per_video_size_ceiling_bytes": config.OUTPUT_MAX_BYTES,
                },
                "local_audit": None,
                "published_objects": [],
            }
        ],
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")

    assert load_exclusions(
        [result_path], expected_commit=expected_commit
    ) == {sample_id: result["records"][0]}

    drifted = deepcopy(result)
    drifted["records"][0]["exclusion"]["allowed_common_qps"].append("35")
    result_path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="drifted size-ceiling exclusion"):
        load_exclusions([result_path], expected_commit=expected_commit)
