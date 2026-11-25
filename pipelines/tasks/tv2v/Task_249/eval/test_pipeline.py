"""Task-specific contract tests for the Task 249 pipeline."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import threading

import cv2
import numpy as np
import pytest
from botocore.exceptions import ClientError


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BANNER_START_INDEX,
    BOX_MIN_INTERIOR,
    BOX_THICKNESS,
    OBSERVATION_FRAMES,
    PROMPT_SHA256,
    PROMPT_TEXT,
)
from src.pipeline.frame_cache import cache_frame_path  # noqa: E402
from src.pipeline.full_shard import (  # noqa: E402
    ASSIGNMENT,
    EXECUTION_PLAN_SCHEMA,
    FULL_ENTRYPOINT,
    canonical_digest,
    clip_shard_index,
    full_execution_id,
    merge_shard_audits,
    select_full_shard,
    shard_plan,
    validate_execution_plan,
    validate_source_inventory,
)
from src.pipeline.pipeline import generate_dataset, validate_sample  # noqa: E402
from src.pipeline.source import load_candidates, select_candidates  # noqa: E402
from src.pipeline.video import inspect_video, render_target  # noqa: E402
from scripts.stage_raw import build_stream_plan, stage_stream_plan  # noqa: E402


COMMIT = "1" * 40


def _payload(split: str, annotations: list[dict[str, object]]) -> dict[str, object]:
    return {
        "info": {
            "split": split,
            "video_metadata": {
                "video-a": {"frame_width": 512, "frame_height": 320, "fps": 30.0},
                "video-b": {"frame_width": 512, "frame_height": 320, "fps": 30.0},
            },
        },
        "annotations": annotations,
        "noun_categories": [
            {"id": 1, "name": "knife"},
            {"id": 2, "name": "bowl"},
            {"id": 5, "name": "unrenderable_" + "taxonomy_" * 80},
        ],
        "verb_categories": [
            {"id": 3, "name": "take"},
            {"id": 4, "name": "open"},
        ],
    }


def _annotation(
    uid: str,
    *,
    video_uid: str,
    clip_uid: str,
    clip_frame: int,
    noun: int = 1,
    verb: int = 3,
    ttc: float = 0.8,
    box: list[float] | None = None,
) -> dict[str, object]:
    return {
        "uid": uid,
        "video_uid": video_uid,
        "clip_uid": clip_uid,
        "frame": clip_frame + 100,
        "clip_frame": clip_frame,
        "objects": [
            {
                "box": box or [120.0, 90.0, 260.0, 230.0],
                "noun_category_id": noun,
                "verb_category_id": verb,
                "time_to_contact": ttc,
            }
        ],
    }


def _raw_tree(root: Path) -> None:
    annotations = root / "annotations"
    annotations.mkdir(parents=True)
    train = [
        _annotation(
            "train-eligible",
            video_uid="video-a",
            clip_uid="clip-a",
            clip_frame=119,
        ),
        _annotation(
            "train-short-context",
            video_uid="video-a",
            clip_uid="clip-a",
            clip_frame=31,
        ),
        {
            **_annotation(
                "train-multiple",
                video_uid="video-a",
                clip_uid="clip-a",
                clip_frame=151,
            ),
            "objects": [
                _annotation(
                    "unused",
                    video_uid="video-a",
                    clip_uid="clip-a",
                    clip_frame=151,
                )["objects"][0],
                {
                    "box": [10.0, 20.0, 80.0, 100.0],
                    "noun_category_id": 2,
                    "verb_category_id": 4,
                    "time_to_contact": 1.2,
                },
            ],
        },
        _annotation(
            "train-bad-ttc",
            video_uid="video-a",
            clip_uid="clip-a",
            clip_frame=183,
            ttc=0.0,
        ),
        _annotation(
            "train-unrenderable",
            video_uid="video-a",
            clip_uid="clip-a",
            clip_frame=215,
            noun=5,
        ),
        _annotation(
            "train-unavailable-source",
            video_uid="video-a",
            clip_uid="964575bd-afec-4815-af83-e93e60d46602",
            clip_frame=247,
        ),
    ]
    val = [
        _annotation(
            "val-eligible",
            video_uid="video-b",
            clip_uid="clip-b",
            clip_frame=128,
            noun=2,
            verb=4,
            ttc=1.25,
            box=[20.0, 60.0, 180.0, 250.0],
        )
    ]
    (annotations / "fho_sta_train.json").write_text(
        json.dumps(_payload("train", train)), encoding="utf-8"
    )
    (annotations / "fho_sta_val.json").write_text(
        json.dumps(_payload("val", val)), encoding="utf-8"
    )


def _cache_frames(frame_cache: Path, candidates: list[object]) -> None:
    for candidate in candidates:
        for offset, number in enumerate(
            range(candidate.observation_start_clip_frame, candidate.clip_frame + 1)
        ):
            x = np.arange(512, dtype=np.uint16)[None, :]
            y = np.arange(320, dtype=np.uint16)[:, None]
            frame = np.empty((320, 512, 3), dtype=np.uint8)
            frame[:, :, 0] = ((x + offset * 3) % 256).astype(np.uint8)
            frame[:, :, 1] = ((y + offset * 5) % 256).astype(np.uint8)
            frame[:, :, 2] = (((x // 2 + y // 2) + offset * 7) % 256).astype(np.uint8)
            path = cache_frame_path(frame_cache, candidate.clip_uid, number)
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])


def test_prompt_is_exact_frozen_bytes() -> None:
    assert len(PROMPT_TEXT.encode("utf-8")) == 412
    assert not PROMPT_TEXT.endswith("\n")
    assert hashlib.sha256(PROMPT_TEXT.encode("utf-8")).hexdigest() == PROMPT_SHA256
    assert (
        PROMPT_SHA256
        == "8d941509cd46939d87a9473dc26efea1cc4aceced00d46e759d38aba6b4b92a1"
    )


def test_candidate_inventory_is_deterministic_and_excludes_ambiguous_records(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    first, first_audit = load_candidates(raw)
    second, second_audit = load_candidates(raw)
    assert first == second
    assert first_audit == second_audit
    assert [item.annotation_uid for item in first] == ["train-eligible", "val-eligible"]
    assert [item.sample_index for item in first] == [0, 1]
    assert first_audit["exclusion_counts"] == {
        "insufficient_observation_context": 1,
        "multiple_objects": 1,
        "non_positive_time_to_contact": 1,
        "unrenderable_banner_text": 1,
        "unavailable_source_clip": 1,
    }


def test_explicit_candidate_selection_is_canonical_and_fail_closed(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    candidates, _ = load_candidates(raw)
    selected = select_candidates(candidates, candidate_indices=[1, 0])
    assert [item.sample_index for item in selected] == [0, 1]
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_candidates(candidates, num_samples=1, candidate_indices=[1])
    with pytest.raises(ValueError, match="must be unique"):
        select_candidates(candidates, candidate_indices=[1, 1])
    with pytest.raises(ValueError, match="between 0 and 1"):
        select_candidates(candidates, candidate_indices=[2])


def test_bounded_raw_stream_plan_binds_official_remote_objects(tmp_path: Path) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    manifest = raw / "clips-manifest.csv"
    manifest.write_text(
        "exported_clip_uid,s3_path\n"
        "clip-a,s3://official-a/public/v2/clips/clip-a.mp4\n"
        "clip-b,s3://official-b/public/v2/clips/clip-b.mp4\n",
        encoding="utf-8",
    )

    class SourceClient:
        def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
            assert Bucket in {"official-a", "official-b"}
            assert Key.startswith("public/v2/clips/clip-")
            return {
                "ContentLength": 123,
                "ETag": '"source-etag"',
                "LastModified": datetime(2026, 8, 16, tzinfo=timezone.utc),
            }

    first = build_stream_plan(raw, manifest, SourceClient(), workers=2)
    second = build_stream_plan(raw, manifest, SourceClient(), workers=2)
    assert first == second
    assert first["object_count"] == 4
    assert first["bounded_local_clip_count"] == 1
    assert [item["relative_path"] for item in first["objects"]] == [
        "annotations/fho_sta_train.json",
        "annotations/fho_sta_val.json",
        "clips/clip-a.mp4",
        "clips/clip-b.mp4",
    ]
    assert all(
        item["source_etag"] == "source-etag"
        for item in first["objects"]
        if item["source_kind"] == "s3"
    )


def test_bounded_raw_stream_apply_is_verified_and_cleans_temp(tmp_path: Path) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    manifest = raw / "clips-manifest.csv"
    manifest.write_text(
        "exported_clip_uid,s3_path\n"
        "clip-a,s3://official-a/public/v2/clips/clip-a.mp4\n"
        "clip-b,s3://official-b/public/v2/clips/clip-b.mp4\n",
        encoding="utf-8",
    )
    source_bytes = b"official clip bytes" * 11

    class SourceClient:
        def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
            return {
                "ContentLength": len(source_bytes),
                "ETag": '"source-etag"',
                "LastModified": datetime(2026, 8, 16, tzinfo=timezone.utc),
            }

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
            return {
                "ContentLength": len(source_bytes),
                "ETag": '"source-etag"',
                "Body": io.BytesIO(source_bytes),
            }

    class DestinationClient:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], dict[str, object]] = {}
            self.lock = threading.Lock()

        def head_object(
            self, *, Bucket: str, Key: str, VersionId: str | None = None
        ) -> dict[str, object]:
            try:
                item = self.objects[(Bucket, Key)]
            except KeyError as error:
                raise ClientError(
                    {"Error": {"Code": "404", "Message": "missing"}},
                    "HeadObject",
                ) from error
            if VersionId is not None and VersionId != item["VersionId"]:
                raise AssertionError("unexpected VersionId")
            return dict(item)

        def put_object(self, **kwargs: object) -> dict[str, object]:
            bucket = str(kwargs["Bucket"])
            key = str(kwargs["Key"])
            body = kwargs["Body"]
            assert hasattr(body, "read")
            assert kwargs["Tagging"] == "Owner=task-owner"
            payload = body.read()
            with self.lock:
                if (bucket, key) in self.objects:
                    raise AssertionError("test publisher attempted overwrite")
                version_id = f"version-{len(self.objects) + 1}"
                self.objects[(bucket, key)] = {
                    "Body": payload,
                    "ContentLength": len(payload),
                    "Metadata": dict(kwargs["Metadata"]),
                    "ServerSideEncryption": "AES256",
                    "VersionId": version_id,
                    "TagSet": [{"Key": "Owner", "Value": "task-owner"}],
                }
            return {"VersionId": version_id}

        def get_object(
            self, *, Bucket: str, Key: str, VersionId: str
        ) -> dict[str, object]:
            item = self.objects[(Bucket, Key)]
            assert item["VersionId"] == VersionId
            return {"Body": io.BytesIO(item["Body"])}

        def get_object_tagging(
            self, *, Bucket: str, Key: str, VersionId: str
        ) -> dict[str, object]:
            item = self.objects[(Bucket, Key)]
            assert item["VersionId"] == VersionId
            return {"TagSet": list(item["TagSet"])}

    source = SourceClient()
    destination = DestinationClient()
    plan = build_stream_plan(raw, manifest, source, workers=2)
    work_dir = tmp_path / "stream-work"
    inventory_path = tmp_path / "source-inventory.json"
    result_path = tmp_path / "stream-result.json"
    result = stage_stream_plan(
        plan,
        root=raw,
        work_dir=work_dir,
        source_client=source,
        destination_client=destination,
        output_inventory=inventory_path,
        output_result=result_path,
        workers=2,
    )
    assert result["status"] == "PASS"
    assert result["payload_object_count"] == 4
    assert inventory_path.is_file()
    assert result_path.is_file()
    assert not list(work_dir.iterdir())
    assert len(destination.objects) == 5
    assert all(
        item["TagSet"] == [{"Key": "Owner", "Value": "task-owner"}]
        for item in destination.objects.values()
    )
    first_item = next(iter(destination.objects.values()))
    first_item["TagSet"] = []
    with pytest.raises(ValueError, match="required exact Owner tag"):
        stage_stream_plan(
            plan,
            root=raw,
            work_dir=work_dir,
            source_client=source,
            destination_client=destination,
            output_inventory=inventory_path,
            output_result=result_path,
            workers=2,
        )
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    validate_source_inventory(inventory)
    unsafe_inventory = copy.deepcopy(inventory)
    unsafe_inventory["objects"][0]["relative_path"] = "../escape"
    unsafe_inventory["objects"][0]["s3_uri"] = (
        f"{unsafe_inventory['raw_prefix']}../escape"
    )
    unsafe_inventory["inventory_sha256"] = canonical_digest(
        unsafe_inventory, "inventory_sha256"
    )
    with pytest.raises(ValueError, match="unsafe"):
        validate_source_inventory(unsafe_inventory)


def test_generation_four_file_metadata_render_and_resume(tmp_path: Path) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    candidates, _ = load_candidates(raw)
    frame_cache = tmp_path / "frame-cache"
    _cache_frames(frame_cache, candidates)
    output = tmp_path / "output"

    first = generate_dataset(
        ego4d_root=raw,
        frame_cache=frame_cache,
        output_root=output,
        commit=COMMIT,
        num_samples=1,
    )
    assert first["generated_sample_count"] == 1
    assert first["skipped_sample_count"] == 0
    sample = output / candidates[0].sample_id
    assert {path.name for path in sample.iterdir()} == {
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
    }
    assert (sample / "prompt.txt").read_bytes() == PROMPT_TEXT.encode("utf-8")
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidates[0].sample_id,
        expected_commit=COMMIT,
        require_1_2=True,
    )
    assert metadata["optional"]["official_bbox_xyxy"] == [120.0, 90.0, 260.0, 230.0]
    assert metadata["optional"]["noun_name"] == "knife"
    assert metadata["optional"]["verb_name"] == "take"
    assert metadata["optional"]["time_to_contact_seconds"] == 0.8
    assert metadata["optional"]["display_noun_name"] == "knife"
    assert metadata["optional"]["display_verb_name"] == "take"
    assert metadata["optional"]["display_time_to_contact_text"] == "0.8"
    assert metadata["optional"]["banner_text"] == (
        "NEXT: knife\nACTION: take | CONTACT: 0.8 s"
    )
    assert metadata["optional"]["banner_lines"] == [
        "NEXT: knife",
        "ACTION: take | CONTACT: 0.8 s",
    ]

    _, input_frames = inspect_video(sample / "input_video.mp4")
    _, target_frames = inspect_video(sample / "target_video.mp4")
    changed = [
        index
        for index, (source, target) in enumerate(zip(input_frames, target_frames))
        if np.any(source != target)
    ]
    assert changed == list(range(BANNER_START_INDEX, OBSERVATION_FRAMES))
    assert first["samples"][0]["pair_audit"]["overlay_exterior_max_channel_delta"] == 0

    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sample.iterdir()
    }
    second = generate_dataset(
        ego4d_root=raw,
        frame_cache=frame_cache,
        output_root=output,
        commit=COMMIT,
        num_samples=1,
    )
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sample.iterdir()
    }
    assert second["generated_sample_count"] == 0
    assert second["skipped_sample_count"] == 1
    assert before == after
    clean_output = tmp_path / "clean-output"
    clean = generate_dataset(
        ego4d_root=raw,
        frame_cache=frame_cache,
        output_root=clean_output,
        commit=COMMIT,
        num_samples=1,
    )
    clean_sample = clean_output / candidates[0].sample_id
    reproduced = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in clean_sample.iterdir()
    }
    assert clean["generated_sample_count"] == 1
    assert reproduced == before
    validate_sample(
        sample,
        candidate=candidates[0],
        commit=COMMIT,
        frame_cache=frame_cache,
    )


def test_readable_banner_and_complete_non_occluding_edge_box(tmp_path: Path) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    candidates, _ = load_candidates(raw)
    tiny_edge = replace(
        candidates[0],
        obj=replace(
            candidates[0].obj,
            box_xyxy=(508.0, 250.0, 512.0, 254.0),
            noun_name="screwdriver_(tool)",
            verb_name="hold_(support,_grip,_grasp)",
            time_to_contact=0.1,
        ),
    )
    frames = tuple(
        np.full((320, 512, 3), 127, dtype=np.uint8)
        for _ in range(OBSERVATION_FRAMES)
    )
    targets, _, facts = render_target(frames, tiny_edge)
    assert facts["banner_lines"] == [
        "NEXT: screwdriver",
        "ACTION: hold | CONTACT: 0.1 s",
    ]
    assert facts["text_scale"] >= 0.6
    assert facts["banner_placement"] == "top"
    left, top, right, bottom = facts["rendered_bbox_xyxy"]
    line_margin = (BOX_THICKNESS + 1) // 2
    assert line_margin <= left < right <= 511 - line_margin
    assert line_margin <= top < bottom <= 319 - line_margin
    assert right - left + 1 - 2 * BOX_THICKNESS >= BOX_MIN_INTERIOR
    assert bottom - top + 1 - 2 * BOX_THICKNESS >= BOX_MIN_INTERIOR
    assert bottom < facts["banner_y_start"] or top >= facts["banner_y_end_exclusive"]
    interior = targets[-1][
        top + BOX_THICKNESS : bottom - BOX_THICKNESS + 1,
        left + BOX_THICKNESS : right - BOX_THICKNESS + 1,
    ]
    assert interior.size > 0
    assert np.all(interior == 127)

    top_object = replace(
        tiny_edge,
        obj=replace(tiny_edge.obj, box_xyxy=(100.0, 0.0, 300.0, 80.0)),
    )
    _, _, top_facts = render_target(frames, top_object)
    assert top_facts["banner_placement"] == "bottom"
    _, top, _, bottom = top_facts["rendered_bbox_xyxy"]
    assert bottom < top_facts["banner_y_start"] or top >= top_facts[
        "banner_y_end_exclusive"
    ]


def test_generation_supports_explicit_candidate_indices(tmp_path: Path) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    candidates, _ = load_candidates(raw)
    frame_cache = tmp_path / "frame-cache"
    _cache_frames(frame_cache, candidates)
    output = tmp_path / "output"
    result = generate_dataset(
        ego4d_root=raw,
        frame_cache=frame_cache,
        output_root=output,
        commit=COMMIT,
        candidate_indices=[1],
    )
    assert result["selected_candidate_indices"] == [1]
    assert [item.name for item in output.iterdir()] == [candidates[1].sample_id]


def test_full_clip_shards_are_complete_disjoint_and_fail_closed(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    base, _ = load_candidates(raw)
    candidates = [
        replace(
            base[index % len(base)],
            sample_index=index,
            clip_uid=f"clip-{index:03d}",
            annotation_uid=f"annotation-{index:03d}",
        )
        for index in range(18)
    ]
    shard_count = 3
    shards = [
        select_full_shard(candidates, shard_count=shard_count, shard_index=index)
        for index in range(shard_count)
    ]
    observed = sorted(item.sample_index for shard in shards for item in shard)
    assert observed == list(range(len(candidates)))
    assert len({item.sample_index for shard in shards for item in shard}) == len(
        candidates
    )
    for candidate in candidates:
        owners = [
            index for index, shard in enumerate(shards) if candidate in shard
        ]
        assert owners == [clip_shard_index(candidate.clip_uid, shard_count)]
    with pytest.raises(ValueError, match="0 <= shard_index"):
        select_full_shard(candidates, shard_count=3, shard_index=3)

    execution_id = full_execution_id(
        commit=COMMIT,
        task_tree_sha256="3" * 64,
        dependency_lock_sha256="4" * 64,
        source_inventory_sha256="2" * 64,
        shard_count=shard_count,
        workers_by_shard=[4, 4, 2],
    )
    assert execution_id == full_execution_id(
        commit=COMMIT,
        task_tree_sha256="3" * 64,
        dependency_lock_sha256="4" * 64,
        source_inventory_sha256="2" * 64,
        shard_count=shard_count,
        workers_by_shard=[4, 4, 2],
    )

    candidate_inventory = {"candidate_inventory_sha256": "5" * 64}
    shard_plans = [
        shard_plan(
            candidates,
            commit=COMMIT,
            source_inventory_sha256="2" * 64,
            execution_id=execution_id,
            shard_count=shard_count,
            shard_index=index,
            workers=workers,
        )
        for index, workers in enumerate([4, 4, 2])
    ]
    execution_plan: dict[str, object] = {
        "schema": EXECUTION_PLAN_SCHEMA,
        "status": "PLANNED",
        "pipeline_commit": COMMIT,
        "task_tree_sha256": "3" * 64,
        "dependency_lock_sha256": "4" * 64,
        "source_inventory_sha256": "2" * 64,
        "final_prefix": (
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
            "Task_249_next_active_object_anticipation/"
        ),
        "entrypoint": FULL_ENTRYPOINT,
        "execution_id": execution_id,
        "candidate_inventory": candidate_inventory,
        "shard_count": shard_count,
        "workers_by_shard": [4, 4, 2],
        "sample_count": len(candidates),
        "clip_count": len(candidates),
        "shards": shard_plans,
        "plan_sha256": "",
    }
    execution_plan["plan_sha256"] = canonical_digest(execution_plan, "plan_sha256")
    validate_execution_plan(
        execution_plan,
        candidates=candidates,
        candidate_inventory=candidate_inventory,
        commit=COMMIT,
        task_tree_sha256="3" * 64,
        dependency_lock_sha256="4" * 64,
        source_inventory_sha256="2" * 64,
    )
    drifted_plan = copy.deepcopy(execution_plan)
    drifted_plan["workers_by_shard"] = [4, 3, 2]
    with pytest.raises(ValueError, match="digest"):
        validate_execution_plan(
            drifted_plan,
            candidates=candidates,
            candidate_inventory=candidate_inventory,
            commit=COMMIT,
            task_tree_sha256="3" * 64,
            dependency_lock_sha256="4" * 64,
            source_inventory_sha256="2" * 64,
        )

    audits: list[dict[str, object]] = []
    for index, shard in enumerate(shards):
        sample_audits = [{"sample_id": item.sample_id} for item in shard]
        objects = [
            {
                "key": (
                    "final/taxonomy/Task_249_next_active_object_anticipation/"
                    f"{item.sample_id}/{name}"
                ),
                "bytes": item.sample_index + len(name) + 1,
                "sha256": hashlib.sha256(
                    f"{item.sample_id}/{name}".encode("utf-8")
                ).hexdigest(),
                "version_id": f"version-{item.sample_index}-{name}",
                "disposition": "uploaded",
            }
            for item in shard
            for name in (
                "input_video.mp4",
                "metadata.json",
                "prompt.txt",
                "target_video.mp4",
            )
        ]
        audit: dict[str, object] = {
            "schema": "task249-full-shard-audit/1",
            "status": "PASS",
            "pipeline_commit": COMMIT,
            "execution_id": execution_id,
            "source_inventory_sha256": "2" * 64,
            "final_prefix": (
                "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
                "Task_249_next_active_object_anticipation/"
            ),
            "assignment": ASSIGNMENT,
            "shard_count": shard_count,
            "shard_index": index,
            "workers": [4, 4, 2][index],
            "execution_plan_sha256": execution_plan["plan_sha256"],
            "plan_sha256": shard_plans[index]["plan_sha256"],
            "candidate_inventory": {},
            "sample_count": len(shard),
            "object_count": len(objects),
            "bytes": sum(int(item["bytes"]) for item in objects),
            "generated_sample_count": len(shard),
            "skipped_sample_count": 0,
            "clip_results": [],
            "sample_audits": sample_audits,
            "objects": objects,
            "audit_sha256": "",
        }
        audit["audit_sha256"] = canonical_digest(audit, "audit_sha256")
        audits.append(audit)

    merged = merge_shard_audits(
        audits, candidates=candidates, execution_plan=execution_plan
    )
    assert merged["sample_count"] == len(candidates)
    assert merged["object_count"] == len(candidates) * 4
    assert merged["shard_count"] == shard_count
    with pytest.raises(ValueError, match="incomplete"):
        merge_shard_audits(
            audits[:-1], candidates=candidates, execution_plan=execution_plan
        )

    resume = copy.deepcopy(audits)
    for audit in resume:
        audit["generated_sample_count"] = 0
        audit["skipped_sample_count"] = audit["sample_count"]
        for item in audit["objects"]:
            item["disposition"] = "skipped-identical"
        audit["audit_sha256"] = canonical_digest(audit, "audit_sha256")
    resumed = merge_shard_audits(
        resume,
        candidates=candidates,
        execution_plan=execution_plan,
        baseline=merged,
    )
    assert resumed["generated_sample_count"] == 0
    assert resumed["baseline_inventory_sha256"] == merged["inventory_sha256"]


def test_fingerprint_excludes_pipeline_provenance_but_binds_annotation(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    candidates, _ = load_candidates(raw)
    frame_cache = tmp_path / "frame-cache"
    _cache_frames(frame_cache, candidates)
    output = tmp_path / "output"
    generate_dataset(
        ego4d_root=raw,
        frame_cache=frame_cache,
        output_root=output,
        commit=COMMIT,
        num_samples=1,
    )
    metadata = json.loads(
        (output / candidates[0].sample_id / "metadata.json").read_text(encoding="utf-8")
    )
    original = compute_sample_fingerprint(metadata)
    reordered = json.loads(json.dumps(metadata, sort_keys=True))
    assert compute_sample_fingerprint(reordered) == original
    new_pipeline = copy.deepcopy(metadata)
    new_pipeline["pipeline"]["commit"] = "2" * 40
    assert compute_sample_fingerprint(new_pipeline) == original
    changed_annotation = copy.deepcopy(metadata)
    changed_annotation["optional"]["time_to_contact_seconds"] = 0.9
    assert compute_sample_fingerprint(changed_annotation) != original


def test_extra_file_and_invalid_num_samples_fail_closed(tmp_path: Path) -> None:
    raw = tmp_path / "v2"
    _raw_tree(raw)
    candidates, _ = load_candidates(raw)
    frame_cache = tmp_path / "frame-cache"
    _cache_frames(frame_cache, candidates)
    output = tmp_path / "output"
    generate_dataset(
        ego4d_root=raw,
        frame_cache=frame_cache,
        output_root=output,
        commit=COMMIT,
        num_samples=1,
    )
    sample = output / candidates[0].sample_id
    (sample / "extra.bin").write_bytes(b"not allowed")
    with pytest.raises(ValueError, match="exactly four"):
        validate_sample(
            sample,
            candidate=candidates[0],
            commit=COMMIT,
            frame_cache=frame_cache,
        )
    with pytest.raises(ValueError, match="positive integer"):
        generate_dataset(
            ego4d_root=raw,
            frame_cache=frame_cache,
            output_root=tmp_path / "empty",
            commit=COMMIT,
            num_samples=0,
        )
