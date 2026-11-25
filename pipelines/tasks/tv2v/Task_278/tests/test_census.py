from __future__ import annotations

from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError

from src.pipeline import config, sources
from src.pipeline import census_shards
from src.pipeline.annotations import ActionEpisode
from src.pipeline.media import MediaInfo, VideoScan


def test_adjacent_duplicate_blocks_only_its_structural_window() -> None:
    total_frames = config.WINDOW_FRAMES * 2
    action = ActionEpisode(
        fps=float(config.FPS),
        original_fps=float(config.FPS),
        sample_stride=1,
        total_frames=total_frames,
        start_frame_index=0,
        end_frame_index=total_frames,
        control_scheme=config.EXPECTED_CONTROL_SCHEME,
        masks=tuple(("W",) for _ in range(total_frames)),
        timestamps=tuple(index / config.FPS for index in range(total_frames)),
    )
    hashes = [f"frame-{index:03d}" for index in range(total_frames)]
    hashes[11] = hashes[10]
    scan = VideoScan(
        info=MediaInfo(
            width=config.WIDTH,
            height=config.HEIGHT,
            fps=Fraction(config.FPS, 1),
            frames=total_frames,
            codec="h264",
            pixel_format="yuv420p",
        ),
        frame_hashes=tuple(hashes),
        sampled_mad=(None, *(10.0 for _ in range(total_frames - 1))),
    )
    source = sources.SourceEpisode(
        ordinal=7,
        episode_id="episode-duplicate-regression",
        video_uri="s3://example/video.mp4",
        annotations_uri="s3://example/annotations.tar",
        video_sha256="0" * 64,
        annotations_sha256="1" * 64,
        video_version_id="video-version",
        annotations_version_id="annotations-version",
        video_bytes=1,
        annotations_bytes=1,
        video_path=Path("video.mp4"),
        annotations_path=Path("annotations.tar"),
    )

    with (
        patch.object(sources, "load_action_episode", return_value=action),
        patch.object(sources, "scan_video", return_value=scan),
    ):
        candidates, episode_report, window_rows = sources.audit_source_windows(source)

    assert episode_report["structural_windows"] == 2
    assert episode_report["eligible_windows"] == 1
    assert episode_report["blocked_windows"] == 1
    assert episode_report["rejections_by_reason"] == {
        "source-window-adjacent-duplicate-frame": 1
    }
    assert window_rows[0]["usable"] is False
    assert (
        window_rows[0]["rejection_reason"] == "source-window-adjacent-duplicate-frame"
    )
    assert window_rows[1]["usable"] is True
    assert len(candidates) == 1
    assert candidates[0].window_start == config.WINDOW_FRAMES


def _descriptor(ordinal: int) -> sources.SourceDescriptor:
    episode_id = f"{ordinal:032x}"
    return sources.SourceDescriptor(
        ordinal=ordinal,
        episode_id=episode_id,
        video_uri=f"s3://example/{episode_id}/video.mp4",
        annotations_uri=f"s3://example/{episode_id}/annotations.tar",
        video_sha256="0" * 64,
        annotations_sha256="1" * 64,
        video_version_id="video-version",
        annotations_version_id="annotations-version",
        video_bytes=1,
        annotations_bytes=1,
    )


def test_three_shard_plan_is_complete_disjoint_and_deterministic() -> None:
    descriptors = [_descriptor(index) for index in range(10)]
    with patch.object(config, "EXPECTED_SOURCE_EPISODES", 10):
        first = census_shards.build_census_plan(
            descriptors,
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            shard_count=3,
            workers_per_shard=32,
        )
        second = census_shards.build_census_plan(
            reversed(descriptors),
            source_inventory_sha256="2" * 64,
            producing_commit="3" * 40,
            shard_count=3,
            workers_per_shard=32,
        )
        selected = [
            census_shards.select_census_shard(descriptors, first, index)
            for index in range(3)
        ]

    assert first == second
    assert [len(rows) for rows in selected] == [3, 3, 4]
    assert [row.ordinal for rows in selected for row in rows] == list(range(10))
    assert len(first["run_id"]) == 64


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def test_shard_merge_requires_candidate_window_episode_alignment(
    tmp_path: Path,
) -> None:
    descriptors = [_descriptor(0), _descriptor(1)]
    candidate_rows = [
        {
            "candidate_index": 0,
            "source_ordinal": 0,
            "structural_window_index": 0,
            "freeze_length": 8,
            "action_category": "locomotion",
        },
        {
            "candidate_index": 101,
            "source_ordinal": 1,
            "structural_window_index": 1,
            "freeze_length": 12,
            "action_category": "rotation",
        },
    ]
    window_rows = [
        {
            "candidate_index": 0,
            "source_ordinal": 0,
            "structural_window_index": 0,
            "usable": True,
            "rejection_reason": None,
        },
        {
            "candidate_index": 1,
            "source_ordinal": 0,
            "structural_window_index": 1,
            "usable": False,
            "rejection_reason": "below-motion-threshold",
        },
        {
            "candidate_index": 100,
            "source_ordinal": 1,
            "structural_window_index": 0,
            "usable": False,
            "rejection_reason": "unsupported-prompt-control",
        },
        {
            "candidate_index": 101,
            "source_ordinal": 1,
            "structural_window_index": 1,
            "usable": True,
            "rejection_reason": None,
        },
    ]
    episode_rows = [
        {
            "episode_id": descriptors[0].episode_id,
            "source_ordinal": 0,
            "structural_windows": 2,
            "eligible_windows": 1,
            "blocked_windows": 1,
            "rejections_by_reason": {"below-motion-threshold": 1},
        },
        {
            "episode_id": descriptors[1].episode_id,
            "source_ordinal": 1,
            "structural_windows": 2,
            "eligible_windows": 1,
            "blocked_windows": 1,
            "rejections_by_reason": {"unsupported-prompt-control": 1},
        },
    ]
    _write_jsonl(tmp_path / "candidate-ledger.jsonl", candidate_rows)
    _write_jsonl(tmp_path / "window-audit.jsonl", window_rows)
    _write_jsonl(tmp_path / "episode-audit.jsonl", episode_rows)
    expected = {
        "raw_episode_count": 2,
        "candidate_count": 2,
        "structural_window_count": 4,
        "blocked_window_count": 2,
        "unknown_window_count": 0,
        "prompt_incompatible_window_count": 1,
        "counts_by_freeze_length_and_action_category": {
            "12:rotation": 1,
            "8:locomotion": 1,
        },
        "counts_by_rejection_reason": {
            "below-motion-threshold": 1,
            "unsupported-prompt-control": 1,
        },
    }
    outputs = {name: BytesIO() for name in census_shards.LEDGER_FILES}

    observed = census_shards._validate_and_merge_shard(
        tmp_path,
        {"census": expected},
        descriptors,
        outputs,
    )

    assert observed == expected
    assert outputs["candidate_ledger"].getvalue().count(b"\n") == 2


class _FakeCreateOnlyS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, object]] = {}
        self.put_calls = 0

    def head_object(
        self, *, Bucket: str, Key: str, **_kwargs: object
    ) -> dict[str, object]:
        try:
            stored = self.objects[(Bucket, Key)]
        except KeyError as error:
            raise ClientError(
                {"Error": {"Code": "404", "Message": "not found"}},
                "HeadObject",
            ) from error
        return {
            "ContentLength": len(stored["body"]),
            "ChecksumSHA256": stored["checksum"],
            "ServerSideEncryption": stored["encryption"],
            "Metadata": stored["metadata"],
            "VersionId": stored["version_id"],
        }

    def put_object(self, **kwargs: object) -> dict[str, str]:
        self.put_calls += 1
        assert kwargs["IfNoneMatch"] == "*"
        assert kwargs["ServerSideEncryption"] == "AES256"
        key = (str(kwargs["Bucket"]), str(kwargs["Key"]))
        if key in self.objects:
            raise ClientError(
                {"Error": {"Code": "PreconditionFailed", "Message": "exists"}},
                "PutObject",
            )
        body = kwargs["Body"].read()
        self.objects[key] = {
            "body": body,
            "checksum": kwargs["ChecksumSHA256"],
            "encryption": kwargs["ServerSideEncryption"],
            "metadata": kwargs["Metadata"],
            "version_id": "version-1",
        }
        return {"VersionId": "version-1"}


def test_create_only_publication_resumes_only_identical_object(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.jsonl"
    artifact.write_bytes(b'{"value":1}\n')
    client = _FakeCreateOnlyS3()

    created = census_shards.publish_file_create_only(
        artifact,
        "s3://example/versioned/artifact.jsonl",
        client=client,
        content_type="application/x-ndjson",
    )
    resumed = census_shards.publish_file_create_only(
        artifact,
        "s3://example/versioned/artifact.jsonl",
        client=client,
        content_type="application/x-ndjson",
    )

    assert created == resumed
    assert created["version_id"] == "version-1"
    assert created["server_side_encryption"] == "AES256"
    assert client.put_calls == 1
