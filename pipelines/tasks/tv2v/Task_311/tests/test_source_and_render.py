from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.pipeline import render
from src.pipeline.config import (
    BANNER_TOP,
    INPUT_ENCODER_CRF,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PROMPT_TEMPLATE,
    TARGET_ENCODER_CRF,
    TASK_ID,
    TASK_NAME,
    prompt_for_question,
)
from src.pipeline.render import (
    SourceMediaFacts,
    answer_text_box,
    banner_mask,
    draw_answer_banner,
    encoder_crf_for_role,
    normalize_frame,
    output_frame_count,
    selected_source_indices,
)
from src.pipeline.composite_raw import S3RangeReader
from src.pipeline.full import (
    FULL_RECEIPT_SCHEMA,
    group_candidates,
    seal_receipt,
    validate_receipt,
)
from src.pipeline.source import NExTQASource
from src.pipeline.source_screening import SourceScreening
from scripts import screen_source_text
from scripts.screen_source_text import single_character_corner_watermark_persists


FIELDS = [
    "video",
    "frame_count",
    "width",
    "height",
    "question",
    "answer",
    "qid",
    "type",
]


def _write_fixture(root: Path) -> None:
    oe = root / "annotations" / "NExT-OE"
    qa = root / "annotations" / "NExT-QA"
    (root / "NExTVideo").mkdir(parents=True)
    oe.mkdir(parents=True)
    qa.mkdir(parents=True)
    rows = {
        "train": [
            ["10", "30", "8", "6", "what is visible", "a toy", "0", "DO"],
            ["10", "30", "8", "6", "why did it move", "because pushed", "5", "CW"],
            ["10", "30", "8", "6", "what happened after", "it stopped", "1", "TN"],
            ["10", "30", "8", "6", "how did it move", "rolled", "2", "CH"],
            ["10", "30", "8", "6", "what happened before", "a hand came", "3", "TP"],
            ["20", "30", "8", "6", "why same question", "first answer", "0", "CW"],
            ["20", "30", "8", "6", "  WHY   same QUESTION  ", "second answer", "1", "CW"],
            [
                "20",
                "30",
                "8",
                "6",
                "how did this occur",
                "one two three four five six seven eight nine",
                "2",
                "CH",
            ],
        ],
        "val": [
            ["30", "30", "8", "6", "why did it stop", "blocked", "2", "CW"],
            ["30", "30", "8", "6", "what next", "moved again", "2", "TN"],
        ],
        "test": [],
    }
    for split, split_rows in rows.items():
        with (oe / f"{split}.csv").open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(FIELDS)
            writer.writerows(split_rows)
    (qa / "map_vid_vidorID.json").write_text(
        json.dumps({"10": "0001/10", "20": "0001/20", "30": "0002/30"}),
        encoding="utf-8",
    )


def test_selection_excludes_descriptive_long_and_duplicate_question(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    source = NExTQASource(
        tmp_path,
        require_official_counts=False,
        require_media=False,
    )
    candidates = source.candidates()
    assert [candidate.annotation.question for candidate in candidates] == [
        "what happened after",
        "how did it move",
        "what happened before",
        "why did it stop",
        "what next",
    ]
    assert [candidate.ordinal for candidate in candidates] == list(range(5))
    assert candidates[0].sample_id == (
        f"{TASK_ID}_{TASK_NAME}_000000000"
    )
    assert candidates[3].source_sample_id.endswith("qid-2/line-2")
    assert candidates[4].source_sample_id.endswith("qid-2/line-3")
    report = source.inventory_report()
    assert report["descriptive_excluded_rows"] == 1
    assert report["answer_too_long_excluded_rows"] == 1
    assert report["duplicate_question_groups"] == 1
    assert report["duplicate_question_excluded_rows"] == 2
    assert report["candidate_count"] == 5


def test_prompt_substitution_is_exact_and_answer_free() -> None:
    question = "why did the person move"
    prompt = prompt_for_question(question)
    assert prompt == PROMPT_TEMPLATE.replace("{question}", question)
    assert "the official answer" not in prompt
    assert not prompt.endswith("\n")


def test_source_screening_excludes_whole_video_before_ordinals(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    screening = SourceScreening(
        generation_commit="a" * 40,
        raw_inventory_sha256="b" * 64,
        screening_config_sha256="c" * 64,
        screening_sha256="d" * 64,
        records_by_video_id={
            video_id: {
                "video_id": video_id,
                "logical_member": member,
                "decision": decision,
            }
            for video_id, member, decision in (
                ("10", "NExTVideo/0001/10.mp4", "EXCLUDE"),
                ("20", "NExTVideo/0001/20.mp4", "ELIGIBLE_NO_DETECTED_TEXT"),
                ("30", "NExTVideo/0002/30.mp4", "ELIGIBLE_NO_DETECTED_TEXT"),
            )
        },
    )
    source = NExTQASource(
        tmp_path,
        require_official_counts=False,
        require_media=False,
        source_screening=screening,
    )
    candidates = source.candidates()
    assert [candidate.video_id for candidate in candidates] == ["30", "30"]
    assert [candidate.ordinal for candidate in candidates] == [0, 1]
    report = source.inventory_report()
    assert report["source_text_excluded_rows"] == 4
    assert report["post_source_screening_rows"] == 2
    assert report["source_text_screening"]["screening_sha256"] == "d" * 64


def test_single_character_text_requires_persistent_corner_watermark() -> None:
    def detection(frame: int, timestamp: float, box: list[float]) -> dict[str, object]:
        return {
            "frame_index": frame,
            "timestamp_seconds": timestamp,
            "text_sha256": "e" * 64,
            "alnum_length": 1,
            "score": 0.99,
            "box_xyxy_normalized": box,
        }

    corner = [
        detection(0, 0.0, [0.01, 0.01, 0.05, 0.06]),
        detection(15, 0.5, [0.012, 0.011, 0.052, 0.061]),
        detection(30, 1.0, [0.011, 0.012, 0.051, 0.062]),
    ]
    assert single_character_corner_watermark_persists(corner)
    physical_scene_mark = [
        detection(0, 0.0, [0.10, 0.18, 0.18, 0.30]),
        detection(15, 0.5, [0.11, 0.18, 0.19, 0.30]),
        detection(30, 1.0, [0.12, 0.18, 0.20, 0.30]),
    ]
    assert not single_character_corner_watermark_persists(physical_scene_mark)


def test_source_screening_checkpoint_is_sealed_and_prefix_bound(
    tmp_path: Path,
) -> None:
    video_records = [
        {
            "logical_member": f"NExTVideo/0001/{index}.mp4",
            "sha256": f"{index + 1:064x}",
            "backend": "task311_supplement_object",
        }
        for index in range(5)
    ]
    expected = {
        record["logical_member"]: {"video_id": str(index)}
        for index, record in enumerate(video_records)
    }
    records = [
        {
            "logical_member": raw_record["logical_member"],
            "video_id": str(index),
            "raw_sha256": raw_record["sha256"],
            "raw_backend": raw_record["backend"],
            "reason_codes": ["SOURCE_MEDIA_DECODE_FAILURE"],
            "error_class": "ValueError",
            "decision": "EXCLUDE",
        }
        for index, raw_record in enumerate(video_records)
    ]
    checkpoint = screen_source_text.seal_screening_checkpoint(
        generation_commit="a" * 40,
        raw_inventory_sha256="b" * 64,
        screening_config_sha256="c" * 64,
        total_video_count=5,
        records=records,
    )
    path = tmp_path / "screening-checkpoint.json"
    screen_source_text.write_json_atomic(path, checkpoint)

    assert screen_source_text.load_screening_checkpoint(
        path,
        generation_commit="a" * 40,
        raw_inventory_sha256="b" * 64,
        screening_config_sha256="c" * 64,
        video_records=video_records,
        expected_by_member=expected,
    ) == {record["logical_member"]: record for record in records}

    checkpoint["records"][0]["video_id"] = "changed"
    screen_source_text.write_json_atomic(path, checkpoint)
    with pytest.raises(ValueError, match="digest differs"):
        screen_source_text.load_screening_checkpoint(
            path,
            generation_commit="a" * 40,
            raw_inventory_sha256="b" * 64,
            screening_config_sha256="c" * 64,
            video_records=video_records,
            expected_by_member=expected,
        )


def test_frame_selection_and_normalization_are_deterministic() -> None:
    facts = SourceMediaFacts(
        width=4,
        height=8,
        fps_fraction="30/1",
        fps=30.0,
        num_frames=7,
    )
    assert output_frame_count(facts) == 4
    assert selected_source_indices(7, 4) == (0, 1, 3, 5)
    portrait = np.full((8, 4, 3), 73, dtype=np.uint8)
    normalized = normalize_frame(portrait)
    assert normalized.shape == (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)
    assert normalized.dtype == np.uint8
    assert np.all(normalized[:, : OUTPUT_WIDTH // 4] == 0)
    assert np.any(normalized[:, OUTPUT_WIDTH // 2] == 73)


def test_full_group_receipt_is_canonical_and_tamper_evident(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    candidates = NExTQASource(
        tmp_path,
        require_official_counts=False,
        require_media=False,
    ).candidates()
    groups = group_candidates(candidates)
    assert [[item.video_id for item in group] for group in groups] == [
        ["10", "10", "10"],
        ["30", "30"],
    ]
    group = groups[0]
    receipt = seal_receipt(
        {
            "schema": FULL_RECEIPT_SCHEMA,
            "status": "PASS",
            "execution_id": "f" * 64,
            "pipeline_commit": "e" * 40,
            "split": group[0].split,
            "video_id": group[0].video_id,
            "sample_ids": [candidate.sample_id for candidate in group],
            "sample_count": len(group),
            "object_count": len(group) * 4,
            "objects": [{} for _ in range(len(group) * 4)],
        }
    )
    assert validate_receipt(
        receipt,
        execution_id="f" * 64,
        commit="e" * 40,
        group=group,
    ) == receipt
    receipt["video_id"] = "changed"
    with pytest.raises(ValueError, match="receipt differs"):
        validate_receipt(
            receipt,
            execution_id="f" * 64,
            commit="e" * 40,
            group=group,
        )


def test_answer_banner_changes_only_frozen_rectangle() -> None:
    frame = np.full((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), 113, dtype=np.uint8)
    target = draw_answer_banner(frame, "pick up the ball")
    mask = banner_mask()
    assert np.array_equal(target[~mask], frame[~mask])
    assert np.any(target[mask] != frame[mask])
    assert np.all(target[BANNER_TOP, 0] == 0)
    assert answer_text_box("respond to the bespectacled man s question")[2] < 600


def test_encoder_quality_is_frozen_by_media_role() -> None:
    assert encoder_crf_for_role("input") == INPUT_ENCODER_CRF == 18
    assert encoder_crf_for_role("target") == TARGET_ENCODER_CRF == 16
    assert TARGET_ENCODER_CRF < INPUT_ENCODER_CRF
    with pytest.raises(ValueError, match="Unsupported encoder role"):
        encoder_crf_for_role("unknown")  # type: ignore[arg-type]


def test_targets_are_rendered_from_decoded_model_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    decoded_frames = [
        np.full((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), value, dtype=np.uint8)
        for value in (37, 91)
    ]
    encoded: dict[str, list[np.ndarray]] = {}

    class FakeDecoder:
        def __init__(
            self,
            ffmpeg: str,
            source: Path,
            facts: SourceMediaFacts,
        ) -> None:
            assert ffmpeg == "frozen-ffmpeg"
            assert source == tmp_path / "input_video.mp4"
            assert facts.num_frames == len(decoded_frames)

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(decoded_frames)

    class FakeEncoder:
        def __init__(
            self,
            ffmpeg: str,
            destination: Path,
            *,
            role: str,
        ) -> None:
            assert ffmpeg == "frozen-ffmpeg"
            assert role == "target"
            self.destination = destination
            encoded[destination.name] = []

        def write(self, frame: np.ndarray) -> None:
            encoded[self.destination.name].append(frame.copy())

        def finish(self) -> None:
            return None

        def terminate(self) -> None:
            return None

    monkeypatch.setattr(render, "NativeFrameDecoder", FakeDecoder)
    monkeypatch.setattr(render, "RawVideoEncoder", FakeEncoder)
    facts = SourceMediaFacts(
        width=OUTPUT_WIDTH,
        height=OUTPUT_HEIGHT,
        fps_fraction="15/1",
        fps=15.0,
        num_frames=len(decoded_frames),
    )
    targets = {
        "sample-a": ("fell down", tmp_path / "a.mp4"),
        "sample-b": ("walked away", tmp_path / "b.mp4"),
    }

    assert render.encode_targets_from_model_input(
        "frozen-ffmpeg",
        tmp_path / "input_video.mp4",
        facts,
        targets,
    ) == len(decoded_frames)
    for answer, destination in targets.values():
        assert len(encoded[destination.name]) == len(decoded_frames)
        for source_frame, target_frame in zip(
            decoded_frames, encoded[destination.name], strict=True
        ):
            expected = draw_answer_banner(source_frame, answer)
            assert np.array_equal(target_frame, expected)
            assert np.array_equal(target_frame[:BANNER_TOP], source_frame[:BANNER_TOP])


def test_embedded_metadata_core_matches_repository_contract() -> None:
    task_root = Path(__file__).resolve().parents[1]
    repository_root = task_root.parents[2]
    for name in ("__init__.py", "base.py"):
        assert (task_root / "core" / name).read_bytes() == (
            repository_root / "reference" / "metadata_contract" / "core" / name
        ).read_bytes()


def test_exact_version_s3_range_reader_supports_zip_member_access() -> None:
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("video/0001/10.mp4", b"deterministic-video-bytes")
    payload = archive_buffer.getvalue()

    class FakeBody(io.BytesIO):
        pass

    class FakeS3:
        def get_object(self, **kwargs: object) -> dict[str, FakeBody]:
            assert kwargs["Bucket"] == "bucket"
            assert kwargs["Key"] == "archive.zip"
            assert kwargs["VersionId"] == "version-1"
            start_text, end_text = str(kwargs["Range"]).removeprefix("bytes=").split("-")
            start, end = int(start_text), int(end_text)
            return {"Body": FakeBody(payload[start : end + 1])}

    reader = S3RangeReader(
        FakeS3(),
        bucket="bucket",
        key="archive.zip",
        version_id="version-1",
        size=len(payload),
    )
    with zipfile.ZipFile(reader) as archive:
        assert archive.read("video/0001/10.mp4") == b"deterministic-video-bytes"
