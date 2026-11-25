from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import pipeline as pipeline_module  # noqa: E402
from src.pipeline.config import prompt_for  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    _encode,
    _load_deformation_census,
    _selected_source_candidate_ordinals,
    _target_deformation_metrics,
)


def _write_frames(root: Path, *, dynamic: bool) -> Path:
    root.mkdir()
    for index in range(20):
        frame = np.full((96, 128, 3), 75, dtype=np.uint8)
        if dynamic and index >= 4:
            cv2.circle(frame, (64, 48), 18, (220, 20, 20), -1)
        assert cv2.imwrite(str(root / f"frame{index:04d}.jpg"), frame)
    return root


def test_plain_encoder_is_deterministic_and_adds_no_overlay(tmp_path: Path) -> None:
    frames = _write_frames(tmp_path / "frames", dynamic=True)
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    _encode(frames / "frame%04d.jpg", first, 20)
    _encode(frames / "frame%04d.jpg", second, 20)
    assert first.read_bytes() == second.read_bytes()

    capture = cv2.VideoCapture(str(first))
    observed = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        observed += 1
    capture.release()
    assert observed == 20


def test_response_strength_rejects_static_target(tmp_path: Path) -> None:
    static_frames = _write_frames(tmp_path / "static", dynamic=False)
    static_video = tmp_path / "static.mp4"
    _encode(static_frames / "frame%04d.jpg", static_video, 20)
    static_metrics = _target_deformation_metrics(static_video, 20)
    assert static_metrics["response_strength"] == "weak-or-static"
    assert static_metrics["maximum_mean_absdiff"] == 0.0
    assert static_metrics["frames_mean_absdiff_gt_1"] == 0

    dynamic_frames = _write_frames(tmp_path / "dynamic", dynamic=True)
    dynamic_video = tmp_path / "dynamic.mp4"
    _encode(dynamic_frames / "frame%04d.jpg", dynamic_video, 20)
    dynamic_metrics = _target_deformation_metrics(dynamic_video, 20)
    assert dynamic_metrics["response_strength"] == "strong"
    assert dynamic_metrics["maximum_mean_absdiff"] >= 2.0
    assert dynamic_metrics["frames_mean_absdiff_gt_1"] >= 12


def test_target_decode_retries_one_transient_short_read(monkeypatch) -> None:
    frame_bytes = 180 * 144
    complete = b"\0" * frame_bytes + b"\x05" * frame_bytes * 19
    responses = [complete[:-frame_bytes], complete]

    def flaky_decode(*_args, **_kwargs):
        return responses.pop(0)

    monkeypatch.setattr(pipeline_module.subprocess, "check_output", flaky_decode)
    metrics = _target_deformation_metrics(Path("transient-short-read.mp4"), 20)
    assert metrics["maximum_mean_absdiff"] == 5.0
    assert responses == []


def test_target_decode_fails_after_two_short_reads(monkeypatch) -> None:
    frame_bytes = 180 * 144
    short = b"\0" * frame_bytes * 19
    monkeypatch.setattr(
        pipeline_module.subprocess, "check_output", lambda *_args, **_kwargs: short
    )
    try:
        _target_deformation_metrics(Path("repeated-short-read.mp4"), 20)
    except ValueError as error:
        assert "after 2 attempts" in str(error)
        assert "observed_frames=[19, 19]" in str(error)
    else:
        raise AssertionError("repeated short Target decode did not fail closed")


def test_prompt_remains_task_wide_and_has_no_invented_labels() -> None:
    assert prompt_for() == (
        "Generate a GelSight tactile video that matches the input video in duration "
        "and remains synchronized throughout the interaction."
    )


def test_num_samples_scans_until_accepted_output_limit() -> None:
    assert _selected_source_candidate_ordinals(12_500, 0, None) == []
    selected = _selected_source_candidate_ordinals(12_500, 8, None)
    assert selected[0] == 0
    assert selected[-1] == 12_499
    assert len(selected) == 12_500
    assert _selected_source_candidate_ordinals(12_500, None, [11, 10]) == [10, 11]


def test_sealed_deformation_census_is_ordered_and_digest_bound(
    tmp_path: Path, monkeypatch
) -> None:
    rows = [
        {"source_candidate_ordinal": 0, "status": "accepted"},
        {
            "source_candidate_ordinal": 1,
            "status": "excluded",
            "reason": "static",
            "target_deformation": {"response_strength": "weak-or-static"},
        },
    ]
    payload = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    census = tmp_path / "deformation.jsonl"
    census.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(pipeline_module, "EXPECTED_SAMPLE_COUNT", 2)
    monkeypatch.setattr(
        pipeline_module,
        "TARGET_DEFORMATION_CENSUS_SHA256",
        hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    )
    assert _load_deformation_census(census) == rows
