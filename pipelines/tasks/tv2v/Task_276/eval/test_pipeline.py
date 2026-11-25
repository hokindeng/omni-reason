from __future__ import annotations

import sys
import json
import hashlib
import io
import subprocess
import csv
import types
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit
import shutil
import importlib.util

import pytest


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline import config  # noqa: E402
from pipeline.pipeline import generate, metadata_for, optional_for, prompt_for, sample_id  # noqa: E402
from pipeline.source import SourceContractError, load_manifest  # noqa: E402
from pipeline.media import MediaContractError, MediaProbe, validate_triplet  # noqa: E402


def test_frozen_task_and_source_contract():
    assert config.TASK == {
        "id": "Task_276",
        "name": "video_scene_text_replacement",
        "modality": "v2v",
    }
    assert config.HF_REVISION == "995c6989ffb0d3779d7089c5064d4d792df47ff1"
    assert config.SPLIT == "train"
    assert config.VITEX_EXPECTED_RECORDS == 230
    assert config.VTE_EXPECTED_RECORDS == 100
    assert config.EXPECTED_RECORDS == 330
    assert (config.WIDTH, config.HEIGHT, config.FPS, config.FRAMES) == (
        1280,
        720,
        24,
        120,
    )


def test_unified_manifest_preserves_vitex_ids_and_appends_all_vte_rows():
    from pipeline.unified_source import compose_unified_records

    vitex = [
        {"source_kind": "vitex", "source_id": f"vitex-{index:03d}"}
        for index in range(230)
    ]
    vte = [
        {"source_kind": "vte-bench", "source_id": str(index)}
        for index in range(100, 0, -1)
    ]

    rows = compose_unified_records(vitex, vte)

    assert len(rows) == 330
    assert [row["ordinal"] for row in rows] == list(range(1, 331))
    assert {row["source_kind"] for row in rows[:230]} == {"vitex"}
    assert {row["source_kind"] for row in rows[230:]} == {"vte-bench"}
    assert rows[229]["ordinal"] == 230
    assert rows[230]["ordinal"] == 231


def _unified_fixture_records():
    vitex = [
        {"source_kind": "vitex", "source_id": f"vitex-{index:03d}"}
        for index in range(config.VITEX_EXPECTED_RECORDS)
    ]
    vte = [
        {"source_kind": "vte-bench", "source_id": str(index)}
        for index in range(config.VTE_EXPECTED_RECORDS)
    ]
    return vitex, vte


def test_unified_manifest_rejects_wrong_source_counts():
    from pipeline.unified_source import compose_unified_records

    vitex, vte = _unified_fixture_records()
    with pytest.raises(ValueError, match="230 ViTeX"):
        compose_unified_records(vitex[:-1], vte)
    with pytest.raises(ValueError, match="100 VTE-Bench"):
        compose_unified_records(vitex, vte[:-1])


def test_unified_manifest_rejects_duplicate_and_non_ascii_vte_identities():
    from pipeline.unified_source import compose_unified_records

    vitex, vte = _unified_fixture_records()
    vte[-1] = dict(vte[0])
    with pytest.raises(ValueError, match="duplicate source identity"):
        compose_unified_records(vitex, vte)

    _, vte = _unified_fixture_records()
    vte[-1]["source_id"] = "１２"
    with pytest.raises(ValueError, match="ASCII digits"):
        compose_unified_records(vitex, vte)


def test_unified_manifest_does_not_mutate_inputs_or_alias_output_records():
    from pipeline.unified_source import compose_unified_records

    vitex, vte = _unified_fixture_records()
    rows = compose_unified_records(vitex, vte)
    rows[0]["source_id"] = "changed-output"
    vitex[1]["source_id"] = "changed-input"

    assert vitex[0]["source_id"] == "vitex-000"
    assert rows[1]["source_id"] == "vitex-001"


def test_vte_bench_demo_contract_is_pinned():
    assert config.VTE_DATASET_ID == "MewtwoX23/VTE-Bench"
    assert config.VTE_REVISION == "d4e4042b9de7b6861de2f3205e4dafe381deb21d"
    assert config.VTE_SUBSET == "Synth"
    assert config.VTE_DEMO_COUNT == 3
    assert config.VTE_MIN_FRAMES == 10
    assert config.VTE_TARGET_PROVENANCE == "upstream-published-paired-video"
    assert config.VTE_LICENSE == "Apache-2.0"


VTE_COLUMNS = (
    "video",
    "prompt",
    "vace_video",
    "vace_video_mask",
    "vace_reference_image",
    "vace_style_image",
    "gt_text",
    "src_text",
)


def _vte_row(identifier: str, source_text: str, target_text: str) -> dict[str, str]:
    return {
        "video": f"Synth/{identifier}/tgt.mp4",
        "prompt": f"Replace {source_text} with {target_text}.",
        "vace_video": f"Synth/{identifier}/src.mp4",
        "vace_video_mask": f"Synth/{identifier}/mask.mp4",
        "vace_reference_image": f"Synth/{identifier}/tgt_content.png",
        "vace_style_image": f"Synth/{identifier}/src_style.png",
        "gt_text": target_text,
        "src_text": source_text,
    }


def _write_vte_csv(path: Path, rows: list[dict[str, str]], columns=VTE_COLUMNS) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _vte_module():
    from pipeline import vte_bench

    return vte_bench


def test_vte_csv_maps_vace_src_to_input_and_video_tgt_to_target_in_numeric_id_order(tmp_path):
    path = tmp_path / "vte.csv"
    _write_vte_csv(
        path,
        [
            _vte_row("00010", "A", "long enough target text"),
            _vte_row("00002", "Cafe\u0301", "B"),
        ],
    )
    records = _vte_module().load_vte_csv(path)
    assert [record.source_id for record in records] == ["00002", "00010"]
    assert records[0].source_text == "Café"
    assert records[0].input_path == "Synth/00002/src.mp4"
    assert records[0].target_path == "Synth/00002/tgt.mp4"
    assert records[0].mask_path == "Synth/00002/mask.mp4"
    assert records[0].reference_image_path == "Synth/00002/tgt_content.png"
    assert records[0].style_image_path == "Synth/00002/src_style.png"
    with pytest.raises(AttributeError):
        records[0].source_id = "changed"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.update(video="/tmp/1.mp4"), "relative"),
        (lambda row: row.update(video="Synth/../1.mp4"), "parent traversal"),
        (lambda row: row.update(video="Other/1.mp4"), "Synth/"),
        (lambda row: row.update(video="Synth/00001/tgt.png"), "target path"),
        (lambda row: row.update(vace_video="Synth/00002/src.mp4"), "input path"),
        (lambda row: row.update(vace_video_mask="Synth/00001/src.mp4"), "mask path"),
        (lambda row: row.update(vace_reference_image="Synth/00001/tgt-content.png"), "reference path"),
        (lambda row: row.update(vace_style_image="Synth/00001/src.png"), "style path"),
        (lambda row: row.update(video="Synth/00001/nested/tgt.mp4"), "target path"),
        (lambda row: row.update(video="Synth/./00001/tgt.mp4"), "target path"),
        (lambda row: row.update(src_text=""), "src_text"),
        (lambda row: row.update(gt_text="\x01bad"), "control character"),
    ],
)
def test_vte_csv_rejects_invalid_upstream_rows(tmp_path, mutate, message):
    row = _vte_row("00001", "source", "target")
    mutate(row)
    path = tmp_path / "invalid.csv"
    _write_vte_csv(path, [row])
    with pytest.raises(_vte_module().VTEContractError, match=message):
        _vte_module().load_vte_csv(path)


def test_vte_csv_requires_the_exact_upstream_column_sequence(tmp_path):
    row = _vte_row("00001", "source", "target")
    row.pop("prompt")
    path = tmp_path / "invalid-columns.csv"
    _write_vte_csv(path, [row], columns=tuple(column for column in VTE_COLUMNS if column != "prompt"))
    with pytest.raises(_vte_module().VTEContractError, match="exactly"):
        _vte_module().load_vte_csv(path)


def test_vte_csv_wraps_invalid_utf8_and_csv_field_limit_at_the_source_boundary(tmp_path):
    invalid_utf8 = tmp_path / "invalid-utf8.csv"
    invalid_utf8.write_bytes(b"video,prompt\xff\n")
    with pytest.raises(_vte_module().VTEContractError, match="unable to read upstream CSV"):
        _vte_module().load_vte_csv(invalid_utf8)

    oversized = tmp_path / "oversized.csv"
    _write_vte_csv(oversized, [_vte_row("00001", "source", "x" * 200)])
    previous_limit = csv.field_size_limit(64)
    try:
        with pytest.raises(_vte_module().VTEContractError, match="unable to read upstream CSV"):
            _vte_module().load_vte_csv(oversized)
    finally:
        csv.field_size_limit(previous_limit)


def test_vte_csv_rejects_duplicate_and_nfc_equal_text_pair(tmp_path):
    path = tmp_path / "invalid.csv"
    _write_vte_csv(path, [_vte_row("00001", "a", "b"), _vte_row("00001", "c", "d")])
    with pytest.raises(_vte_module().VTEContractError, match="duplicate source_id"):
        _vte_module().load_vte_csv(path)
    _write_vte_csv(path, [_vte_row("00001", "Cafe\u0301", "Café")])
    with pytest.raises(_vte_module().VTEContractError, match="source and target text"):
        _vte_module().load_vte_csv(path)


@pytest.mark.parametrize("identifier", ["", "1a", "１２", "١"])
def test_vte_csv_rejects_every_non_ascii_numeric_source_id_as_contract_error(tmp_path, identifier):
    path = tmp_path / "invalid-id.csv"
    _write_vte_csv(path, [_vte_row(identifier, "source", "target")])
    with pytest.raises(_vte_module().VTEContractError, match="source_id|input path"):
        _vte_module().load_vte_csv(path)


def test_vte_shortlist_uses_one_lowest_digest_per_text_stratum_and_is_shuffle_invariant(tmp_path):
    rows = [
        _vte_row("00001", "s1", "short"),
        _vte_row("00002", "s2x", "tiny"),
        _vte_row("00003", "s3", "medium text"),
        _vte_row("00004", "s4xxxxxxxx", "another medium"),
        _vte_row("00005", "s5", "this target text is deliberately long"),
        _vte_row("00006", "s6xxxxxxx", "a different long target text is here"),
    ]
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    _write_vte_csv(first, rows)
    _write_vte_csv(second, list(reversed(rows)))
    vte = _vte_module()
    selected = vte.select_demo_records(vte.load_vte_csv(first))
    shuffled = vte.select_demo_records(vte.load_vte_csv(second))
    assert [(record.source_id, stratum) for record, stratum in selected] == [
        (record.source_id, stratum) for record, stratum in shuffled
    ]
    assert [stratum for _, stratum in selected] == ["short", "medium", "long"]
    assert [record.source_id for record, _ in selected] == ["00002", "00004", "00006"]
    assert vte.selection_digest(selected) == "b8e4c1857d60418ebcd7a176119d1571a00a00eca8c6a07219af6175d201a5ee"
    assert len({record.source_id for record, _ in selected}) == 3


def test_vte_demo_count_is_bound_to_the_number_of_selector_strata():
    vte = _vte_module()
    assert config.VTE_DEMO_COUNT == len(vte._STRATA)


def test_vte_shortlist_fails_explicitly_when_a_stratum_is_short(tmp_path):
    path = tmp_path / "short.csv"
    _write_vte_csv(path, [_vte_row("00001", "s", "short")])
    vte = _vte_module()
    with pytest.raises(vte.VTEContractError, match="insufficient .*medium"):
        vte.select_demo_records(vte.load_vte_csv(path))


def _require_media_tools() -> None:
    """Keep the end-to-end fixture contract visible on machines without FFmpeg."""
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.fail("BLOCKED: ffmpeg and ffprobe are required for media fixture validation")


def _make_video(path: Path, *, size="64x48", rate="10", duration="1", color="black") -> None:
    _require_media_tools()
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
            f"color=c={color}:s={size}:r={rate}:d={duration}",
            "-an", "-c:v", "mpeg4", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def _make_nonempty_mask(path: Path, *, size="64x48", rate="10", duration="1") -> None:
    _make_video(path, size=size, rate=rate, duration=duration, color="white")


def test_validate_aligned_pair_rejects_text_before_touching_media(tmp_path):
    from pipeline.media import Quality, TEXT_PAIR_INVALID, validate_aligned_pair

    missing = tmp_path / "missing.mp4"
    decision = validate_aligned_pair(missing, missing, missing, "same", "same")
    assert decision.result is Quality.FAIL
    assert decision.reason_codes == (TEXT_PAIR_INVALID,)
    assert decision.input_sha256 is None


def _aligned_facts(**changes):
    from pipeline.media import MediaFacts

    timeline = tuple(Fraction(index, 10) for index in range(10))
    baseline = dict(
        width=64, height=48, fps=Fraction(10, 1), num_frames=10,
        duration=Fraction(1, 1), time_base=Fraction(1, 1000),
        start_time=Fraction(0, 1), pts_count=10,
        pts_sha256=_timeline_sha256(timeline),
        codec_type="video", has_audio=False,
    )
    return MediaFacts(**(baseline | changes))


def _timeline_sha256(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        fraction = Fraction(value)
        digest.update(f"{fraction.numerator}/{fraction.denominator}\n".encode("ascii"))
    return digest.hexdigest()


def _ffprobe_payload(
    *,
    start_time="0.000000",
    frame_count="10",
    rate="10/1",
    time_base="1/1000",
    stream_duration="1.000000",
    format_duration="1.000000",
) -> str:
    return json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 64,
                    "height": 48,
                    "avg_frame_rate": rate,
                    "r_frame_rate": rate,
                    "nb_read_frames": frame_count,
                    "duration": stream_duration,
                    "time_base": time_base,
                    "start_time": start_time,
                }
            ],
            "format": {"duration": format_duration},
        }
    )


def _install_fake_ffprobe(
    monkeypatch,
    pts_output: str,
    *,
    start_time: str = "0.000000",
    frame_count: str = "10",
    rate: str = "10/1",
    time_base: str = "1/1000",
    stream_duration: str = "1.000000",
    format_duration: str = "1.000000",
    timeline_returncode: int = 0,
    timeline_error: BaseException | None = None,
    metadata_payload: str | None = None,
):
    calls = []

    def fake_run(command, **kwargs):
        is_timeline = "frame=best_effort_timestamp_time" in command
        calls.append((tuple(command), dict(kwargs), is_timeline))
        if not is_timeline:
            payload = metadata_payload or _ffprobe_payload(
                start_time=start_time,
                frame_count=frame_count,
                rate=rate,
                time_base=time_base,
                stream_duration=stream_duration,
                format_duration=format_duration,
            )
            if kwargs.get("stdout") not in (None, subprocess.PIPE):
                kwargs["stdout"].write(payload.encode("utf-8"))
                kwargs["stdout"].flush()
                return subprocess.CompletedProcess(command, 0)
            return subprocess.CompletedProcess(
                command,
                0,
                payload,
                "",
            )
        if timeline_error is not None:
            raise timeline_error
        assert kwargs.get("capture_output") is not True
        assert kwargs.get("stdout") not in (None, subprocess.PIPE)
        assert kwargs.get("stderr") not in (None, subprocess.PIPE)
        assert all(hasattr(kwargs[name], "read") and hasattr(kwargs[name], "seek") for name in ("stdout", "stderr"))
        kwargs["stdout"].write(pts_output.encode("ascii"))
        kwargs["stdout"].flush()
        return subprocess.CompletedProcess(command, timeline_returncode)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_media_facts_timeline_fields_are_canonical_and_validated():
    facts = _aligned_facts()
    assert facts.record() == {
        "width": 64,
        "height": 48,
        "fps": "10",
        "num_frames": 10,
        "duration": "1",
        "time_base": "1/1000",
        "start_time": "0",
        "pts_count": 10,
        "pts_sha256": _timeline_sha256(Fraction(index, 10) for index in range(10)),
        "codec_type": "video",
        "has_audio": False,
    }
    invalid = (
        ("start_time", 0),
        ("start_time", Fraction(-1, 1000)),
        ("pts_count", True),
        ("pts_count", 0),
        ("pts_sha256", "A" * 64),
        ("pts_sha256", "a" * 63),
    )
    for field, value in invalid:
        with pytest.raises(ValueError):
            replace(facts, **{field: value})


def test_probe_media_facts_uses_bounded_second_process_and_hashes_normalized_pts(tmp_path, monkeypatch):
    from pipeline.media import probe_media_facts

    pts = "0.000000\n0.101000\n0.200000\n0.301000\n0.400000\n0.501000\n0.600000\n0.701000\n0.800000\n0.901000\n"
    calls = _install_fake_ffprobe(monkeypatch, pts)
    facts = probe_media_facts(tmp_path / "fixture.mp4")
    assert len(calls) == 2
    metadata_command, metadata_kwargs, is_timeline = calls[0]
    assert not is_timeline
    assert "-show_entries" in metadata_command
    entries = metadata_command[metadata_command.index("-show_entries") + 1]
    assert entries == (
        "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames,"
        "duration,time_base,start_time:format=duration"
    )
    assert "-show_streams" not in metadata_command
    assert "-show_format" not in metadata_command
    assert metadata_kwargs.get("capture_output") is not True
    assert all(
        hasattr(metadata_kwargs[name], "read") and hasattr(metadata_kwargs[name], "seek")
        for name in ("stdout", "stderr")
    )
    command, kwargs, is_timeline = calls[1]
    assert is_timeline
    assert command == (
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0",
        str(tmp_path / "fixture.mp4"),
    )
    assert kwargs["check"] is False
    assert kwargs["timeout"] > 0
    assert facts.start_time == Fraction(0, 1)
    assert facts.pts_count == 10
    assert facts.pts_sha256 == _timeline_sha256(
        Fraction(value) for value in (
            "0.000000", "0.101000", "0.200000", "0.301000", "0.400000",
            "0.501000", "0.600000", "0.701000", "0.800000", "0.901000",
        )
    )


def test_probe_media_facts_accepts_ffprobe_decimal_quantization_for_fine_time_base(tmp_path, monkeypatch):
    from pipeline.media import probe_media_facts

    pts = "\n".join(
        ("0.000000", "0.041667", "0.083333", "0.125000", "0.166667",
         "0.208333", "0.250000", "0.291667", "0.333333", "0.375000")
    ) + "\n"
    _install_fake_ffprobe(monkeypatch, pts, rate="24/1", time_base="1/10000000")
    facts = probe_media_facts(tmp_path / "fixture.mp4")
    assert facts.fps == 24
    assert facts.time_base == Fraction(1, 10_000_000)
    assert facts.pts_count == 10


def test_probe_media_facts_uses_video_stream_duration_when_container_duration_differs(tmp_path, monkeypatch):
    from pipeline.media import probe_media_facts

    pts = "\n".join(f"{index / 10:.6f}" for index in range(10)) + "\n"
    _install_fake_ffprobe(monkeypatch, pts, stream_duration="1.000000", format_duration="1.100000")
    assert probe_media_facts(tmp_path / "fixture.mp4").duration == 1


def test_probe_media_facts_falls_back_to_container_duration_when_video_duration_is_missing(tmp_path, monkeypatch):
    from pipeline.media import probe_media_facts

    pts = "\n".join(f"{index / 10:.6f}" for index in range(10)) + "\n"
    _install_fake_ffprobe(monkeypatch, pts, stream_duration="N/A", format_duration="1.000000")
    assert probe_media_facts(tmp_path / "fixture.mp4").duration == 1


@pytest.mark.parametrize("video_count", [0, 2])
def test_probe_media_facts_treats_valid_but_wrong_video_stream_count_as_candidate_failure(
    tmp_path, monkeypatch, video_count
):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    stream = json.loads(_ffprobe_payload())["streams"][0]
    payload = json.dumps({"streams": [stream] * video_count, "format": {"duration": "1.000000"}})
    _install_fake_ffprobe(monkeypatch, "", metadata_payload=payload)
    with pytest.raises(MediaContractError, match="exactly one video stream") as caught:
        probe_media_facts(tmp_path / "fixture.mp4")
    assert not isinstance(caught.value, MediaEnvironmentError)


@pytest.mark.parametrize(
    "payload",
    [
        "not-json",
        json.dumps({"streams": "not-a-list", "format": {}}),
        json.dumps({"streams": [None], "format": {}}),
        json.dumps({"streams": [{"codec_type": None}], "format": {}}),
        json.dumps({"streams": [], "format": []}),
    ],
)
def test_probe_media_facts_treats_malformed_metadata_schema_as_blocked(tmp_path, monkeypatch, payload):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    _install_fake_ffprobe(monkeypatch, "", metadata_payload=payload)
    with pytest.raises(MediaEnvironmentError):
        probe_media_facts(tmp_path / "fixture.mp4")


@pytest.mark.parametrize(
    ("field", "value"),
    [("avg_frame_rate", 10.0), ("width", []), ("duration", 1.0)],
)
def test_probe_media_facts_treats_malformed_video_leaf_types_as_blocked(
    tmp_path, monkeypatch, field, value
):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    payload = json.loads(_ffprobe_payload())
    payload["streams"][0][field] = value
    pts = "\n".join(f"{index / 10:.6f}" for index in range(10)) + "\n"
    _install_fake_ffprobe(monkeypatch, pts, metadata_payload=json.dumps(payload))
    with pytest.raises(MediaEnvironmentError):
        probe_media_facts(tmp_path / "fixture.mp4")


def test_probe_media_facts_treats_malformed_format_duration_type_as_blocked(tmp_path, monkeypatch):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    payload = json.loads(_ffprobe_payload())
    payload["format"]["duration"] = 1.0
    pts = "\n".join(f"{index / 10:.6f}" for index in range(10)) + "\n"
    _install_fake_ffprobe(monkeypatch, pts, metadata_payload=json.dumps(payload))
    with pytest.raises(MediaEnvironmentError):
        probe_media_facts(tmp_path / "fixture.mp4")


@pytest.mark.parametrize("missing_pts", ["N/A\n", "\n", ",\n"])
def test_probe_media_facts_treats_missing_pts_as_candidate_failure(tmp_path, monkeypatch, missing_pts):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    _install_fake_ffprobe(monkeypatch, missing_pts)
    with pytest.raises(MediaContractError, match="PTS.*missing") as caught:
        probe_media_facts(tmp_path / "fixture.mp4")
    assert not isinstance(caught.value, MediaEnvironmentError)


def test_probe_media_facts_bounds_initial_json_output(tmp_path, monkeypatch):
    from pipeline.media import MAX_PROBE_JSON_BYTES, MediaEnvironmentError, probe_media_facts

    def fake_run(command, **kwargs):
        assert kwargs.get("capture_output") is not True
        assert all(hasattr(kwargs[name], "write") for name in ("stdout", "stderr"))
        kwargs["stdout"].write(b"{" + b"x" * MAX_PROBE_JSON_BYTES + b"}")
        kwargs["stdout"].flush()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(MediaEnvironmentError, match="too large"):
        probe_media_facts(tmp_path / "fixture.mp4")


def test_probe_media_facts_bounds_initial_stderr_output(tmp_path, monkeypatch):
    from pipeline.media import MAX_PROBE_STDERR_BYTES, MediaEnvironmentError, probe_media_facts

    def fake_run(command, **kwargs):
        kwargs["stdout"].write(_ffprobe_payload().encode("utf-8"))
        kwargs["stderr"].write(b"x" * (MAX_PROBE_STDERR_BYTES + 1))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(MediaEnvironmentError, match="stderr is too large"):
        probe_media_facts(tmp_path / "fixture.mp4")


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired(["ffprobe"], 30), OSError("fixture failure")])
def test_probe_media_facts_treats_initial_probe_tool_failure_as_blocked(tmp_path, monkeypatch, error):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(error))
    with pytest.raises(MediaEnvironmentError):
        probe_media_facts(tmp_path / "fixture.mp4")


def test_probe_media_facts_treats_initial_nonzero_exit_as_candidate_failure(tmp_path, monkeypatch):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1),
    )
    with pytest.raises(MediaContractError, match="ffprobe failed") as caught:
        probe_media_facts(tmp_path / "fixture.mp4")
    assert not isinstance(caught.value, MediaEnvironmentError)


def test_initial_probe_oversized_stderr_is_blocked_even_on_nonzero_exit(tmp_path, monkeypatch):
    from pipeline.media import MAX_PROBE_STDERR_BYTES, MediaEnvironmentError, probe_media_facts

    def fake_run(command, **kwargs):
        kwargs["stderr"].write(b"x" * (MAX_PROBE_STDERR_BYTES + 1))
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(MediaEnvironmentError, match="stderr is too large"):
        probe_media_facts(tmp_path / "fixture.mp4")


@pytest.mark.parametrize(
    ("pts_output", "start_time", "match"),
    [
        ("0.000000\n0.100000\n", "0.000000", "count"),
        ("0.000000\n0.100000\n0.200000\n0.300000\n0.400000\n0.500000\n0.600000\n0.700000\n0.800000\n0.800000\n", "0.000000", "increasing"),
        ("0.000000\n0.100000\n0.200000\n0.300000\n0.400000\n0.500000\n0.600000\n0.700000\n0.800000\n0.905000\n", "0.000000", "cadence"),
        ("0.000000\n0.100000\n0.200000\n0.300000\n0.400000\n0.500000\n0.600000\n0.700000\n0.800000\n0.900000\n", "0.001000", "start"),
    ],
)
def test_probe_media_facts_rejects_invalid_timeline_contract(tmp_path, monkeypatch, pts_output, start_time, match):
    from pipeline.media import probe_media_facts

    _install_fake_ffprobe(monkeypatch, pts_output, start_time=start_time)
    with pytest.raises(MediaContractError, match=match):
        probe_media_facts(tmp_path / "fixture.mp4")


@pytest.mark.parametrize("invalid_pts", ["not-a-timestamp", "0_0", "0.000000,,"])
def test_probe_media_facts_treats_malformed_successful_pts_as_blocked(tmp_path, monkeypatch, invalid_pts):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    _install_fake_ffprobe(monkeypatch, f"0.000000\n{invalid_pts}\n")
    with pytest.raises(MediaEnvironmentError, match="malformed"):
        probe_media_facts(tmp_path / "fixture.mp4")


@pytest.mark.parametrize(
    "error",
    [subprocess.TimeoutExpired(["ffprobe"], 30), OSError("fixture failure")],
)
def test_probe_media_facts_treats_timeline_process_failure_as_blocked(tmp_path, monkeypatch, error):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    _install_fake_ffprobe(monkeypatch, "", timeline_error=error)
    with pytest.raises(MediaEnvironmentError):
        probe_media_facts(tmp_path / "fixture.mp4")


def test_probe_media_facts_treats_nonzero_timeline_exit_as_candidate_failure(tmp_path, monkeypatch):
    from pipeline.media import MediaEnvironmentError, probe_media_facts

    _install_fake_ffprobe(monkeypatch, "", timeline_returncode=1)
    with pytest.raises(MediaContractError, match="timeline") as caught:
        probe_media_facts(tmp_path / "fixture.mp4")
    assert not isinstance(caught.value, MediaEnvironmentError)


def test_frame_pts_reader_uses_a_bounded_readline(monkeypatch):
    from pipeline.media import MAX_PTS_LINE_BYTES, MediaEnvironmentError, _probe_frame_timeline

    class BoundedPTSFile(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

        def __iter__(self):
            raise AssertionError("PTS parsing must not iterate with an unbounded readline")

        def readline(self, size=-1):
            assert size == MAX_PTS_LINE_BYTES + 1
            return super().readline(size)

    files = iter((BoundedPTSFile(b"0" * (MAX_PTS_LINE_BYTES + 1)), BoundedPTSFile()))
    monkeypatch.setattr("pipeline.media.tempfile.TemporaryFile", lambda: next(files))
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    with pytest.raises(MediaEnvironmentError, match="malformed"):
        _probe_frame_timeline(
            "fixture.mp4",
            num_frames=1,
            fps=Fraction(10, 1),
            time_base=Fraction(1, 1000),
            start_time=Fraction(0, 1),
        )


@pytest.mark.parametrize("returncode", [0, 1])
def test_frame_pts_probe_oversized_stderr_is_blocked(monkeypatch, returncode):
    from pipeline.media import (
        MAX_PROBE_STDERR_BYTES,
        MediaEnvironmentError,
        _probe_frame_timeline,
    )

    def fake_run(command, **kwargs):
        kwargs["stdout"].write(b"0.000000\n")
        kwargs["stderr"].write(b"x" * (MAX_PROBE_STDERR_BYTES + 1))
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(MediaEnvironmentError, match="stderr is too large"):
        _probe_frame_timeline(
            "fixture.mp4",
            num_frames=1,
            fps=Fraction(10, 1),
            time_base=Fraction(1, 1000),
            start_time=Fraction(0, 1),
        )


def test_legacy_pyav_fallback_preserves_decode_before_rate_validation(monkeypatch):
    from pipeline.media import _probe_video_av

    stream = types.SimpleNamespace(average_rate=None, width=64, height=48)

    class FakeContainer:
        streams = types.SimpleNamespace(video=[stream], audio=[])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def decode(self, selected_stream):
            assert selected_stream is stream
            raise RuntimeError("legacy decode failure")

    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=lambda _: FakeContainer()))
    with pytest.raises(RuntimeError, match="legacy decode failure"):
        _probe_video_av("fixture.mp4")


def test_validate_aligned_pair_propagates_missing_media_tools_as_blocked(tmp_path, monkeypatch):
    from pipeline.media import MediaToolUnavailable, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: (_ for _ in ()).throw(MediaToolUnavailable("ffprobe unavailable")))
    with pytest.raises(MediaToolUnavailable, match="ffprobe unavailable"):
        validate_aligned_pair(tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new")


def test_validate_aligned_pair_propagates_ffmpeg_missing_from_decode_and_mask(tmp_path, monkeypatch):
    from pipeline.media import MediaToolUnavailable, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: _aligned_facts())
    monkeypatch.setattr("pipeline.media._decode_video", lambda _: (_ for _ in ()).throw(MediaToolUnavailable("ffmpeg unavailable")))
    with pytest.raises(MediaToolUnavailable, match="ffmpeg unavailable"):
        validate_aligned_pair(tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new")


def test_validate_aligned_pair_propagates_ffmpeg_missing_from_mask_stage(tmp_path, monkeypatch):
    from pipeline.media import MediaToolUnavailable, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: _aligned_facts())
    monkeypatch.setattr("pipeline.media._decode_video", lambda _: True)
    monkeypatch.setattr("pipeline.media._mask_has_nonzero_pixel", lambda _: (_ for _ in ()).throw(MediaToolUnavailable("ffmpeg unavailable")))
    with pytest.raises(MediaToolUnavailable, match="ffmpeg unavailable"):
        validate_aligned_pair(tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new")


def test_vte_validate_cli_reports_ffmpeg_unavailable_as_blocked(tmp_path, monkeypatch, capsys):
    from pipeline.media import MediaToolUnavailable

    csv_path = _write_vte_validation_csv(tmp_path, [_vte_row("00001", "s", "short")])
    spec = importlib.util.spec_from_file_location("prepare_vte_fixture", TASK_ROOT / "scripts" / "prepare_vte_bench_demo.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "validate_ranked_candidates", lambda *_: (_ for _ in ()).throw(MediaToolUnavailable("ffmpeg unavailable")))
    monkeypatch.setattr(sys, "argv", ["prepare_vte_bench_demo.py", "--csv", str(csv_path), "--output", str(tmp_path / "out.jsonl"), "--validate-root", str(tmp_path / "assets"), "--selection-output", str(tmp_path / "selection.jsonl")])
    with pytest.raises(SystemExit):
        module.main()
    assert "BLOCKED: ffmpeg unavailable" in capsys.readouterr().err


def test_validate_aligned_pair_requires_duration_equal_frames_over_fps(tmp_path, monkeypatch):
    from pipeline.media import DURATION_MISMATCH, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: _aligned_facts(duration=Fraction(9, 10)))
    monkeypatch.setattr("pipeline.media._decode_video", lambda _: True)
    monkeypatch.setattr("pipeline.media._mask_has_nonzero_pixel", lambda _: True)
    decision = validate_aligned_pair(tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new")
    assert decision.reason_codes == (DURATION_MISMATCH,)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("start_time", Fraction(1, 1000)),
        ("pts_count", 11),
        ("pts_sha256", "f" * 64),
    ],
)
def test_validate_aligned_pair_rejects_timeline_difference_with_exact_reason(tmp_path, monkeypatch, field, value):
    from pipeline.media import TIME_BASE_MISMATCH, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    facts = iter((_aligned_facts(), _aligned_facts(**{field: value}), _aligned_facts()))
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: next(facts))
    monkeypatch.setattr("pipeline.media._decode_video", lambda _: True)
    monkeypatch.setattr("pipeline.media._mask_has_nonzero_pixel", lambda _: True)
    decision = validate_aligned_pair(
        tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new"
    )
    assert decision.reason_codes == (TIME_BASE_MISMATCH,)


@pytest.mark.parametrize("audio_role", [0, 1])
def test_validate_aligned_pair_rejects_input_or_target_audio(tmp_path, monkeypatch, audio_role):
    from pipeline.media import AUDIO_NOT_ALLOWED, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    facts = [_aligned_facts(), _aligned_facts(), _aligned_facts()]
    facts[audio_role] = replace(facts[audio_role], has_audio=True)
    iterator = iter(facts)
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: next(iterator))
    monkeypatch.setattr("pipeline.media._decode_video", lambda _: True)
    monkeypatch.setattr("pipeline.media._mask_has_nonzero_pixel", lambda _: True)
    decision = validate_aligned_pair(
        tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new"
    )
    assert decision.reason_codes == (AUDIO_NOT_ALLOWED,)


def test_validate_aligned_pair_ignores_mask_audio_for_legacy_compatibility(tmp_path, monkeypatch):
    from pipeline.media import Quality, validate_aligned_pair

    for name in ("input.mp4", "target.mp4", "mask.mp4"):
        (tmp_path / name).write_bytes(b"fixture")
    iterator = iter((_aligned_facts(), _aligned_facts(), _aligned_facts(has_audio=True)))
    monkeypatch.setattr("pipeline.media.probe_media_facts", lambda _: next(iterator))
    monkeypatch.setattr("pipeline.media._decode_video", lambda _: True)
    monkeypatch.setattr("pipeline.media._mask_has_nonzero_pixel", lambda _: True)
    decision = validate_aligned_pair(
        tmp_path / "input.mp4", tmp_path / "target.mp4", tmp_path / "mask.mp4", "old", "new"
    )
    assert decision.result is Quality.PASS


def test_validate_aligned_pair_normalizes_and_strips_text_pair_before_hashing(tmp_path):
    from pipeline.media import TEXT_PAIR_INVALID, validate_aligned_pair

    missing = tmp_path / "missing.mp4"
    decision = validate_aligned_pair(missing, missing, missing, "  Cafe\u0301  ", "Café")
    assert decision.reason_codes == (TEXT_PAIR_INVALID,)
    assert decision.input_sha256 is None


def test_media_decision_rejects_noncanonical_or_incomplete_data():
    from pipeline.media import MediaDecision, Quality

    with pytest.raises(ValueError, match="reason"):
        MediaDecision(Quality.FAIL, ("EMPTY_MASK", "DECODE_FAILED"), "a" * 64, "b" * 64, "c" * 64, None, None, None)
    with pytest.raises(ValueError, match="sha256"):
        MediaDecision(Quality.FAIL, ("DECODE_FAILED",), "bad", None, None, None, None, None)
    with pytest.raises(ValueError, match="facts"):
        MediaDecision(Quality.PASS, (), "a" * 64, "b" * 64, "c" * 64, _aligned_facts(), None, _aligned_facts())
    with pytest.raises(ValueError, match="aligned"):
        MediaDecision(
            Quality.PASS,
            (),
            "a" * 64,
            "b" * 64,
            "c" * 64,
            _aligned_facts(),
            _aligned_facts(pts_sha256="f" * 64),
            _aligned_facts(),
        )
    with pytest.raises(ValueError, match="PTS count"):
        MediaDecision(
            Quality.PASS,
            (),
            "a" * 64,
            "b" * 64,
            "c" * 64,
            _aligned_facts(pts_count=11),
            _aligned_facts(pts_count=11),
            _aligned_facts(pts_count=11),
        )


def test_media_decision_pass_rejects_any_duration_difference():
    from pipeline.media import MediaDecision, Quality

    with pytest.raises(ValueError, match="aligned"):
        MediaDecision(
            Quality.PASS,
            (),
            "a" * 64,
            "b" * 64,
            "c" * 64,
            _aligned_facts(),
            _aligned_facts(duration=Fraction(1001, 1000)),
            _aligned_facts(),
        )


def test_vte_validator_replaces_failed_candidate_only_inside_its_stratum(tmp_path):
    vte = _vte_module()
    from pipeline.media import MediaDecision
    records = vte.load_vte_csv(
        _write_vte_validation_csv(
            tmp_path,
            [
                _vte_row("00001", "s", "short"),
                _vte_row("00002", "t", "tiny"),
                _vte_row("00003", "u", "medium text"),
                _vte_row("00004", "v", "a deliberately long target text"),
            ],
        )
    )
    ranks = {name: tuple(rows) for name, rows in vte.ranked_candidates(records).items()}
    first_short = ranks["short"][0].source_id

    def validator(input_path, target_path, mask_path, source_text, target_text, min_frames):
        failed = Path(input_path).parts[-2] == first_short
        from pipeline.media import Quality
        return MediaDecision(Quality.FAIL, ("DECODE_FAILED",), "a" * 64, "b" * 64, "c" * 64, None, None, None) if failed else MediaDecision(Quality.PASS, (), "a" * 64, "b" * 64, "c" * 64, _aligned_facts(), _aligned_facts(), _aligned_facts())

    selection = vte.validate_ranked_candidates(records, tmp_path / "assets", validator=validator)
    selected = {stratum: record.source_id for record, stratum in selection.selected}
    assert selected["short"] == ranks["short"][1].source_id
    assert selected["medium"] == ranks["medium"][0].source_id
    assert selected["long"] == ranks["long"][0].source_id
    assert [row["source_id"] for row in selection.decision_records] == [
        ranks["short"][0].source_id,
        ranks["short"][1].source_id,
        ranks["medium"][0].source_id,
        ranks["long"][0].source_id,
    ]
    assert all(row["decision_digest"] == vte.decision_record_digest(row) for row in selection.decision_records)


def test_vte_download_cohort_materializes_every_ranked_same_stratum_fallback(tmp_path):
    vte = _vte_module()
    records = vte.load_vte_csv(
        _write_vte_validation_csv(
            tmp_path,
            [
                _vte_row("00001", "a", "short"),
                _vte_row("00002", "b", "tiny"),
                _vte_row("00003", "c", "medium text"),
                _vte_row("00004", "d", "a deliberately long target text"),
            ],
        )
    )

    cohort = vte.ranked_download_cohort(records)

    ranked = vte.ranked_candidates(records)
    assert cohort == tuple(
        (record, stratum)
        for stratum in ("short", "medium", "long")
        for record in ranked[stratum]
    )
    assert {record.source_id for record, _ in cohort} == {"00001", "00002", "00003", "00004"}


def _write_vte_validation_csv(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    path = tmp_path / "validate.csv"
    _write_vte_csv(path, rows)
    return path


def test_vte_validator_reports_exhausted_stratum_without_crossing_or_lowering_threshold(tmp_path):
    vte = _vte_module()
    from pipeline.media import MediaDecision
    records = vte.load_vte_csv(
        _write_vte_validation_csv(
            tmp_path,
            [
                _vte_row("00001", "s", "short"),
                _vte_row("00002", "u", "medium text"),
                _vte_row("00003", "v", "a deliberately long target text"),
            ],
        )
    )
    selection = vte.validate_ranked_candidates(
        records, tmp_path / "assets", validator=lambda *_: MediaDecision(__import__("pipeline.media", fromlist=["Quality"]).Quality.FAIL, ("DECODE_FAILED",), "a" * 64, "b" * 64, "c" * 64, None, None, None)
    )
    assert selection.selected == ()
    assert selection.exhausted_strata == ("short", "medium", "long")
    assert [row["stratum"] for row in selection.decision_records] == ["short", "medium", "long"]


def test_vte_validate_cli_records_missing_media_without_downloading_or_a_traceback(tmp_path):
    csv_path = _write_vte_validation_csv(
        tmp_path,
        [
            _vte_row("00001", "s", "short"),
            _vte_row("00002", "u", "medium text"),
            _vte_row("00003", "v", "a deliberately long target text"),
        ],
    )
    output = tmp_path / "decisions.jsonl"
    result = subprocess.run(
        [
            sys.executable, str(TASK_ROOT / "scripts" / "prepare_vte_bench_demo.py"),
            "--csv", str(csv_path), "--output", str(output), "--validate-root", str(tmp_path / "assets"),
            "--selection-output", str(tmp_path / "selection.jsonl"),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "BLOCKED:" in result.stderr
    assert not output.exists()


def test_validate_aligned_pair_real_ffmpeg_fixtures_cover_pass_and_stable_reasons(tmp_path):
    from pipeline.media import (
        DECODE_FAILED,
        DURATION_MISMATCH,
        EMPTY_MASK,
        FPS_MISMATCH,
        FRAME_COUNT_MISMATCH,
        RESOLUTION_MISMATCH,
        TIME_BASE_MISMATCH,
        TOO_FEW_FRAMES,
        validate_aligned_pair,
    )

    source = tmp_path / "source.mp4"
    target = tmp_path / "target.mp4"
    mask = tmp_path / "mask.mp4"
    _make_video(source)
    _make_video(target)
    _make_nonempty_mask(mask)
    passed = validate_aligned_pair(source, target, mask, "old", "new")
    assert passed.result == "PASS"
    assert (passed.input_sha256, passed.target_sha256, passed.mask_sha256) == tuple(
        hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, target, mask)
    )
    assert all(fact is not None for fact in (passed.input_facts, passed.target_facts, passed.mask_facts))
    assert all(fact.start_time == 0 for fact in (passed.input_facts, passed.target_facts, passed.mask_facts))
    assert all(fact.pts_count == fact.num_frames for fact in (passed.input_facts, passed.target_facts, passed.mask_facts))
    assert len({fact.pts_sha256 for fact in (passed.input_facts, passed.target_facts, passed.mask_facts)}) == 1
    assert all(len(fact.pts_sha256) == 64 for fact in (passed.input_facts, passed.target_facts, passed.mask_facts))
    assert json.loads(json.dumps(passed.record(), sort_keys=True))["result"] == "PASS"
    from pipeline.vte_bench import VTEBenchRecord, decision_record, decision_record_digest
    candidate = VTEBenchRecord("00001", "Synth/00001/src.mp4", "Synth/00001/tgt.mp4", "Synth/00001/mask.mp4", "Synth/00001/tgt_content.png", "Synth/00001/src_style.png", "old", "new", "prompt")
    canonical = decision_record(candidate, "short", passed)
    assert json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")) == json.dumps(decision_record(candidate, "short", passed), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert canonical["decision_digest"] == decision_record_digest(canonical)

    short = tmp_path / "short.mp4"
    _make_video(short, duration="0.5")
    assert validate_aligned_pair(short, target, mask, "old", "new").reason_codes == (
        TOO_FEW_FRAMES, FRAME_COUNT_MISMATCH, DURATION_MISMATCH,
    )

    mismatch_frames = tmp_path / "frames.mp4"
    _make_video(mismatch_frames, duration="1.2")
    assert validate_aligned_pair(source, mismatch_frames, mask, "old", "new").reason_codes == (
        FRAME_COUNT_MISMATCH, DURATION_MISMATCH,
    )

    mismatch_size = tmp_path / "size.mp4"
    _make_video(mismatch_size, size="80x48")
    assert validate_aligned_pair(source, mismatch_size, mask, "old", "new").reason_codes == (RESOLUTION_MISMATCH,)

    mismatch_fps = tmp_path / "fps.mp4"
    _make_video(mismatch_fps, rate="20")
    assert validate_aligned_pair(source, mismatch_fps, mask, "old", "new").reason_codes == (
        FRAME_COUNT_MISMATCH, FPS_MISMATCH,
    )

    # The deterministic facts test above changes only duration (not fps or
    # frames); ffmpeg cannot encode that internally inconsistent stream while
    # retaining a non-ambiguous avg/r frame-rate pair.

    empty_mask = tmp_path / "empty-mask.mp4"
    _make_video(empty_mask)
    assert validate_aligned_pair(source, target, empty_mask, "old", "new").reason_codes == (EMPTY_MASK,)

    corrupt = tmp_path / "corrupt.mp4"
    decode_target = tmp_path / "decode-target.mp4"
    decode_mask = tmp_path / "decode-mask.mp4"
    _make_video(corrupt, duration="4")
    _make_video(decode_target, duration="4")
    _make_nonempty_mask(decode_mask, duration="4")
    original = corrupt.read_bytes()
    mdat_payload = original.index(b"mdat") + 4
    from pipeline.media import _decode_video, probe_media_facts
    for offset in range(mdat_payload + 32, len(original) - 32, 16):
        corrupt_bytes = bytearray(original)
        corrupt_bytes[offset] = 0xFF
        corrupt.write_bytes(corrupt_bytes)
        try:
            assert probe_media_facts(corrupt).codec_type == "video"
        except Exception:
            continue
        if not _decode_video(corrupt):
            break
    else:
        pytest.fail("could not construct a probeable packet-corruption decode fixture")
    assert validate_aligned_pair(corrupt, decode_target, decode_mask, "old", "new").reason_codes == (DECODE_FAILED,)

    # The muxer lets the time base be selected independently from the frame rate.
    time_base = tmp_path / "time-base.mp4"
    _require_media_tools()
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(source), "-video_track_timescale", "1000", str(time_base)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert validate_aligned_pair(source, time_base, mask, "old", "new").reason_codes == (TIME_BASE_MISMATCH,)


class _FakeVTEResponse:
    def __init__(self, final_url: str, payload: bytes, *, content_length: int | None = None, status: int = 200):
        self.final_url = final_url
        self.status = status
        self.headers = {
            "Content-Length": str(len(payload) if content_length is None else content_length),
            "ETag": '"fixture-etag"',
        }
        self._payload = payload

    def iter_bytes(self, chunk_size: int):
        assert chunk_size > 0
        yield self._payload[:2]
        yield self._payload[2:]


class _FakeVTETransport:
    def __init__(self, responses: dict[str, _FakeVTEResponse]):
        self.responses = responses
        self.requested: list[str] = []

    def get(self, url: str):
        self.requested.append(url)
        return self.responses[url]


def _selected_vte_records(tmp_path):
    csv_path = tmp_path / "selected.csv"
    _write_vte_csv(
        csv_path,
        [
            _vte_row("00001", "s1", "short"),
            _vte_row("00002", "s2", "medium text"),
            _vte_row("00003", "s3", "this target text is deliberately long"),
        ],
    )
    return _vte_module().select_demo_records(_vte_module().load_vte_csv(csv_path))


def _fake_selected_transport(vte, selected, *, host="cdn-lfs.huggingface.co", payload=b"media"):
    responses = {}
    for record, _ in selected:
        for asset_path in (record.input_path, record.target_path, record.mask_path):
            url = vte.pinned_asset_url(asset_path)
            responses[url] = _FakeVTEResponse(f"https://{host}/objects/{record.source_id}/{Path(asset_path).name}?token=secret", payload)
    return _FakeVTETransport(responses)


def test_vte_download_requests_exactly_three_pinned_media_assets_per_selected_row(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected)

    receipts = vte.download_selected_assets(selected, tmp_path / "downloads", transport)

    assert len(receipts) == 9
    expected_paths = {
        path
        for record, _ in selected
        for path in (record.input_path, record.target_path, record.mask_path)
    }
    assert {receipt.logical_path for receipt in receipts} == expected_paths
    assert len(transport.requested) == 9
    assert all(urlsplit(url).scheme == "https" for url in transport.requested)
    assert all(f"/datasets/{config.VTE_DATASET_ID}/resolve/{config.VTE_REVISION}/" in url for url in transport.requested)
    assert not any("tgt_content.png" in url or "src_style.png" in url for url in transport.requested)
    assert all(receipt.resolved_url_host == "cdn-lfs.huggingface.co" for receipt in receipts)
    assert all("?" not in str(receipt) and "secret" not in str(receipt) for receipt in receipts)


def test_vte_download_accepts_the_current_exact_hugging_face_xet_cdn_host(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, (selected[0],), host="us.aws.cdn.hf.co")

    receipts = vte.download_selected_assets((selected[0],), tmp_path / "downloads", transport)

    assert len(receipts) == 3
    assert {receipt.resolved_url_host for receipt in receipts} == {"us.aws.cdn.hf.co"}


def test_vte_download_rejects_missing_or_mismatched_content_length_and_cleans_only_its_partial(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"actual")
    first_url = vte.pinned_asset_url(selected[0][0].input_path)
    transport.responses[first_url].headers.pop("Content-Length")
    destination = tmp_path / "downloads"
    user_file = destination / "keep.mp4"
    destination.mkdir()
    user_file.write_bytes(b"user")

    with pytest.raises(vte.VTEContractError, match="Content-Length"):
        vte.download_selected_assets((selected[0],), destination, transport)

    assert user_file.read_bytes() == b"user"
    assert not list(destination.rglob("*.partial"))

    transport = _fake_selected_transport(vte, selected, payload=b"actual")
    transport.responses[first_url].headers["Content-Length"] = "999"
    with pytest.raises(vte.VTEContractError, match="length"):
        vte.download_selected_assets((selected[0],), destination, transport)
    assert user_file.read_bytes() == b"user"
    assert not list(destination.rglob("*.partial"))


def test_vte_download_rejects_asset_and_cohort_size_limits_before_partial_publish(tmp_path, monkeypatch):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"media")
    first_url = vte.pinned_asset_url(selected[0][0].input_path)
    monkeypatch.setattr(vte, "VTE_MAX_ASSET_BYTES", 4)
    with pytest.raises(vte.VTEContractError, match="asset size limit"):
        vte.download_selected_assets((selected[0],), tmp_path / "asset-limit", transport)
    assert not (tmp_path / "asset-limit").exists()

    transport = _fake_selected_transport(vte, selected, payload=b"media")
    monkeypatch.setattr(vte, "VTE_MAX_ASSET_BYTES", 16)
    monkeypatch.setattr(vte, "VTE_MAX_COHORT_BYTES", 14)
    with pytest.raises(vte.VTEContractError, match="cohort size limit"):
        vte.download_selected_assets((selected[0],), tmp_path / "cohort-limit", transport)
    assert not (tmp_path / "cohort-limit").exists()
    assert first_url in transport.requested


def test_vte_download_new_cohort_is_transactional_on_later_asset_failure(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"media")
    second_url = vte.pinned_asset_url(selected[0][0].target_path)
    transport.responses.pop(second_url)
    root = tmp_path / "new-cohort"

    with pytest.raises(vte.VTEContractError, match="transport"):
        vte.download_selected_assets((selected[0],), root, transport)

    assert not root.exists()
    assert not list(tmp_path.glob(".new-cohort.*.staging"))


def test_vte_download_existing_root_rolls_back_only_new_assets_on_later_failure(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"media")
    transport.responses.pop(vte.pinned_asset_url(selected[0][0].target_path))
    root = tmp_path / "existing-cohort"
    root.mkdir()
    user_file = root / "keep.txt"
    user_file.write_text("user", encoding="utf-8")

    with pytest.raises(vte.VTEContractError, match="transport"):
        vte.download_selected_assets((selected[0],), root, transport)

    assert user_file.read_text(encoding="utf-8") == "user"
    assert not (root / selected[0][0].input_path).exists()
    assert not (root / (selected[0][0].input_path + ".receipt.json")).exists()


def test_vte_download_enforces_one_monotonic_cohort_deadline(tmp_path, monkeypatch):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"media")
    ticks = iter((0.0, 0.0, 2.0, 2.0, 2.0, 2.0))
    monkeypatch.setattr(vte.time, "monotonic", lambda: next(ticks, 2.0))
    monkeypatch.setattr(vte, "VTE_DOWNLOAD_DEADLINE_SECONDS", 1)

    with pytest.raises(vte.VTEContractError, match="deadline"):
        vte.download_selected_assets((selected[0],), tmp_path / "deadline", transport)

    assert not (tmp_path / "deadline").exists()

def test_vte_download_rejects_empty_status_and_transport_failures_as_contract_errors(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    url = vte.pinned_asset_url(selected[0][0].input_path)
    for response, message in (
        (_FakeVTEResponse("https://huggingface.co/object", b""), "empty"),
        (_FakeVTEResponse("https://huggingface.co/object", b"media", status=503), "HTTP status"),
    ):
        with pytest.raises(vte.VTEContractError, match=message):
            vte.stream_download(url, tmp_path / selected[0][0].input_path, selected[0][0].input_path, _FakeVTETransport({url: response}), download_root=tmp_path)

    class FailingTransport:
        def get(self, requested_url):
            raise OSError("offline fixture")

    with pytest.raises(vte.VTEContractError, match="transport"):
        vte.stream_download(url, tmp_path / selected[0][0].input_path, selected[0][0].input_path, FailingTransport(), download_root=tmp_path)


def test_vte_download_reuses_same_hash_and_rejects_different_existing_destination(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"same")
    root = tmp_path / "downloads"
    first = vte.download_selected_assets((selected[0],), root, transport)
    requested_before = list(transport.requested)
    second = vte.download_selected_assets((selected[0],), root, transport)
    assert second == first
    assert transport.requested == requested_before

    conflict = root / selected[0][0].input_path
    conflict.write_bytes(b"different")
    with pytest.raises(vte.VTEContractError, match="existing destination hash"):
        vte.download_selected_assets((selected[0],), root, transport)


@pytest.mark.parametrize(
    "initial_url, final_url",
    [
        ("http://huggingface.co/datasets/a/resolve/r/Synth/1/src.mp4", "https://huggingface.co/ok"),
        ("https://user@huggingface.co/datasets/a/resolve/r/Synth/1/src.mp4", "https://huggingface.co/ok"),
        ("https://example.com/datasets/a/resolve/r/Synth/1/src.mp4", "https://huggingface.co/ok"),
        ("https://huggingface.co/datasets/a/resolve/r/Synth/1/src.mp4", "http://huggingface.co/ok"),
        ("https://huggingface.co/datasets/a/resolve/r/Synth/1/src.mp4", "https://evil.example/ok"),
    ],
)
def test_vte_download_rejects_non_https_or_unapproved_initial_and_redirect_hosts(tmp_path, initial_url, final_url):
    vte = _vte_module()
    transport = _FakeVTETransport({initial_url: _FakeVTEResponse(final_url, b"media")})
    with pytest.raises(vte.VTEContractError, match="URL"):
        vte.stream_download(initial_url, tmp_path / "Synth/1/src.mp4", "Synth/1/src.mp4", transport, download_root=tmp_path)


def test_vte_download_receipt_is_safe_and_cli_fails_closed_without_allow_download(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected, payload=b"receipt")
    receipt = vte.download_selected_assets((selected[0],), tmp_path / "downloads", transport)[0]
    assert receipt.byte_size == 7
    assert receipt.sha256 == hashlib.sha256(b"receipt").hexdigest()
    assert receipt.etag == '"fixture-etag"'
    assert not Path(receipt.logical_path).is_absolute()
    assert "/private/" not in repr(receipt)

    csv_path = tmp_path / "vte.csv"
    _write_vte_csv(csv_path, [_vte_row("00001", "s1", "short"), _vte_row("00002", "s2", "medium text"), _vte_row("00003", "s3", "this target text is deliberately long")])
    result = subprocess.run(
        [sys.executable, str(TASK_ROOT / "scripts" / "prepare_vte_bench_demo.py"), "--csv", str(csv_path), "--output", str(tmp_path / "manifest.jsonl"), "--download-root", str(tmp_path / "downloads")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "allow-download" in result.stderr
    assert "Traceback" not in result.stderr


def test_vte_download_drops_an_etag_that_could_leak_a_local_path(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    transport = _fake_selected_transport(vte, selected)
    transport.responses[vte.pinned_asset_url(selected[0][0].input_path)].headers["ETag"] = "/private/secret"

    receipt = vte.stream_download(
        vte.pinned_asset_url(selected[0][0].input_path),
        tmp_path / selected[0][0].input_path,
        selected[0][0].input_path,
        transport,
        download_root=tmp_path,
    )

    assert receipt.etag is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("etag", "/private/secret?token=abc", "receipt"),
        ("logical_path", "Synth/99999/src.mp4", "receipt"),
        ("resolved_url_host", "evil.example", "receipt"),
        ("byte_size", 999, "hash"),
        ("sha256", "a" * 64, "hash"),
    ],
)
def test_vte_download_rejects_untrusted_existing_receipt_fields_before_reuse(tmp_path, field, value, message):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    transport = _fake_selected_transport(vte, selected)
    destination = tmp_path / "downloads" / record.input_path
    first = vte.stream_download(vte.pinned_asset_url(record.input_path), destination, record.input_path, transport, download_root=tmp_path / "downloads")
    receipt_path = destination.with_name(destination.name + ".receipt.json")
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    raw[field] = value
    receipt_path.write_text(json.dumps(raw), encoding="utf-8")
    requested_before = list(transport.requested)

    with pytest.raises(vte.VTEContractError, match=message) as error:
        vte.stream_download(vte.pinned_asset_url(record.input_path), destination, record.input_path, transport, download_root=tmp_path / "downloads")

    assert "secret" not in str(error.value)
    assert transport.requested == requested_before
    assert destination.read_bytes() == b"media"
    assert first.sha256 == hashlib.sha256(b"media").hexdigest()


def test_vte_download_fails_closed_when_a_target_component_is_a_symlink(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    root = tmp_path / "downloads"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "Synth").symlink_to(outside, target_is_directory=True)
    transport = _fake_selected_transport(vte, selected)

    with pytest.raises(vte.VTEContractError, match="symlink"):
        vte.download_selected_assets((selected[0],), root, transport)

    assert transport.requested == []
    assert not list(outside.iterdir())


def test_vte_download_fails_closed_when_download_root_is_a_symlink(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "downloads"
    root.symlink_to(outside, target_is_directory=True)
    transport = _fake_selected_transport(vte, selected)

    with pytest.raises(vte.VTEContractError, match="download root.*symlink"):
        vte.download_selected_assets((selected[0],), root, transport)

    assert transport.requested == []
    assert not list(outside.iterdir())


def test_vte_stream_download_requires_an_explicit_download_root_before_transport(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    transport = _fake_selected_transport(vte, selected)

    with pytest.raises(TypeError, match="download_root"):
        vte.stream_download(vte.pinned_asset_url(record.input_path), tmp_path / record.input_path, record.input_path, transport)

    assert transport.requested == []


def test_vte_stream_download_rejects_a_destination_symlink_before_matching_receipt_reuse(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    root = tmp_path / "downloads"
    destination = root / record.input_path
    destination.parent.mkdir(parents=True)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"media")
    destination.symlink_to(outside)
    receipt = vte.DownloadReceipt(
        logical_path=record.input_path,
        resolved_url_host="cdn-lfs.huggingface.co",
        byte_size=len(b"media"),
        sha256=hashlib.sha256(b"media").hexdigest(),
        etag='"fixture-etag"',
    )
    destination.with_name(destination.name + ".receipt.json").write_bytes(vte._receipt_payload(receipt))
    transport = _fake_selected_transport(vte, selected)

    with pytest.raises(vte.VTEContractError, match="destination.*symlink"):
        vte.stream_download(
            vte.pinned_asset_url(record.input_path),
            destination,
            record.input_path,
            transport,
            download_root=root,
        )

    assert transport.requested == []
    assert outside.read_bytes() == b"media"


def test_vte_stream_download_rejects_a_substituted_temp_path_without_touching_outside(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    root = tmp_path / "downloads"
    destination = root / record.input_path
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside-must-survive")
    url = vte.pinned_asset_url(record.input_path)

    class TempSubstitutionResponse(_FakeVTEResponse):
        def iter_bytes(self, chunk_size: int):
            yield b"me"
            temporary = next(destination.parent.glob(f".{destination.name}.*.partial"))
            temporary.unlink()
            temporary.symlink_to(outside)
            yield b"dia"

    transport = _FakeVTETransport(
        {url: TempSubstitutionResponse("https://cdn-lfs.huggingface.co/object", b"media")}
    )

    with pytest.raises(vte.VTEContractError, match="temporary|temp"):
        vte.stream_download(url, destination, record.input_path, transport, download_root=root)

    assert not destination.exists()
    assert not destination.is_symlink()
    assert not destination.with_name(destination.name + ".receipt.json").exists()
    assert outside.read_bytes() == b"outside-must-survive"


def test_vte_download_closes_fake_response_on_success_header_and_stream_failures(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    url = vte.pinned_asset_url(record.input_path)

    class ClosableResponse(_FakeVTEResponse):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closed = False

        def close(self):
            self.closed = True

    for suffix, response in (
        ("ok", ClosableResponse("https://huggingface.co/object", b"media")),
        ("header", ClosableResponse("https://huggingface.co/object", b"media")),
    ):
        if suffix == "header":
            response.headers.pop("Content-Length")
        transport = _FakeVTETransport({url: response})
        destination = tmp_path / suffix / record.input_path
        if suffix == "header":
            with pytest.raises(vte.VTEContractError):
                vte.stream_download(url, destination, record.input_path, transport, download_root=tmp_path / suffix)
        else:
            vte.stream_download(url, destination, record.input_path, transport, download_root=tmp_path / suffix)
        assert response.closed

    class FailingStreamResponse(ClosableResponse):
        def iter_bytes(self, chunk_size: int):
            raise OSError("fixture stream failure")

    stream_response = FailingStreamResponse("https://huggingface.co/object", b"media")
    with pytest.raises(vte.VTEContractError, match="stream"):
        vte.stream_download(
            url,
            tmp_path / "stream" / record.input_path,
            record.input_path,
            _FakeVTETransport({url: stream_response}),
            download_root=tmp_path / "stream",
        )
    assert stream_response.closed


def test_vte_download_reports_close_failure_only_when_no_primary_error(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    url = vte.pinned_asset_url(record.input_path)

    class CloseFailsResponse(_FakeVTEResponse):
        def close(self):
            raise OSError("fixture close failure")

    with pytest.raises(vte.VTEContractError, match="response close failed"):
        vte.stream_download(
            url,
            tmp_path / "success" / record.input_path,
            record.input_path,
            _FakeVTETransport({url: CloseFailsResponse("https://huggingface.co/object", b"media")}),
            download_root=tmp_path / "success",
        )


def test_vte_existing_root_rolls_back_asset_published_before_close_failure(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    root = tmp_path / "existing"
    root.mkdir()
    (root / "keep.txt").write_text("user", encoding="utf-8")
    url = vte.pinned_asset_url(record.input_path)

    class CloseFailsResponse(_FakeVTEResponse):
        def close(self):
            raise OSError("fixture close failure")

    with pytest.raises(vte.VTEContractError, match="response close failed"):
        vte.download_selected_assets(
            ((record, "short"),),
            root,
            _FakeVTETransport({url: CloseFailsResponse("https://huggingface.co/object", b"media")}),
        )

    assert (root / "keep.txt").read_text(encoding="utf-8") == "user"
    assert not (root / record.input_path).exists()
    assert not (root / (record.input_path + ".receipt.json")).exists()

    class StreamAndCloseFailResponse(CloseFailsResponse):
        def iter_bytes(self, chunk_size: int):
            raise OSError("fixture stream failure")

    with pytest.raises(vte.VTEContractError, match="download stream failed"):
        vte.stream_download(
            url,
            tmp_path / "stream" / record.input_path,
            record.input_path,
            _FakeVTETransport({url: StreamAndCloseFailResponse("https://huggingface.co/object", b"media")}),
            download_root=tmp_path / "stream",
        )


def test_vte_download_rejects_cache_with_old_revision_provenance(tmp_path):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    root = tmp_path / "downloads"
    transport = _fake_selected_transport(vte, selected)
    destination = root / record.input_path
    vte.stream_download(vte.pinned_asset_url(record.input_path), destination, record.input_path, transport, download_root=root)
    receipt_path = destination.with_name(destination.name + ".receipt.json")
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    raw["revision"] = "0" * 40
    receipt_path.write_text(json.dumps(raw), encoding="utf-8")
    before = list(transport.requested)

    with pytest.raises(vte.VTEContractError, match="provenance"):
        vte.stream_download(vte.pinned_asset_url(record.input_path), destination, record.input_path, transport, download_root=root)

    assert transport.requested == before


@pytest.mark.parametrize("failure", ["receipt", "second_verify"])
def test_vte_download_rolls_back_its_publication_on_post_link_failures(tmp_path, monkeypatch, failure):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    record = selected[0][0]
    root = tmp_path / "downloads"
    destination = root / record.input_path
    url = vte.pinned_asset_url(record.input_path)
    if failure == "receipt":
        monkeypatch.setattr(vte, "_write_receipt", lambda *_: (_ for _ in ()).throw(vte.VTEContractError("fixture receipt")))
    else:
        original = vte._verify_installed_destination
        calls = {"count": 0}
        def fail_second(*args):
            calls["count"] += 1
            if calls["count"] == 2:
                raise vte.VTEContractError("fixture second verify")
            return original(*args)
        monkeypatch.setattr(vte, "_verify_installed_destination", fail_second)

    with pytest.raises(vte.VTEContractError):
        vte.stream_download(url, destination, record.input_path, _fake_selected_transport(vte, selected), download_root=root)

    assert not destination.exists()
    assert not destination.with_name(destination.name + ".receipt.json").exists()
    assert not list(root.rglob("*.partial"))


def test_prepare_vte_cli_writes_exclusive_canonical_metadata_only_jsonl(tmp_path):
    csv_path = tmp_path / "vte.csv"
    output = tmp_path / "manifest.jsonl"
    _write_vte_csv(
        csv_path,
        [
            _vte_row("00001", "s1", "short"),
            _vte_row("00002", "s2", "medium text"),
            _vte_row("00003", "s3", "this target text is deliberately long"),
        ],
    )
    command = [
        sys.executable,
        str(TASK_ROOT / "scripts" / "prepare_vte_bench_demo.py"),
        "--csv",
        str(csv_path),
        "--output",
        str(output),
        "--metadata-only",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    row = json.loads(lines[0])
    assert set(row) == {
        "dataset_id", "revision", "subset", "source_id", "paths", "text",
        "stratum", "selector_version", "selection_digest",
    }
    assert row["dataset_id"] == config.VTE_DATASET_ID
    assert row["paths"] == {
        "input": "Synth/00001/src.mp4",
        "mask": "Synth/00001/mask.mp4",
        "reference": "Synth/00001/tgt_content.png",
        "style": "Synth/00001/src_style.png",
        "target": "Synth/00001/tgt.mp4",
    }
    assert json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) == lines[0]
    assert subprocess.run(command, capture_output=True, text=True).returncode != 0
    without_metadata = subprocess.run(command[:-1], capture_output=True, text=True)
    assert without_metadata.returncode != 0
    assert "metadata-only" in without_metadata.stderr


def _fake_visual_profiles(selected, payload=b"media"):
    digest = hashlib.sha256(payload).hexdigest()
    return {
        (record.source_id, digest): {
            "scene": f"scene-{index}",
            "motion": f"motion-{index}",
            "text_layout": f"layout-{index}",
            "style": f"style-{index}",
        }
        for index, (record, _) in enumerate(selected)
    }


def test_vte_download_manifest_binds_receipts_license_and_target_provenance(tmp_path, monkeypatch):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    receipts = vte.download_selected_assets(
        selected, tmp_path / "downloads", _fake_selected_transport(vte, selected)
    )
    monkeypatch.setattr(vte, "VTE_REVIEWED_VISUAL_PROFILES", _fake_visual_profiles(selected))

    rows = vte.downloaded_metadata_rows(selected, receipts)

    assert len(rows) == 3
    for row, (record, _) in zip(rows, selected):
        assert row["license"] == config.VTE_LICENSE
        assert row["target_provenance"] == config.VTE_TARGET_PROVENANCE
        assert set(row["downloaded_assets"]) == {"input", "target", "mask"}
        for role, logical_path in {
            "input": record.input_path,
            "target": record.target_path,
            "mask": record.mask_path,
        }.items():
            asset = row["downloaded_assets"][role]
            assert asset["logical_path"] == logical_path
            assert asset["byte_size"] == len(b"media")
            assert asset["sha256"] == hashlib.sha256(b"media").hexdigest()
            assert asset["receipt_path"] == logical_path + ".receipt.json"
        assert set(row["visual_profile"]) == {"scene", "motion", "text_layout", "style"}
        assert len(row["visual_diversity_digest"]) == 64


def test_vte_scale_records_bind_all_paths_receipts_and_provenance(tmp_path):
    vte = _vte_module()
    csv_path = tmp_path / "Synth.csv"
    _write_vte_csv(
        csv_path,
        [
            _vte_row(f"{index:05d}", f"source-{index}", f"target-{index}")
            for index in range(1, 101)
        ],
    )
    records = vte.load_vte_csv(csv_path)
    cohort = tuple((record, vte.stratum_for(record)) for record in records)
    receipts = vte.download_selected_assets(
        cohort, tmp_path / "media", _fake_selected_transport(vte, cohort)
    )

    scaled = vte.scale_manifest_records(records, receipts)

    assert len(scaled) == 100
    assert scaled[0]["source_kind"] == "vte-bench"
    assert scaled[0]["dataset_id"] == config.VTE_DATASET_ID
    assert scaled[0]["revision"] == config.VTE_REVISION
    assert scaled[0]["license"] == config.VTE_LICENSE
    assert scaled[0]["target_provenance"] == config.VTE_TARGET_PROVENANCE
    assert set(scaled[0]["assets"]) == {"input", "target", "mask"}


def _vte_scale_contract_fixtures(tmp_path):
    vte = _vte_module()
    csv_path = tmp_path / "Synth-scale.csv"
    _write_vte_csv(
        csv_path,
        [
            _vte_row(f"{index:05d}", f"source-{index}", f"target-{index}")
            for index in range(1, 101)
        ],
    )
    records = vte.load_vte_csv(csv_path)
    receipts = tuple(
        vte.DownloadReceipt(
            logical_path=logical_path,
            resolved_url_host="cdn-lfs.huggingface.co",
            byte_size=5,
            sha256=hashlib.sha256(logical_path.encode()).hexdigest(),
            request_url_sha256=hashlib.sha256(
                vte.pinned_asset_url(logical_path).encode()
            ).hexdigest(),
        )
        for record in records
        for logical_path in (record.input_path, record.target_path, record.mask_path)
    )
    return vte, records, receipts


def test_vte_scale_records_require_exact_rows_and_receipt_set(tmp_path):
    vte, records, receipts = _vte_scale_contract_fixtures(tmp_path)
    with pytest.raises(vte.VTEContractError, match="exactly 100 records"):
        vte.scale_manifest_records(records[:-1], receipts)
    with pytest.raises(vte.VTEContractError, match="exactly match"):
        vte.scale_manifest_records(records, receipts[:-1])
    extra_path = "Synth/99999/src.mp4"
    extra = replace(
        receipts[0],
        logical_path=extra_path,
        request_url_sha256=hashlib.sha256(vte.pinned_asset_url(extra_path).encode()).hexdigest(),
    )
    with pytest.raises(vte.VTEContractError, match="exactly match"):
        vte.scale_manifest_records(records, receipts + (extra,))


def test_vte_scale_records_reject_receipt_provenance_and_hash_drift(tmp_path):
    vte, records, receipts = _vte_scale_contract_fixtures(tmp_path)
    with pytest.raises(vte.VTEContractError, match="provenance mismatch"):
        vte.scale_manifest_records(records, (replace(receipts[0], revision="wrong"),) + receipts[1:])
    with pytest.raises(vte.VTEContractError, match="hash is invalid"):
        vte.scale_manifest_records(records, (replace(receipts[0], sha256="x" * 64),) + receipts[1:])
    with pytest.raises(vte.VTEContractError, match="request identity mismatch"):
        vte.scale_manifest_records(
            records,
            (replace(receipts[0], request_url_sha256="0" * 64),) + receipts[1:],
        )


def test_vte_scale_records_reject_duplicate_unsafe_paths_and_control_text(tmp_path):
    vte, records, receipts = _vte_scale_contract_fixtures(tmp_path)
    duplicate = records[:1] + (replace(records[1], input_path=records[0].input_path),) + records[2:]
    with pytest.raises(vte.VTEContractError, match="duplicate logical path"):
        vte.scale_manifest_records(duplicate, receipts)
    unsafe = (replace(records[0], input_path="Synth/../src.mp4"),) + records[1:]
    with pytest.raises(vte.VTEContractError, match="unsafe"):
        vte.scale_manifest_records(unsafe, receipts)
    control = (replace(records[0], target_text="bad\x01text"),) + records[1:]
    with pytest.raises(vte.VTEContractError, match="control character"):
        vte.scale_manifest_records(control, receipts)


def test_prepare_vte_scale_cli_materializes_and_validates_all_100_rows(tmp_path):
    script_path = TASK_ROOT / "scripts" / "prepare_vte_bench_scale.py"
    spec = importlib.util.spec_from_file_location("prepare_vte_bench_scale", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    vte = _vte_module()
    csv_path = tmp_path / "Synth.csv"
    _write_vte_csv(
        csv_path,
        [
            _vte_row(f"{index:05d}", f"source-{index}", f"target-{index}")
            for index in range(1, 101)
        ],
    )
    records = vte.load_vte_csv(csv_path)
    cohort = tuple((record, vte.stratum_for(record)) for record in records)
    transport = _fake_selected_transport(vte, cohort, payload=b"scale-media")

    def validator(input_path, target_path, mask_path, *_):
        digest = hashlib.sha256(b"scale-media").hexdigest()
        assert input_path.read_bytes() == b"scale-media"
        assert target_path.read_bytes() == b"scale-media"
        assert mask_path.read_bytes() == b"scale-media"
        return __import__("pipeline.media", fromlist=["MediaDecision"]).MediaDecision(
            __import__("pipeline.media", fromlist=["Quality"]).Quality.PASS,
            (),
            digest,
            digest,
            digest,
            _aligned_facts(),
            _aligned_facts(),
            _aligned_facts(),
        )

    manifest_output = tmp_path / "vte-scale.jsonl"
    decision_output = tmp_path / "vte-decisions.jsonl"
    result = module.run_scale(
        csv_path=csv_path,
        download_root=tmp_path / "media",
        manifest_output=manifest_output,
        decision_output=decision_output,
        transport=transport,
        validator=validator,
    )

    assert result == {"records": 100, "decisions": 100, "downloaded_assets": 300}
    assert len(transport.requested) == 300
    assert len(manifest_output.read_text(encoding="utf-8").splitlines()) == 100
    assert len(decision_output.read_text(encoding="utf-8").splitlines()) == 100


def _load_prepare_vte_scale_module():
    script_path = TASK_ROOT / "scripts" / "prepare_vte_bench_scale.py"
    spec = importlib.util.spec_from_file_location("prepare_vte_bench_scale_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prepare_vte_scale_inputs(tmp_path):
    vte = _vte_module()
    csv_path = tmp_path / "Synth.csv"
    _write_vte_csv(
        csv_path,
        [
            _vte_row(f"{index:05d}", f"source-{index}", f"target-{index}")
            for index in range(1, 101)
        ],
    )
    records = vte.load_vte_csv(csv_path)
    cohort = tuple((record, vte.stratum_for(record)) for record in records)
    return vte, csv_path, cohort


def _scale_pass_validator(payload=b"scale-media"):
    def validator(input_path, target_path, mask_path, *_):
        from pipeline.media import MediaDecision, Quality

        digest = hashlib.sha256(payload).hexdigest()
        assert {input_path.read_bytes(), target_path.read_bytes(), mask_path.read_bytes()} == {payload}
        return MediaDecision(
            Quality.PASS,
            (),
            digest,
            digest,
            digest,
            _aligned_facts(),
            _aligned_facts(),
            _aligned_facts(),
        )

    return validator


def test_prepare_vte_scale_does_not_publish_on_validation_failure_or_collision(tmp_path):
    from pipeline.media import MediaDecision, Quality

    module = _load_prepare_vte_scale_module()
    vte, csv_path, cohort = _prepare_vte_scale_inputs(tmp_path)
    manifest = tmp_path / "manifest.jsonl"
    decisions = tmp_path / "decisions.jsonl"

    def fail_validator(*_):
        return MediaDecision(Quality.FAIL, ("DECODE_FAILED",), None, None, None, None, None, None)

    with pytest.raises(vte.VTEContractError, match="validation failed for 100 rows"):
        module.run_scale(
            csv_path=csv_path,
            download_root=tmp_path / "media",
            manifest_output=manifest,
            decision_output=decisions,
            transport=_fake_selected_transport(vte, cohort, payload=b"scale-media"),
            validator=fail_validator,
        )
    assert not manifest.exists() and not decisions.exists()
    assert not (tmp_path / "media").exists()

    existing_root = tmp_path / "existing-media"
    existing_root.mkdir()
    owner_file = existing_root / "owner.txt"
    owner_file.write_text("preserve", encoding="utf-8")
    with pytest.raises(vte.VTEContractError, match="validation failed for 100 rows"):
        module.run_scale(
            csv_path=csv_path,
            download_root=existing_root,
            manifest_output=manifest,
            decision_output=decisions,
            transport=_fake_selected_transport(vte, cohort, payload=b"scale-media"),
            validator=fail_validator,
        )
    assert owner_file.read_text(encoding="utf-8") == "preserve"
    assert {path.relative_to(existing_root).as_posix() for path in existing_root.rglob("*")} == {
        "owner.txt"
    }

    concurrent_root = tmp_path / "concurrent-media"
    concurrent_root.mkdir()
    concurrent_created = False

    def fail_after_concurrent_owner_write(input_path, *_):
        nonlocal concurrent_created
        if not concurrent_created:
            (concurrent_root / "concurrent-owner.txt").write_text("preserve", encoding="utf-8")
            concurrent_created = True
        return fail_validator()

    with pytest.raises(vte.VTEContractError, match="validation failed for 100 rows"):
        module.run_scale(
            csv_path=csv_path,
            download_root=concurrent_root,
            manifest_output=manifest,
            decision_output=decisions,
            transport=_fake_selected_transport(vte, cohort, payload=b"scale-media"),
            validator=fail_after_concurrent_owner_write,
        )
    assert (concurrent_root / "concurrent-owner.txt").read_text(encoding="utf-8") == "preserve"

    manifest.write_text("owner-data\n", encoding="utf-8")
    with pytest.raises(vte.VTEContractError, match="refusing to overwrite"):
        module.run_scale(
            csv_path=csv_path,
            download_root=tmp_path / "media",
            manifest_output=manifest,
            decision_output=decisions,
            transport=_FakeVTETransport({}),
            validator=_scale_pass_validator(),
        )
    assert manifest.read_text(encoding="utf-8") == "owner-data\n"
    assert not decisions.exists()


def test_prepare_vte_scale_reuses_verified_receipts_and_rejects_tampered_media(tmp_path):
    module = _load_prepare_vte_scale_module()
    vte, csv_path, cohort = _prepare_vte_scale_inputs(tmp_path)
    media_root = tmp_path / "media"
    first_transport = _fake_selected_transport(vte, cohort, payload=b"scale-media")
    module.run_scale(
        csv_path=csv_path,
        download_root=media_root,
        manifest_output=tmp_path / "manifest-1.jsonl",
        decision_output=tmp_path / "decisions-1.jsonl",
        transport=first_transport,
        validator=_scale_pass_validator(),
    )
    reuse_transport = _FakeVTETransport({})
    module.run_scale(
        csv_path=csv_path,
        download_root=media_root,
        manifest_output=tmp_path / "manifest-2.jsonl",
        decision_output=tmp_path / "decisions-2.jsonl",
        transport=reuse_transport,
        validator=_scale_pass_validator(),
    )
    assert reuse_transport.requested == []

    first_input = media_root / cohort[0][0].input_path
    first_input.write_bytes(b"tampered")
    with pytest.raises(vte.VTEContractError, match="current media bytes"):
        module.run_scale(
            csv_path=csv_path,
            download_root=media_root,
            manifest_output=tmp_path / "manifest-3.jsonl",
            decision_output=tmp_path / "decisions-3.jsonl",
            transport=_FakeVTETransport({}),
            validator=_scale_pass_validator(),
        )


def test_prepare_vte_scale_propagates_missing_media_tool_as_environment_block(tmp_path):
    from pipeline.media import MediaToolUnavailable

    module = _load_prepare_vte_scale_module()
    vte, csv_path, cohort = _prepare_vte_scale_inputs(tmp_path)

    def unavailable(*_):
        raise MediaToolUnavailable("ffmpeg and ffprobe are required")

    with pytest.raises(MediaToolUnavailable, match="ffmpeg and ffprobe"):
        module.run_scale(
            csv_path=csv_path,
            download_root=tmp_path / "media",
            manifest_output=tmp_path / "manifest.jsonl",
            decision_output=tmp_path / "decisions.jsonl",
            transport=_fake_selected_transport(vte, cohort, payload=b"scale-media"),
            validator=unavailable,
        )


def test_vte_download_manifest_rejects_unreviewed_or_nondiverse_visual_bytes(tmp_path, monkeypatch):
    vte = _vte_module()
    selected = _selected_vte_records(tmp_path)
    receipts = vte.download_selected_assets(
        selected, tmp_path / "downloads", _fake_selected_transport(vte, selected)
    )
    monkeypatch.setattr(vte, "VTE_REVIEWED_VISUAL_PROFILES", {})
    with pytest.raises(vte.VTEContractError, match="no reviewed visual"):
        vte.downloaded_metadata_rows(selected, receipts)

    profiles = _fake_visual_profiles(selected)
    for profile in profiles.values():
        profile["scene"] = "same scene"
    monkeypatch.setattr(vte, "VTE_REVIEWED_VISUAL_PROFILES", profiles)
    with pytest.raises(vte.VTEContractError, match="distinct scene"):
        vte.downloaded_metadata_rows(selected, receipts)


def test_vte_validated_manifest_binds_the_actual_fallback_selection(tmp_path, monkeypatch):
    vte = _vte_module()
    from pipeline.media import MediaDecision, Quality
    records = vte.load_vte_csv(
        _write_vte_validation_csv(
            tmp_path,
            [
                _vte_row("00001", "a", "short"),
                _vte_row("00002", "b", "tiny"),
                _vte_row("00003", "c", "medium text"),
                _vte_row("00004", "d", "a deliberately long target text"),
            ],
        )
    )
    cohort = vte.ranked_download_cohort(records)
    root = tmp_path / "downloads"
    vte.download_selected_assets(cohort, root, _fake_selected_transport(vte, cohort))
    first_short = vte.ranked_candidates(records)["short"][0].source_id

    media_sha = hashlib.sha256(b"media").hexdigest()

    def validator(input_path, *_):
        if Path(input_path).parts[-2] == first_short:
            return MediaDecision(Quality.FAIL, ("DECODE_FAILED",), media_sha, media_sha, media_sha, None, None, None)
        facts = _aligned_facts()
        return MediaDecision(Quality.PASS, (), media_sha, media_sha, media_sha, facts, facts, facts)

    validation = vte.validate_ranked_candidates(records, root, validator=validator)
    monkeypatch.setattr(
        vte, "VTE_REVIEWED_VISUAL_PROFILES", _fake_visual_profiles(validation.selected)
    )
    rows = vte.validated_metadata_rows(validation, root)

    assert [row["source_id"] for row in rows] == [record.source_id for record, _ in validation.selected]
    assert rows[0]["source_id"] != first_short
    assert all(row["license"] == config.VTE_LICENSE for row in rows)
    assert all(set(row["downloaded_assets"]) == {"input", "target", "mask"} for row in rows)

    selected_input = root / validation.selected[0][0].input_path
    selected_input.write_bytes(b"tampered")
    with pytest.raises(vte.VTEContractError, match="current media bytes"):
        vte.validated_metadata_rows(validation, root)


def test_prepare_vte_cli_fails_without_traceback_for_bad_csv_or_invalid_output_parent(tmp_path):
    command_prefix = [
        sys.executable,
        str(TASK_ROOT / "scripts" / "prepare_vte_bench_demo.py"),
        "--csv",
    ]
    invalid_utf8 = tmp_path / "invalid-utf8.csv"
    invalid_utf8.write_bytes(b"video,prompt\xff\n")
    bad_csv = subprocess.run(
        command_prefix + [str(invalid_utf8), "--output", str(tmp_path / "bad.jsonl"), "--metadata-only"],
        capture_output=True,
        text=True,
    )
    assert bad_csv.returncode != 0
    assert "Traceback" not in bad_csv.stderr

    valid_csv = tmp_path / "valid.csv"
    _write_vte_csv(
        valid_csv,
        [
            _vte_row("00001", "s1", "short"),
            _vte_row("00002", "s2", "medium text"),
            _vte_row("00003", "s3", "this target text is deliberately long"),
        ],
    )
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("fixture", encoding="utf-8")
    bad_output = subprocess.run(
        command_prefix + [str(valid_csv), "--output", str(parent_file / "manifest.jsonl"), "--metadata-only"],
        capture_output=True,
        text=True,
    )
    assert bad_output.returncode != 0
    assert "Traceback" not in bad_output.stderr


def test_sample_id_is_one_based_and_stable():
    assert sample_id(1) == "Task_276_video_scene_text_replacement_000000001"
    assert sample_id(230).endswith("000000230")


def _record(identifier: str = "0000001_00000") -> dict:
    return {
        "id": identifier,
        "file_name": f"original_videos/{identifier}.mp4",
        "edited_video": f"edited_videos/{identifier}.mp4",
        "mask_video": f"masks/{identifier}.mp4",
        "source_text": "ATP",
        "target_text": "NAD",
        "instruction": (
            'Replace the visible text content "ATP" with the literal text content "NAD"; '
            "preserve all other visual content, motion, and timing."
        ),
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_manifest_is_sorted_and_numbered(tmp_path):
    path = tmp_path / "manifest.jsonl"
    _write_jsonl(path, [_record("0000010_00000"), _record(), _record("0000002_00000")])
    records = load_manifest(path, expected_count=3)
    assert [record["id"] for record in records] == [
        "0000001_00000",
        "0000002_00000",
        "0000010_00000",
    ]
    assert records[0]["source_text"] == "ATP"
    assert [record["ordinal"] for record in records] == [1, 2, 3]


def test_upstream_manifest_instruction_is_exactly_normalized(tmp_path):
    path = tmp_path / "metadata.jsonl"
    row = _record()
    row["instruction"] = "Change ATP to NAD; preserve everything else."
    _write_jsonl(path, [row])

    records = load_manifest(path, expected_count=1, normalize_upstream_instruction=True)

    assert records[0]["instruction"] == (
        'Replace the visible text content "ATP" with the literal text content "NAD"; '
        "preserve all other visual content, motion, and timing."
    )


def test_upstream_manifest_rejects_noncanonical_instruction(tmp_path):
    path = tmp_path / "metadata.jsonl"
    row = _record()
    row["instruction"] = "Change something."
    _write_jsonl(path, [row])

    with pytest.raises(SourceContractError, match="upstream instruction mismatch"):
        load_manifest(path, expected_count=1, normalize_upstream_instruction=True)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: rows.append(dict(rows[0])), "duplicate id"),
        (lambda rows: rows[0].update(file_name="eval/original.mp4"), "original_videos/"),
        (lambda rows: rows[0].pop("edited_video"), "missing fields"),
        (lambda rows: rows[0].update(mask_video="/tmp/mask.mp4"), "relative path"),
        (lambda rows: rows[0].update(file_name="original_videos/../bad.mp4"), "parent traversal"),
        (lambda rows: rows[0].update(edited_video="edited_videos/wrong.mp4"), "must match id"),
        (lambda rows: rows[0].update(instruction="Do something else"), "canonical instruction"),
    ],
)
def test_manifest_rejects_invalid_records(tmp_path, mutate, message):
    rows = [_record()]
    mutate(rows)
    path = tmp_path / "manifest.jsonl"
    _write_jsonl(path, rows)
    with pytest.raises(SourceContractError, match=message):
        load_manifest(path, expected_count=len(rows))


def test_manifest_rejects_unexpected_count(tmp_path):
    path = tmp_path / "manifest.jsonl"
    _write_jsonl(path, [_record()])
    with pytest.raises(SourceContractError, match="expected 2 records"):
        load_manifest(path, expected_count=2)


def _valid_probe() -> MediaProbe:
    return MediaProbe(1280, 720, Fraction(24, 1), 120, False)


def test_media_triplet_accepts_exact_contract():
    probe = _valid_probe()
    validate_triplet(probe, probe, probe, mask_nonempty=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [("width", 1279), ("height", 719), ("fps", Fraction(25, 1)), ("frames", 119)],
)
def test_media_triplet_rejects_geometry_or_timing(field, value):
    probe = _valid_probe()
    with pytest.raises(MediaContractError, match=field):
        validate_triplet(replace(probe, **{field: value}), probe, probe, mask_nonempty=True)


def test_media_triplet_rejects_audio():
    probe = _valid_probe()
    with pytest.raises(MediaContractError, match="audio"):
        validate_triplet(replace(probe, has_audio=True), probe, probe, mask_nonempty=True)


def test_media_triplet_rejects_empty_mask():
    probe = _valid_probe()
    with pytest.raises(MediaContractError, match="mask"):
        validate_triplet(probe, probe, probe, mask_nonempty=False)


def test_prompt_and_optional_are_exact():
    record = _record("0000007_00000") | {"mask_sha256": "a" * 64}
    assert prompt_for(record) == (
        'Replace the visible text content "ATP" with the literal text content "NAD"; '
        "preserve all other visual content, motion, and timing."
    )
    assert optional_for(record) == {
        "source_kind": "vitex",
        "source_id": "0000007_00000",
        "source_text": "ATP",
        "target_text": "NAD",
        "mask_sha256": "a" * 64,
        "upstream_revision": config.HF_REVISION,
        "license": config.VITEX_LICENSE,
        "target_provenance": config.VITEX_TARGET_PROVENANCE,
    }


def test_metadata_binds_raw_uri_and_logical_identity():
    record = _record("0000007_00000") | {"mask_sha256": "a" * 64, "ordinal": 1}
    commit = "1" * 40
    metadata = metadata_for(record, commit)
    assert metadata["sample_id"] == sample_id(1)
    assert metadata["source"]["uri"].endswith("train/original_videos/0000007_00000.mp4")
    original_fingerprint = metadata["identity"]["sample_fingerprint"]
    changed = metadata_for(record | {"target_text": "NEW"}, commit)
    assert changed["identity"]["sample_fingerprint"] != original_fingerprint


def test_metadata_for_vte_uses_source_neutral_pipeline_and_vte_provenance():
    record = {
        "ordinal": 231,
        "source_kind": "vte-bench",
        "source_id": "37",
        "dataset_name": "VTE-Bench",
        "split": "Synth",
        "source_text": "apple",
        "target_text": "orange",
        "revision": config.VTE_REVISION,
        "license": config.VTE_LICENSE,
        "target_provenance": config.VTE_TARGET_PROVENANCE,
        "mask_sha256": "a" * 64,
        "input_path": "Synth/37/src.mp4",
        "target_path": "Synth/37/tgt.mp4",
        "mask_path": "Synth/37/mask.mp4",
        "input_sha256": "b" * 64,
        "target_sha256": "c" * 64,
        "media": {
            "input": {"width": 832, "height": 480, "fps": "16", "num_frames": 49},
            "target": {"width": 832, "height": 480, "fps": "16", "num_frames": 49},
        },
    }

    metadata = metadata_for(record, "d" * 40)

    assert metadata["sample_id"].endswith("000000231")
    assert metadata["source"]["dataset"] == "VTE-Bench"
    assert metadata["optional"]["source_kind"] == "vte-bench"
    assert metadata["optional"]["license"] == "Apache-2.0"
    assert metadata["optional"]["target_provenance"] == "upstream-published-paired-video"
    assert metadata["pipeline"] == {
        "name": "task276-paired-scene-text-replacement",
        "version": "0.2.0",
        "commit": "d" * 40,
    }


def test_prompt_treats_noun_like_values_as_literal_visible_text():
    assert prompt_for({"source_text": "apple", "target_text": "orange"}) == (
        'Replace the visible text content "apple" with the literal text content "orange"; '
        "preserve all other visual content, motion, and timing."
    )


def test_generate_is_first_n_resumable_and_fail_closed(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    records = []
    for ordinal, identifier in enumerate(("0000001_00000", "0000002_00000"), 1):
        record = _record(identifier) | {"ordinal": ordinal}
        for field, payload in (
            ("file_name", f"input-{ordinal}".encode()),
            ("edited_video", f"target-{ordinal}".encode()),
            ("mask_video", f"mask-{ordinal}".encode()),
        ):
            path = raw / "train" / record[field]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        record |= {
            "input_sha256": hashlib.sha256(f"input-{ordinal}".encode()).hexdigest(),
            "target_sha256": hashlib.sha256(f"target-{ordinal}".encode()).hexdigest(),
            "mask_sha256": hashlib.sha256(f"mask-{ordinal}".encode()).hexdigest(),
        }
        records.append(record)
    monkeypatch.setattr("pipeline.pipeline.mask_nonzero_counts", lambda _: [1] * 120)
    monkeypatch.setattr("pipeline.pipeline.probe_video", lambda _: _valid_probe())
    output = tmp_path / "output"
    commit = "1" * 40
    assert generate(records, raw, output, commit, num_samples=1) == {
        "selected": 1,
        "processed": 1,
        "skipped": 0,
    }
    assert generate(records, raw, output, commit, num_samples=1) == {
        "selected": 1,
        "processed": 0,
        "skipped": 1,
    }
    sample = output / sample_id(1)
    assert {path.name for path in sample.iterdir()} == {
        "input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"
    }
    (sample / "prompt.txt").write_text("corrupt\n")
    with pytest.raises(ValueError, match="Prompt collision"):
        generate(records, raw, output, commit, num_samples=1)


def test_generate_rejects_raw_and_existing_sample_symlinks(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    record = _record("0000001_00000") | {"ordinal": 1}
    payloads = {
        "file_name": b"input",
        "edited_video": b"target",
        "mask_video": b"mask",
    }
    for field, payload in payloads.items():
        path = raw / "train" / record[field]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        record[{"file_name": "input_sha256", "edited_video": "target_sha256", "mask_video": "mask_sha256"}[field]] = hashlib.sha256(payload).hexdigest()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"input")
    input_path = raw / "train" / record["file_name"]
    input_path.unlink()
    input_path.symlink_to(outside)
    monkeypatch.setattr("pipeline.pipeline.mask_nonzero_counts", lambda _: [1])
    monkeypatch.setattr("pipeline.pipeline.probe_video", lambda _: _valid_probe())
    with pytest.raises(ValueError, match="symlink"):
        generate([record], raw, tmp_path / "output", "1" * 40)

    input_path.unlink()
    input_path.write_bytes(b"input")
    output = tmp_path / "output"
    generate([record], raw, output, "1" * 40)
    prompt = output / sample_id(1) / "prompt.txt"
    prompt_payload = tmp_path / "prompt.txt"
    prompt_payload.write_text(prompt.read_text(encoding="utf-8"), encoding="utf-8")
    prompt.unlink()
    prompt.symlink_to(prompt_payload)
    with pytest.raises(ValueError, match="symlink"):
        generate([record], raw, output, "1" * 40)


def test_generate_mixed_vitex_and_vte_fixture_is_four_file_and_resumable(tmp_path, monkeypatch):
    from pipeline.media import MediaDecision, Quality

    raw = tmp_path / "raw"
    vitex = _record("0000001_00000") | {
        "ordinal": 1,
        "source_kind": "vitex",
        "source_id": "0000001_00000",
    }
    for field, payload in (
        ("file_name", b"vitex-input"),
        ("edited_video", b"vitex-target"),
        ("mask_video", b"vitex-mask"),
    ):
        path = raw / "train" / vitex[field]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    vitex |= {
        "input_sha256": hashlib.sha256(b"vitex-input").hexdigest(),
        "target_sha256": hashlib.sha256(b"vitex-target").hexdigest(),
        "mask_sha256": hashlib.sha256(b"vitex-mask").hexdigest(),
    }

    facts = _aligned_facts()
    vte = {
        "ordinal": 231,
        "source_kind": "vte-bench",
        "source_id": "37",
        "dataset_name": "VTE-Bench",
        "split": "Synth",
        "source_text": "apple",
        "target_text": "orange",
        "revision": config.VTE_REVISION,
        "license": config.VTE_LICENSE,
        "target_provenance": config.VTE_TARGET_PROVENANCE,
        "input_path": "Synth/37/src.mp4",
        "target_path": "Synth/37/tgt.mp4",
        "mask_path": "Synth/37/mask.mp4",
        "media": {
            "input": facts.record(),
            "target": facts.record(),
            "mask": facts.record(),
        },
    }
    for field, payload in (
        ("input_path", b"vte-input"),
        ("target_path", b"vte-target"),
        ("mask_path", b"vte-mask"),
    ):
        path = raw / vte[field]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        vte[field.replace("_path", "_sha256")] = hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr("pipeline.pipeline.mask_nonzero_counts", lambda _: [1] * 120)
    monkeypatch.setattr("pipeline.pipeline.probe_video", lambda _: _valid_probe())

    def validate_vte(input_path, target_path, mask_path, *_):
        return MediaDecision(
            Quality.PASS,
            (),
            hashlib.sha256(input_path.read_bytes()).hexdigest(),
            hashlib.sha256(target_path.read_bytes()).hexdigest(),
            hashlib.sha256(mask_path.read_bytes()).hexdigest(),
            facts,
            facts,
            facts,
        )

    monkeypatch.setattr("pipeline.pipeline.validate_aligned_pair", validate_vte)
    output = tmp_path / "output"
    commit = "1" * 40
    assert generate([vitex, vte], raw, output, commit) == {
        "selected": 2,
        "processed": 2,
        "skipped": 0,
    }
    assert generate([vitex, vte], raw, output, commit) == {
        "selected": 2,
        "processed": 0,
        "skipped": 2,
    }
    for ordinal in (1, 231):
        assert {path.name for path in (output / sample_id(ordinal)).iterdir()} == {
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        }


def test_load_unified_manifest_requires_exact_330_rows_and_source_boundary(tmp_path):
    from pipeline.source import load_unified_manifest

    rows = []
    for ordinal in range(1, 231):
        identifier = f"vitex-{ordinal:03d}"
        rows.append(
            _record(identifier)
            | {
                "ordinal": ordinal,
                "source_kind": "vitex",
                "source_id": identifier,
                "input_sha256": "a" * 64,
                "target_sha256": "b" * 64,
                "mask_sha256": "c" * 64,
            }
        )
    facts = _aligned_facts().record()
    for ordinal in range(231, 331):
        source_id = str(ordinal - 230)
        paths = {
            "input": f"Synth/{source_id}/src.mp4",
            "target": f"Synth/{source_id}/tgt.mp4",
            "mask": f"Synth/{source_id}/mask.mp4",
        }
        hashes = {"input": "d" * 64, "target": "e" * 64, "mask": "f" * 64}
        media = {"input": facts, "target": facts, "mask": facts}
        target_text = f"target-{source_id}"
        selector_digest = hashlib.sha256(
            "\0".join(
                (config.VTE_REVISION, source_id, f"source-{source_id}", target_text)
            ).encode()
        ).hexdigest()
        decision = {
            "source_id": source_id,
            "stratum": "short" if len(target_text) <= 8 else "medium",
            "selector_digest": selector_digest,
            "input_sha256": hashes["input"],
            "target_sha256": hashes["target"],
            "mask_sha256": hashes["mask"],
            "media": media,
            "result": "PASS",
            "reason_codes": [],
        }
        decision["decision_digest"] = hashlib.sha256(
            json.dumps(decision, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        rows.append(
            {
                "ordinal": ordinal,
                "source_kind": "vte-bench",
                "source_id": source_id,
                "dataset_name": "VTE-Bench",
                "dataset_id": config.VTE_DATASET_ID,
                "split": "Synth",
                "source_text": f"source-{source_id}",
                "target_text": target_text,
                "upstream_prompt": f"Replace source-{source_id} with target-{source_id}.",
                "revision": config.VTE_REVISION,
                "license": config.VTE_LICENSE,
                "target_provenance": config.VTE_TARGET_PROVENANCE,
                "input_path": paths["input"],
                "target_path": paths["target"],
                "mask_path": paths["mask"],
                "reference_image_path": f"Synth/{source_id}/tgt_content.png",
                "style_image_path": f"Synth/{source_id}/src_style.png",
                "input_byte_size": 10,
                "target_byte_size": 11,
                "mask_byte_size": 12,
                "input_sha256": hashes["input"],
                "target_sha256": hashes["target"],
                "mask_sha256": hashes["mask"],
                "assets": {
                    role: {
                        "logical_path": paths[role],
                        "byte_size": 10 + index,
                        "sha256": hashes[role],
                    }
                    for index, role in enumerate(("input", "target", "mask"))
                },
                "media": media,
                "media_decision": decision,
                "media_decision_digest": decision["decision_digest"],
            }
        )
    manifest = tmp_path / "unified.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )

    loaded = load_unified_manifest(manifest)

    assert len(loaded) == 330
    assert loaded[229]["source_kind"] == "vitex"
    assert loaded[230]["source_kind"] == "vte-bench"
    rows[230].pop("source_kind")
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(SourceContractError, match="source_kind"):
        load_unified_manifest(manifest)
    rows[230]["source_kind"] = "vte-bench"
    rows[230]["revision"] = "wrong"
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(SourceContractError, match="pinned contract"):
        load_unified_manifest(manifest)
    rows[230]["revision"] = config.VTE_REVISION
    rows[230]["input_path"] = "Synth/999/src.mp4"
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(SourceContractError, match="exact VTE layout"):
        load_unified_manifest(manifest)
    rows[230]["input_path"] = "Synth/1/src.mp4"
    assets = rows[230].pop("assets")
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(SourceContractError, match="missing VTE fields"):
        load_unified_manifest(manifest)
    rows[230]["assets"] = assets
    rows[230]["media_decision_digest"] = "9" * 64
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(SourceContractError, match="decision digest"):
        load_unified_manifest(manifest)
    rows[230]["media_decision_digest"] = rows[230]["media_decision"]["decision_digest"]
    rows[230]["media_decision"]["selector_digest"] = "8" * 64
    rows[230]["media_decision"]["decision_digest"] = hashlib.sha256(
        json.dumps(
            {key: value for key, value in rows[230]["media_decision"].items() if key != "decision_digest"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    rows[230]["media_decision_digest"] = rows[230]["media_decision"]["decision_digest"]
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(SourceContractError, match="selector digest"):
        load_unified_manifest(manifest)


def test_scale_audit_reports_complete_330_sample_identity(tmp_path, monkeypatch):
    from pipeline.scale_audit import audit_scale

    output = tmp_path / "output"
    commit = "1" * 40
    facts = _aligned_facts().record()
    records = []
    for ordinal in range(1, 331):
        input_payload = f"input-{ordinal}".encode()
        target_payload = f"target-{ordinal}".encode()
        if ordinal <= 230:
            identifier = f"vitex-{ordinal:03d}"
            record = _record(identifier) | {
                "ordinal": ordinal,
                "source_kind": "vitex",
                "source_id": identifier,
            }
        else:
            source_id = str(ordinal - 230)
            record = {
                "ordinal": ordinal,
                "source_kind": "vte-bench",
                "source_id": source_id,
                "dataset_name": "VTE-Bench",
                "split": "Synth",
                "source_text": f"source-{source_id}",
                "target_text": f"target-{source_id}",
                "revision": config.VTE_REVISION,
                "license": config.VTE_LICENSE,
                "target_provenance": config.VTE_TARGET_PROVENANCE,
                "input_path": f"Synth/{source_id}/src.mp4",
                "target_path": f"Synth/{source_id}/tgt.mp4",
                "mask_path": f"Synth/{source_id}/mask.mp4",
                "media": {"input": facts, "target": facts, "mask": facts},
            }
        record |= {
            "input_sha256": hashlib.sha256(input_payload).hexdigest(),
            "target_sha256": hashlib.sha256(target_payload).hexdigest(),
            "mask_sha256": hashlib.sha256(f"mask-{ordinal}".encode()).hexdigest(),
        }
        records.append(record)
        destination = output / sample_id(ordinal)
        destination.mkdir(parents=True)
        (destination / "input_video.mp4").write_bytes(input_payload)
        (destination / "target_video.mp4").write_bytes(target_payload)
        (destination / "prompt.txt").write_text(prompt_for(record) + "\n", encoding="utf-8")
        (destination / "metadata.json").write_text(
            json.dumps(metadata_for(record, commit), ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def fake_probe(path):
        ordinal = int(path.parent.name.rsplit("_", 1)[1])
        if ordinal <= 230:
            return _valid_probe()
        return MediaProbe(64, 48, Fraction(10, 1), 10, False)

    monkeypatch.setattr("pipeline.scale_audit.probe_video", fake_probe)
    report = audit_scale(output, records, commit)

    assert report["sample_count"] == 330
    assert report["source_counts"] == {"vitex": 230, "vte-bench": 100}
    assert report["object_count"] == 1320
    assert report["duplicate_sample_ids"] == []
    assert report["duplicate_fingerprints"] == []
    assert report["result"] == "PASS"
    assert len(report["report_sha256"]) == 64
    prompt = output / sample_id(1) / "prompt.txt"
    prompt_text = prompt.read_text(encoding="utf-8")
    outside_prompt = tmp_path / "outside-prompt.txt"
    outside_prompt.write_text(prompt_text, encoding="utf-8")
    prompt.unlink()
    prompt.symlink_to(outside_prompt)
    with pytest.raises(ValueError, match="symlink"):
        audit_scale(output, records, commit)
    prompt.unlink()
    prompt.write_text(prompt_text, encoding="utf-8")
    (output / sample_id(1) / "input_video.mp4").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Input hash mismatch"):
        audit_scale(output, records, commit)


def test_gate_b_scale_selection_is_cross_source_risk_stratified_and_byte_bound():
    from pipeline.scale_audit import select_gate_b_scale_records

    text_pairs = (
        ("alphabet", "x"),
        ("a", "medium target"),
        ("tiny", "this target text is deliberately long"),
        ("source", "layout risk"),
    )
    records = []
    profiles = {}
    for source_index, source_kind in enumerate(("vitex", "vte-bench")):
        for index, (source_text, target_text) in enumerate(text_pairs):
            source_id = f"{source_index + 1}{index + 1}"
            digest = hashlib.sha256(f"{source_kind}-{source_id}".encode()).hexdigest()
            record = {
                "ordinal": source_index * 230 + index + 1,
                "source_kind": source_kind,
                "source_id": source_id,
                "source_text": source_text,
                "target_text": target_text,
                "input_sha256": digest,
            }
            profile = {
                "scene": f"scene-{source_kind}-{index}",
                "motion": f"motion-{source_kind}-{index}",
                "text_layout": f"layout-{source_kind}-{index}",
                "style": f"style-{source_kind}-{index}",
            }
            if source_kind == "vitex":
                record["gate_b_profile"] = profile
            else:
                profiles[(source_id, digest)] = profile
            records.append(record)

    selected = select_gate_b_scale_records(records, profiles)

    assert len(selected) == 8
    assert {kind: sum(row["source_kind"] == kind for row in selected) for kind in ("vitex", "vte-bench")} == {
        "vitex": 4,
        "vte-bench": 4,
    }
    assert {row["text_length_risk"] for row in selected} == {"short", "medium", "long"}
    assert all(row["source_text"] != row["target_text"] for row in selected)
    assert all(len(row["input_sha256"]) == 64 for row in selected)
    for dimension in ("scene", "motion", "text_layout", "style"):
        assert len({row["visual_profile"][dimension] for row in selected}) == 8
    missing_profile = dict(profiles)
    missing_profile.pop(next(iter(missing_profile)))
    with pytest.raises(ValueError, match="byte-bound visual profile"):
        select_gate_b_scale_records(records, missing_profile)
    duplicate_profiles = {
        key: dict(profile, scene="duplicate-scene") for key, profile in profiles.items()
    }
    with pytest.raises(ValueError, match="distinct scene"):
        select_gate_b_scale_records(records, duplicate_profiles)

    from pipeline import scale_audit

    fallback_records = list(records)
    alternate = dict(
        next(row for row in records if row["source_kind"] == "vte-bench" and len(row["target_text"]) <= 8),
        ordinal=239,
        source_id="99",
        input_sha256=hashlib.sha256(b"reviewed-fallback").hexdigest(),
    )
    fallback_records.append(alternate)
    fallback_profiles = dict(profiles)
    fallback_profiles[(alternate["source_id"], alternate["input_sha256"])] = {
        "scene": "scene-vte-fallback",
        "motion": "motion-vte-fallback",
        "text_layout": "layout-vte-fallback",
        "style": "style-vte-fallback",
    }
    short_vte = [
        row
        for row in fallback_records
        if row["source_kind"] == "vte-bench" and len(row["target_text"]) <= 8
    ]
    unreviewed_first = min(short_vte, key=scale_audit._selection_key)
    fallback_profiles.pop((unreviewed_first["source_id"], unreviewed_first["input_sha256"]))
    fallback_selected = select_gate_b_scale_records(fallback_records, fallback_profiles)
    assert any(row["source_id"] == alternate["source_id"] for row in fallback_selected) != (
        unreviewed_first["source_id"] == alternate["source_id"]
    )


@pytest.mark.parametrize("script", ["prepare_manifest.py", "prepare_vte_bench_demo.py", "prepare_vte_bench_scale.py", "generate.py", "audit_samples.py", "audit_scale.py"])
def test_cli_entrypoints_load_independently(script, tmp_path):
    result = subprocess.run(
        [sys.executable, str(TASK_ROOT / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
