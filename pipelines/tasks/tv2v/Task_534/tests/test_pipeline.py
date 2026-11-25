from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import compute_sample_fingerprint  # noqa: E402
from src.pipeline import generate_sample  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(path: Path, *, target_multiplier: float = 1.0) -> str:
    time = np.arange(50, dtype=np.int32) * 6
    lat = np.linspace(88.0, -88.0, 8)
    lon = np.arange(16, dtype=np.float64) * 22.5
    yy, xx = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(0, 2 * np.pi, 16), indexing="ij")
    frames = []
    for index in range(50):
        value = 20.0 * np.sin(xx + index / 7.0) * np.cos(yy * np.pi - index / 13.0)
        if index >= 16:
            value *= target_multiplier
        frames.append(value.astype(np.float32))
    with h5py.File(path, "w") as handle:
        handle.create_dataset("time", data=time, maxshape=(None,))
        handle.create_dataset("lat", data=lat)
        handle.create_dataset("lon", data=lon)
        pres = handle.create_dataset("pres", data=np.stack(frames), maxshape=(None, 8, 16))
        pres.attrs["long_name"] = "interface displacement"
        pres.attrs["units"] = "m"
    return _sha256(path)


def _generate(source: Path, digest: str, output: Path) -> Path:
    return generate_sample(
        source_file=source,
        split="test",
        seed=126488,
        run=1,
        sample_number=1,
        output_root=output,
        source_uri=(
            "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
            "Task_534_global_shallow_water_height_anomaly_rollout_forecasting_data-pipeline/"
            "test/seed=126488/run0001/output.nc"
        ),
        source_sha256=digest,
        commit="a" * 40,
    )


def _probe(path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,codec_tag_string,pix_fmt,width,height,nb_read_frames",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)["streams"][0]


def test_real_contract_shape_and_media(tmp_path: Path) -> None:
    source = tmp_path / "output.nc"
    digest = _source(source)
    sample = _generate(source, digest, tmp_path / "generated")
    assert sorted(path.name for path in sample.iterdir()) == [
        "input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4"
    ]
    metadata = json.loads((sample / "metadata.json").read_text())
    assert metadata["media"]["input"]["num_frames"] == 16
    assert metadata["media"]["target"]["num_frames"] == 32
    assert metadata["optional"]["input_source_indices"] == [0, 15]
    assert metadata["optional"]["target_source_indices"] == [16, 47]
    assert metadata["optional"]["source_long_name"] == "interface displacement"
    for role, count in (("input", "16"), ("target", "32")):
        probe = _probe(sample / f"{role}_video.mp4")
        assert probe == {
            "codec_name": "h264", "codec_tag_string": "avc1", "pix_fmt": "yuv420p",
            "width": 768, "height": 432, "nb_read_frames": count,
        }


def test_deterministic_and_validated_zero_write_resume(tmp_path: Path) -> None:
    source = tmp_path / "output.nc"
    digest = _source(source)
    first = _generate(source, digest, tmp_path / "first")
    second = _generate(source, digest, tmp_path / "second")
    for name in ("input_video.mp4", "prompt.txt", "target_video.mp4", "metadata.json"):
        assert _sha256(first / name) == _sha256(second / name)
    before = {path.name: (path.stat().st_mtime_ns, _sha256(path)) for path in first.iterdir()}
    resumed = _generate(source, digest, tmp_path / "first")
    after = {path.name: (path.stat().st_mtime_ns, _sha256(path)) for path in resumed.iterdir()}
    assert resumed == first
    assert after == before


def test_resume_fails_closed_on_existing_sample_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "output.nc"
    digest = _source(source)
    sample = _generate(source, digest, tmp_path / "generated")
    (sample / "prompt.txt").write_text("wrong\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt differs"):
        _generate(source, digest, tmp_path / "generated")


def test_resume_fails_closed_on_extra_file(tmp_path: Path) -> None:
    source = tmp_path / "output.nc"
    digest = _source(source)
    sample = _generate(source, digest, tmp_path / "generated")
    (sample / "unexpected.txt").write_text("unexpected\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly four"):
        _generate(source, digest, tmp_path / "generated")


def test_target_values_do_not_change_input_rendering(tmp_path: Path) -> None:
    source_a = tmp_path / "a.nc"
    source_b = tmp_path / "b.nc"
    digest_a = _source(source_a, target_multiplier=1.0)
    digest_b = _source(source_b, target_multiplier=50.0)
    sample_a = _generate(source_a, digest_a, tmp_path / "a")
    sample_b = _generate(source_b, digest_b, tmp_path / "b")
    assert _sha256(sample_a / "input_video.mp4") == _sha256(sample_b / "input_video.mp4")
    assert _sha256(sample_a / "target_video.mp4") != _sha256(sample_b / "target_video.mp4")


def test_rejects_wrong_source_digest(tmp_path: Path) -> None:
    source = tmp_path / "output.nc"
    _source(source)
    with pytest.raises(ValueError, match="SHA-256"):
        _generate(source, "0" * 64, tmp_path / "generated")


def test_fingerprint_boundary_is_canonical_and_logical(tmp_path: Path) -> None:
    source = tmp_path / "output.nc"
    digest = _source(source)
    sample = _generate(source, digest, tmp_path / "generated")
    metadata = json.loads((sample / "metadata.json").read_text())
    original = compute_sample_fingerprint(metadata)

    reordered = dict(reversed(list(metadata.items())))
    assert compute_sample_fingerprint(reordered) == original

    changed_pipeline = json.loads(json.dumps(metadata))
    changed_pipeline["pipeline"]["version"] = "999.0.0"
    assert compute_sample_fingerprint(changed_pipeline) == original

    changed_source = json.loads(json.dumps(metadata))
    changed_source["source"]["sample_id"] = "test/seed=126488/run0002"
    assert compute_sample_fingerprint(changed_source) != original

    changed_optional = json.loads(json.dumps(metadata))
    changed_optional["optional"]["target_source_indices"] = [17, 48]
    assert compute_sample_fingerprint(changed_optional) != original
