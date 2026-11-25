"""Executable tests for Task 254's deterministic RGB-D renderer."""

from __future__ import annotations

import base64
import hashlib
import http.client
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Self

import numpy as np
import pytest
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

catalog_module = importlib.import_module("src.pipeline.catalog")
config_module = importlib.import_module("src.pipeline.config")
render_module = importlib.import_module("src.pipeline.render")
sample_io_module = importlib.import_module("src.pipeline.sample_io")
storage_module = importlib.import_module("src.pipeline.storage")
archive_module = importlib.import_module("src.pipeline.archive")
run_batch_module = importlib.import_module("scripts.run_batch")
census_module = importlib.import_module("scripts.census_official")
invalid_depth_module = importlib.import_module(
    "scripts.sample_invalid_depth_official"
)
stage_raw_module = importlib.import_module("scripts.stage_raw")


class _FakeS3Client:
    def __init__(self) -> None:
        self.data = b""
        self.metadata: dict[str, str] = {}
        self.checksum = ""

    def put_object(self, **kwargs: object) -> dict[str, str]:
        body = kwargs["Body"]
        self.data = body.read()  # type: ignore[union-attr]
        self.metadata = dict(kwargs["Metadata"])  # type: ignore[arg-type]
        self.checksum = str(kwargs["ChecksumSHA256"])
        return {
            "VersionId": "version-1",
            "ETag": '"etag-1"',
            "ChecksumSHA256": self.checksum,
        }

    def head_object(self, **kwargs: object) -> dict[str, object]:
        return {
            "VersionId": kwargs.get("VersionId", "version-1"),
            "ContentLength": len(self.data),
            "Metadata": self.metadata,
            "ETag": '"etag-1"',
            "ChecksumSHA256": self.checksum,
        }

    def get_object(self, **kwargs: object) -> dict[str, object]:
        return {
            "VersionId": kwargs["VersionId"],
            "Body": io.BytesIO(self.data),
            "ETag": '"etag-1"',
            "ChecksumSHA256": self.checksum,
        }


class _FakeHttpResponse:
    def __init__(
        self,
        data: bytes,
        *,
        headers: dict[str, str],
        fail_incomplete: bool = False,
    ) -> None:
        self.data = data
        self.headers = headers
        self.status = 206
        self.fail_incomplete = fail_incomplete
        self.offset = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        if self.fail_incomplete:
            self.fail_incomplete = False
            raise http.client.IncompleteRead(b"partial", 1)
        if self.offset >= len(self.data):
            return b""
        end = len(self.data) if size < 0 else min(self.offset + size, len(self.data))
        result = self.data[self.offset : end]
        self.offset = end
        return result


def _write_sequence(raw_root: Path, *, frame_count: int = 50) -> tuple[str, str]:
    split = "Training"
    video_id = "12345678"
    frames = raw_root / split / video_id / f"{video_id}_frames"
    rgb_directory = frames / "lowres_wide"
    depth_directory = frames / "lowres_depth"
    intrinsics_directory = frames / "lowres_wide_intrinsics"
    for directory in (rgb_directory, depth_directory, intrinsics_directory):
        directory.mkdir(parents=True)
    for index in range(frame_count):
        stem = f"{video_id}_{index / 10:.3f}"
        rgb = np.full((192, 256, 3), (32 + index) % 200, dtype=np.uint8)
        rgb[..., 1] = 80
        rgb[..., 2] = 160
        depth = np.full((192, 256), 1_000 + index * 10, dtype=np.uint16)
        depth[:8, :8] = 0
        depth[:, 128:] = 8_000
        Image.fromarray(rgb).save(rgb_directory / f"{stem}.png")
        Image.fromarray(depth).save(depth_directory / f"{stem}.png")
        (intrinsics_directory / f"{stem}.pincam").write_text(
            "192 256 200 200 128 96\n", encoding="utf-8"
        )
    return split, video_id


def test_prompt_and_fixed_palette_contract() -> None:
    config = config_module.DEFAULT_CONFIG
    expected_prompt = (
        b"Estimate the depth of every pixel in the video. Output the same video rendered "
        b"as a per-frame depth map using a fixed color scale where warm colors are near "
        b"and cool colors are far, render pixels with no valid depth as black, and keep "
        b"the output aligned frame by frame with the input."
    )
    assert config.prompt.encode("utf-8") == expected_prompt
    depth = np.array([[0, 250, 500, 1_000, 15_000, 20_000]], dtype=np.uint16)
    rendered = render_module.depth_to_pseudocolor(depth)
    assert tuple(rendered[0, 0]) == (0, 0, 0)
    assert tuple(rendered[0, 1]) == config.palette_colors_rgb[0]
    assert tuple(rendered[0, 2]) == config.palette_colors_rgb[1]
    assert tuple(rendered[0, 3]) == config.palette_colors_rgb[2]
    assert tuple(rendered[0, 4]) == config.palette_colors_rgb[-1]
    assert tuple(rendered[0, 5]) == config.palette_colors_rgb[-1]


@pytest.mark.parametrize(
    ("frame_count", "expected_lengths"),
    [
        (49, []),
        (50, [50]),
        (100, [100]),
        (101, [51, 50]),
        (560, [94, 94, 93, 93, 93, 93]),
    ],
)
def test_balanced_segment_ranges(
    frame_count: int, expected_lengths: list[int]
) -> None:
    ranges = catalog_module.balanced_segment_ranges(frame_count)
    assert [end - start for start, end in ranges] == expected_lengths
    assert not ranges or (ranges[0][0] == 0 and ranges[-1][1] == frame_count)


def test_inventory_and_lossless_end_to_end(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    split, video_id = _write_sequence(raw_root)
    row = catalog_module.scan_extracted_sequence(
        raw_root,
        split=split,
        video_id=video_id,
        inspect_all_geometry=True,
    )
    inventory = catalog_module.build_inventory([row], complete_population=False)
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    loaded = catalog_module.load_inventory(inventory_path)
    candidates = catalog_module.catalog(loaded, raw_root=raw_root)
    assert len(candidates) == 1
    candidate = candidates[0]
    commit = "a" * 40
    output_root = tmp_path / "output"
    result = sample_io_module.generate_candidate(
        candidate,
        output_root=output_root,
        commit=commit,
        verify_raw=True,
    )
    assert result["valid"] is True
    assert result["maximum_target_frame_mae"] == 0.0
    assert len(
        result["source_window"]["invalid_depth_fraction"]["per_frame"]
    ) == candidate.num_frames
    sample = output_root / candidate.sample_id
    assert {path.name for path in sample.iterdir()} == sample_io_module.FOUR_FILES
    assert (sample / "prompt.txt").read_bytes() == config_module.PROMPT.encode("utf-8")
    target_probe = sample_io_module.probe_video(sample / "target_video.mp4")
    assert target_probe.pixel_format == "gbrp"
    decoded_target = sample_io_module.decode_rgb(
        sample / "target_video.mp4", probe=target_probe
    )
    assert np.all(decoded_target[:, :8, :8] == 0)
    assert np.any(decoded_target[:, 8:, 8:] != 0)


def test_inventory_digest_rejects_tampering(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    split, video_id = _write_sequence(raw_root)
    row = catalog_module.scan_extracted_sequence(
        raw_root, split=split, video_id=video_id
    )
    inventory = catalog_module.build_inventory([row], complete_population=False)
    inventory["paired_frame_count"] += 1
    with pytest.raises(ValueError, match="digest mismatch"):
        catalog_module.validate_inventory(
            inventory,
            require_complete=False,
            require_raw_identity=False,
        )


def test_versioned_s3_roundtrip_uses_sha256_and_exact_version(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"task-254-storage-test")
    fake = _FakeS3Client()
    store = storage_module.S3Store(client=fake)
    identity = store.put_file_no_overwrite(
        source,
        uri="s3://test-bucket/task254/source.bin",
        content_type="application/octet-stream",
    )
    expected_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    assert identity.version_id == "version-1"
    assert identity.sha256 == expected_sha
    assert fake.checksum == base64.b64encode(bytes.fromhex(expected_sha)).decode()
    destination = tmp_path / "readback.bin"
    observed = store.download_version(
        uri=identity.uri,
        version_id=identity.version_id,
        destination=destination,
        expected_bytes=identity.bytes,
        expected_sha256=identity.sha256,
    )
    assert observed == identity
    assert destination.read_bytes() == source.read_bytes()


def test_safe_zip_extraction_rejects_path_escape(tmp_path: Path) -> None:
    safe_zip = tmp_path / "safe.zip"
    with zipfile.ZipFile(safe_zip, "w") as archive:
        archive.writestr("123/frames/depth.png", b"depth")
    safe_destination = tmp_path / "safe"
    archive_module.extract_zip_safely(safe_zip, safe_destination)
    assert (safe_destination / "123/frames/depth.png").read_bytes() == b"depth"

    unsafe_zip = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe_zip, "w") as archive:
        archive.writestr("../escape.txt", b"forbidden")
    with pytest.raises(ValueError, match="escapes destination"):
        archive_module.extract_zip_safely(unsafe_zip, tmp_path / "unsafe")
    assert not (tmp_path / "escape.txt").exists()


def test_s3_batch_prefixes_fail_closed() -> None:
    run_batch_module._validate_output_prefix(
        "full", run_batch_module.FINAL_PREFIX
    )
    run_batch_module._validate_output_prefix(
        "validation",
        f"{run_batch_module.VALIDATION_ROOT}test-run/payload/",
    )
    with pytest.raises(ValueError, match="canonical Final"):
        run_batch_module._validate_output_prefix(
            "full", f"{run_batch_module.FINAL_PREFIX}runs/test/"
        )
    with pytest.raises(ValueError, match="Validation output"):
        run_batch_module._validate_output_prefix(
            "validation", "s3://__OMNI_TV2V_BUCKET__/final/not-validation/"
        )


def test_formal_readback_directory_uses_canonical_sample_id(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "raw"
    split, video_id = _write_sequence(raw_root)
    row = catalog_module.scan_extracted_sequence(
        raw_root, split=split, video_id=video_id
    )
    inventory = catalog_module.build_inventory([row], complete_population=False)
    candidate = catalog_module.catalog(inventory, raw_root=raw_root)[0]
    destination = run_batch_module._readback_destination(tmp_path, candidate)
    assert destination.name == candidate.sample_id
    assert destination.parent.name == "readback"


def test_http_downloads_retry_incomplete_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"task254-retry"

    census_responses = iter(
        [
            _FakeHttpResponse(
                payload,
                headers={"Content-Range": f"bytes 0-{len(payload) - 1}/{len(payload)}"},
                fail_incomplete=True,
            ),
            _FakeHttpResponse(
                payload,
                headers={"Content-Range": f"bytes 0-{len(payload) - 1}/{len(payload)}"},
            ),
        ]
    )
    monkeypatch.setattr(
        census_module.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: next(census_responses),
    )
    monkeypatch.setattr(census_module.time, "sleep", lambda _seconds: None)
    observed, _headers = census_module._request(
        "https://example.invalid/archive.zip",
        suffix_bytes=len(payload),
        attempts=2,
    )
    assert observed == payload

    range_responses = iter(
        [
            _FakeHttpResponse(payload, headers={}, fail_incomplete=True),
            _FakeHttpResponse(payload, headers={}),
        ]
    )
    monkeypatch.setattr(
        invalid_depth_module.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: next(range_responses),
    )
    monkeypatch.setattr(invalid_depth_module.time, "sleep", lambda _seconds: None)
    assert invalid_depth_module._absolute_range(
        "https://example.invalid/archive.zip",
        start=0,
        end=len(payload) - 1,
        attempts=2,
    ) == payload

    download_responses = iter(
        [
            _FakeHttpResponse(
                payload,
                headers={"Content-Length": str(len(payload)), "ETag": '"etag"'},
                fail_incomplete=True,
            ),
            _FakeHttpResponse(
                payload,
                headers={"Content-Length": str(len(payload)), "ETag": '"etag"'},
            ),
        ]
    )
    monkeypatch.setattr(
        stage_raw_module.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: next(download_responses),
    )
    monkeypatch.setattr(stage_raw_module.time, "sleep", lambda _seconds: None)
    destination = tmp_path / "archive.zip"
    observed_sha256 = stage_raw_module._download_official(
        "https://example.invalid/archive.zip",
        destination,
        expected_bytes=len(payload),
        expected_etag="etag",
        attempts=2,
    )
    assert destination.read_bytes() == payload
    assert observed_sha256 == hashlib.sha256(payload).hexdigest()
