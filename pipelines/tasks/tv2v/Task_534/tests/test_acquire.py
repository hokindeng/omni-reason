from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import acquire_manifest  # noqa: E402


def _fixture(tmp_path: Path) -> tuple[Path, str]:
    revision = "a" * 40
    relative = "test/seed=1/run0001/output.nc"
    payload = b"netcdf-test-payload"
    source = tmp_path / "publisher" / revision / relative
    source.parent.mkdir(parents=True)
    source.write_bytes(payload)
    manifest = {
        "upstream_revision": revision,
        "objects": [{
            "ordinal": 1,
            "relative_path": relative,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, (tmp_path / "publisher").as_uri()


def test_acquire_and_verified_resume(tmp_path: Path) -> None:
    manifest, base_url = _fixture(tmp_path)
    raw = tmp_path / "raw"
    first = acquire_manifest(manifest_path=manifest, raw_root=raw, base_url=base_url)
    second = acquire_manifest(manifest_path=manifest, raw_root=raw, base_url=base_url)
    assert first["downloaded_objects"] == 1
    assert first["verified"] is True
    assert second["downloaded_objects"] == 0
    assert second["resumed_objects"] == 1


def test_existing_mismatch_fails_closed(tmp_path: Path) -> None:
    manifest, base_url = _fixture(tmp_path)
    raw = tmp_path / "raw"
    target = raw / "test/seed=1/run0001/output.nc"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="byte count"):
        acquire_manifest(manifest_path=manifest, raw_root=raw, base_url=base_url)
