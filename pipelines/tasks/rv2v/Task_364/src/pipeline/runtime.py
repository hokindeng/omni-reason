"""Fail-closed formal runtime checks and executable identity."""

from __future__ import annotations

import hashlib
import importlib.metadata
import subprocess
import sys
from pathlib import Path


EXPECTED_DISTRIBUTIONS = {
    "boto3": "1.40.1",
    "botocore": "1.40.76",
    "imageio-ffmpeg": "0.6.0",
    "jmespath": "1.1.0",
    "Pillow": "11.3.0",
    "python-dateutil": "2.9.0.post0",
    "s3transfer": "0.13.1",
    "six": "1.17.0",
    "urllib3": "2.7.0",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_pinned_runtime() -> dict[str, object]:
    """Reject formal work unless every declared distribution is exact."""

    observed: dict[str, str] = {}
    mismatches: list[str] = []
    for distribution, expected in EXPECTED_DISTRIBUTIONS.items():
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        observed[distribution] = actual
        if actual != expected:
            mismatches.append(f"{distribution}=={actual} (expected {expected})")
    if mismatches:
        raise RuntimeError(
            "formal runtime differs from requirements.txt: " + ", ".join(mismatches)
        )

    import imageio_ffmpeg

    executable = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not executable.is_file():
        raise RuntimeError(f"imageio-ffmpeg executable missing: {executable}")
    version = subprocess.run(
        [str(executable), "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    return {
        "python": sys.version.split()[0],
        "distributions": observed,
        "ffmpeg_executable": str(executable),
        "ffmpeg_sha256": _sha256_file(executable),
        "ffmpeg_version": version,
    }
