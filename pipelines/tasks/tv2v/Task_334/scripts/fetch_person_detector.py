#!/usr/bin/env python3
"""Fetch the exact public YOLOX-Nano dependency and verify its pinned digest."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import urllib.request
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PIPELINE_ROOT / "src" / "pipeline" / "config.py"
CONFIG_SPEC = importlib.util.spec_from_file_location("task334_config", CONFIG_PATH)
if CONFIG_SPEC is None or CONFIG_SPEC.loader is None:
    raise RuntimeError(f"could not load Task_334 config: {CONFIG_PATH}")
CONFIG = importlib.util.module_from_spec(CONFIG_SPEC)
CONFIG_SPEC.loader.exec_module(CONFIG)
PERSON_DETECTOR_SHA256 = CONFIG.PERSON_DETECTOR_SHA256
PERSON_DETECTOR_URL = CONFIG.PERSON_DETECTOR_URL
PIPELINE_VERSION = CONFIG.PIPELINE_VERSION


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PIPELINE_ROOT / "models" / f"yolox_nano_{PERSON_DETECTOR_SHA256}.onnx",
    )
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        if sha256(destination) != PERSON_DETECTOR_SHA256:
            raise ValueError(f"existing detector has the wrong digest: {destination}")
        print(f"detector already verified: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial")
    if temporary.exists():
        temporary.unlink()
    request = urllib.request.Request(
        PERSON_DETECTOR_URL,
        headers={
            "User-Agent": f"Task_334-pinned-dependency-fetch/{PIPELINE_VERSION}"
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as source, temporary.open(
            "xb"
        ) as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        observed = sha256(temporary)
        if observed != PERSON_DETECTOR_SHA256:
            raise ValueError(
                f"downloaded detector digest mismatch: observed {observed}"
            )
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"detector verified: path={destination} " f"sha256={PERSON_DETECTOR_SHA256}")


if __name__ == "__main__":
    main()
