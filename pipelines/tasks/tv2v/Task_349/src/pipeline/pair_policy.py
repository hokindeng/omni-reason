"""Fail-closed validation for native ReCo source/target path mappings."""

from __future__ import annotations

from pathlib import PurePosixPath


def valid_pair(family: str, source: str, target: str) -> bool:
    """Return whether a config pair obeys its publisher family convention."""

    source_path = PurePosixPath(source)
    target_path = PurePosixPath(target)
    if (
        source_path.parent.as_posix() != f"{family}/src_videos"
        or target_path.parent.as_posix() != f"{family}/tar_videos"
        or source_path.suffix.lower() != ".mp4"
        or target_path.suffix.lower() != ".mp4"
    ):
        return False
    if family != "style":
        return source_path.name == target_path.name
    return target_path.stem.startswith(f"{source_path.stem}-")
