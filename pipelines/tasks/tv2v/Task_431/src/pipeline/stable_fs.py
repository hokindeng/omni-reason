"""Linux directory-descriptor helpers for race-resistant source handling."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path


def _directory_identity(value: os.stat_result) -> tuple[int, int, int]:
    """Return the stable identity fields that directory content changes preserve."""

    return value.st_dev, value.st_ino, value.st_mode


@dataclass
class StableDirectory:
    """One resolved directory held open and rebound to its pathname on demand."""

    canonical_path: Path
    descriptor: int
    identity: tuple[int, int, int]
    label: str

    def assert_path_identity(self) -> None:
        """Reject rename, replacement, or symlink substitution of the directory."""

        try:
            current = self.canonical_path.lstat()
        except OSError as error:
            raise ValueError(f"{self.label} parent changed during verification") from error
        if (
            not stat.S_ISDIR(current.st_mode)
            or stat.S_ISLNK(current.st_mode)
            or _directory_identity(current) != self.identity
            or _directory_identity(os.fstat(self.descriptor)) != self.identity
        ):
            raise ValueError(f"{self.label} parent changed during verification")

    def close(self) -> None:
        if self.descriptor >= 0:
            os.close(self.descriptor)
            self.descriptor = -1

    def __enter__(self) -> "StableDirectory":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


def open_stable_directory(path: Path, label: str) -> StableDirectory:
    """Resolve, identity-check, and open one directory without following its leaf."""

    requested = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory_flag is None:
        raise RuntimeError(
            "Task 431 source verification requires Linux O_NOFOLLOW and O_DIRECTORY"
        )
    try:
        canonical = requested.resolve(strict=True)
        before = canonical.lstat()
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ValueError(f"{label} parent does not exist") from error
    except (OSError, RuntimeError) as error:
        raise ValueError(f"cannot resolve {label} parent") from error
    if not stat.S_ISDIR(before.st_mode) or stat.S_ISLNK(before.st_mode):
        raise ValueError(f"{label} parent must be a regular directory")
    flags = os.O_RDONLY | directory_flag | nofollow | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(canonical, flags)
    except OSError as error:
        raise ValueError(f"{label} parent changed during verification") from error
    stable = StableDirectory(
        canonical_path=canonical,
        descriptor=descriptor,
        identity=_directory_identity(before),
        label=label,
    )
    try:
        stable.assert_path_identity()
        return stable
    except BaseException:
        stable.close()
        raise


def reopen_stable_directory(
    canonical_path: Path,
    expected_identity: tuple[int, int, int],
    label: str,
) -> StableDirectory:
    """Reopen a previously sealed parent and require the same directory inode."""

    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory_flag is None:
        raise RuntimeError(
            "Task 431 source verification requires Linux O_NOFOLLOW and O_DIRECTORY"
        )
    flags = os.O_RDONLY | directory_flag | nofollow | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(canonical_path, flags)
    except OSError as error:
        raise ValueError(f"{label} parent changed during verification") from error
    stable = StableDirectory(
        canonical_path=Path(canonical_path),
        descriptor=descriptor,
        identity=expected_identity,
        label=label,
    )
    try:
        stable.assert_path_identity()
        return stable
    except BaseException:
        stable.close()
        raise
