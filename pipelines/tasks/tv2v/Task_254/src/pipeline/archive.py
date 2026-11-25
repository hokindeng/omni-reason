"""Safe extraction for version-bound official ARKitScenes ZIP archives."""

from __future__ import annotations

import shutil
import stat
import zipfile
from pathlib import Path


def extract_zip_safely(
    archive_path: str | Path,
    destination: str | Path,
    *,
    maximum_uncompressed_bytes: int = 8 * 1024 * 1024 * 1024,
) -> None:
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        total = sum(info.file_size for info in infos if not info.is_dir())
        if total <= 0 or total > maximum_uncompressed_bytes:
            raise ValueError("ZIP uncompressed size is outside the safety limit")
        for info in infos:
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"ZIP symlink is forbidden: {info.filename}")
            target = (root / info.filename).resolve()
            if target != resolved_root and resolved_root not in target.parents:
                raise ValueError(f"ZIP path escapes destination: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
