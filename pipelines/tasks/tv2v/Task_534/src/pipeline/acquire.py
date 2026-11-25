"""Revision-pinned, checksum-verified source acquisition."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import urllib.parse
from pathlib import Path, PurePosixPath
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path, entry: dict[str, Any]) -> None:
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"source byte count mismatch: {path}")
    if _sha256(path) != entry["sha256"]:
        raise ValueError(f"source SHA-256 mismatch: {path}")


def acquire_manifest(
    *,
    manifest_path: Path,
    raw_root: Path,
    base_url: str,
    ordinals: set[int] | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    revision = manifest["upstream_revision"]
    if not isinstance(revision, str) or len(revision) != 40:
        raise ValueError("manifest upstream revision is invalid")
    raw_root.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    resumed = 0
    selected = 0
    selected_bytes = 0
    for entry in manifest["objects"]:
        ordinal = int(entry["ordinal"])
        if ordinals is not None and ordinal not in ordinals:
            continue
        selected += 1
        selected_bytes += int(entry["bytes"])
        relative = PurePosixPath(entry["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("manifest source path escapes Raw root")
        target = raw_root.joinpath(*relative.parts)
        if target.exists():
            _verify(target, entry)
            resumed += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded_path = urllib.parse.quote(str(relative), safe="/=")
        url = f"{base_url.rstrip('/')}/{revision}/{encoded_path}"
        if not url.startswith("file:"):
            url += "?download=true"
        if not url.startswith(("https://", "file://")):
            raise ValueError("source URL must use HTTPS or a local test fixture")
        partial: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{target.name}.", suffix=".partial",
                dir=target.parent, delete=False,
            ) as stream:
                partial = Path(stream.name)
            subprocess.run(
                [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--connect-timeout", "15", "--max-time", "300",
                    "--proto", "=https,file", "--proto-redir", "=https",
                    "--user-agent", "Task534/0.1.0", "--output", str(partial), url,
                ],
                check=True,
            )
            _verify(partial, entry)
            if target.exists():
                raise FileExistsError(target)
            partial.replace(target)
            partial = None
            downloaded += 1
        finally:
            if partial is not None and partial.exists():
                partial.unlink()
    if selected == 0:
        raise ValueError("source selection is empty")
    return {
        "schema": "task534-source-acquisition/1",
        "upstream_revision": revision,
        "selected_objects": selected,
        "selected_bytes": selected_bytes,
        "downloaded_objects": downloaded,
        "resumed_objects": resumed,
        "verified": downloaded + resumed == selected,
    }
