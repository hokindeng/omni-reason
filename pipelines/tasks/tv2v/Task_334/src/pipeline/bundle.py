"""Verification for an approved immutable Task_334 code bundle."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from pathlib import Path

from core.base import resolve_clean_commit

from .config import TASK_NAME

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
TASK_ROOT = (
    "pipelines/not_ready/"
    "Task_334_prompt_guided_single_view_multishot_recinematography_data-pipeline"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ignored(relative: Path) -> bool:
    return (
        "__pycache__" in relative.parts
        or relative.suffix == ".pyc"
        or relative.parts[:1] in (("output",), ("raw",))
    )


def resolve_generation_commit(
    *,
    repository_root: Path,
    pipeline_root: Path,
    immutable_bundle_manifest: Path | None,
) -> str:
    if immutable_bundle_manifest is None:
        return resolve_clean_commit(repository_root)

    manifest = json.loads(immutable_bundle_manifest.read_text(encoding="utf-8"))
    expected_keys = (
        "schema",
        "task_name",
        "task_root",
        "code_commit",
        "task_tree_sha256",
        "archive_name",
        "archive_sha256",
        "files",
    )
    if tuple(manifest) != expected_keys:
        raise ValueError("immutable bundle manifest keys are not canonical")
    if (
        manifest["schema"] != "task334-immutable-code-bundle-v1"
        or manifest["task_name"] != TASK_NAME
        or manifest["task_root"] != TASK_ROOT
        or not FULL_COMMIT.fullmatch(str(manifest["code_commit"]))
        or not re.fullmatch(r"[0-9a-f]{64}", str(manifest["task_tree_sha256"]))
        or not re.fullmatch(r"[0-9a-f]{64}", str(manifest["archive_sha256"]))
    ):
        raise ValueError("immutable bundle identity is invalid")
    if not pipeline_root.as_posix().endswith(TASK_ROOT):
        raise ValueError("pipeline path does not match the immutable bundle task root")

    archive = immutable_bundle_manifest.parent / str(manifest["archive_name"])
    if not archive.is_file() or _sha256(archive) != manifest["archive_sha256"]:
        raise ValueError("immutable bundle archive SHA256 does not match its manifest")

    expected_files = manifest["files"]
    if not isinstance(expected_files, list) or not expected_files:
        raise ValueError("immutable bundle file inventory is empty")
    expected_by_path = {}
    for item in expected_files:
        if tuple(item) != ("path", "mode", "bytes", "sha256"):
            raise ValueError("immutable bundle file entry is not canonical")
        relative = Path(str(item["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("immutable bundle contains an unsafe relative path")
        expected_by_path[relative.as_posix()] = item
    if len(expected_by_path) != len(expected_files):
        raise ValueError("immutable bundle contains duplicate file paths")

    observed_paths: set[str] = set()
    for path in pipeline_root.rglob("*"):
        relative = path.relative_to(pipeline_root)
        if _ignored(relative) or path.is_dir():
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"immutable bundle contains a non-regular file: {relative}"
            )
        relative_text = relative.as_posix()
        observed_paths.add(relative_text)
        expected = expected_by_path.get(relative_text)
        mode = "100755" if path.stat().st_mode & stat.S_IXUSR else "100644"
        if expected is None or (
            expected["mode"] != mode
            or expected["bytes"] != path.stat().st_size
            or expected["sha256"] != _sha256(path)
        ):
            raise ValueError(f"immutable bundle file drift: {relative_text}")
    if observed_paths != set(expected_by_path):
        raise ValueError("immutable bundle file set is incomplete or contains extras")
    return str(manifest["code_commit"])
