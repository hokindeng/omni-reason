"""Fail-closed census of pinned upstream Git-LFS pointer metadata.

This module deliberately reads Git objects, not Git-LFS payloads.  A pointer
OID is a publisher-declared identity and must not be treated as a locally
verified payload digest.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "task279-upstream-pointer-census/1"
TASK = {
    "id": "Task_279",
    "name": "multiview_state_conditioned_robot_operation_continuation",
    "modality": "v2v",
}
SOURCE = {
    "provider": "ModelScope",
    "repository": "X-Humanoid/RoboMIND2.0-Agilex-mobile",
    "revision": "d4869e71d3f01c8872da04a4a4837d68016fdf8e",
}
SOURCE_REMOTE = (
    "https://www.modelscope.cn/datasets/" "X-Humanoid/RoboMIND2.0-Agilex-mobile.git"
)
SIDECAR_LOCK = {
    "size_bytes": 691_582,
    "sha256": "3e66853a0ff7799b30419db54af60163e1b03ce4611d5a5794a2ef26ed167bfe",
    "record_count": 197,
    "path_field": "meta.relative_path",
    "repository_path_derivation": "data/{meta.relative_path}",
}
TREE_PREFIX = (
    "data/agilex_mobile/grab_blue_tray_and_place_on_right_shelf/" "success_episodes"
)
SCOPE = {
    "tree_prefix": TREE_PREFIX,
    "evidence_kind": "git-lfs-pointer-metadata-only",
    "lfs_payload_bytes_read": 0,
}
CLAIMS = {
    "sidecar_tree_path_set_equal": True,
    "payload_content_verified": False,
    "hdf5_structure_verified": False,
    "multiview_media_verified": False,
    "corpus_privacy_verified": False,
    "deduplication_completed": False,
    "formal_candidate_count_derived": False,
    "formal_gate_b_evidence": False,
}
EXPECTED_TOTAL_LFS_DECLARED_BYTES = 93_099_647_215
# This reviewed value is the trust anchor for downstream formal source plans.
# Rebuilding a different census is diagnostic only until this constant changes
# in reviewed code.
EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256 = (
    "e1d82ea19350359ae9a50346d64d5dbfada8d05fe78339971f4be1d723dcfa95"
)
EPISODE_ID_PREFIX = "grab_blue_tray_and_place_on_right_shelf_"
POINTER_PATTERN = re.compile(
    rb"version https://git-lfs\.github\.com/spec/v1\n"
    rb"oid sha256:([0-9a-f]{64})\n"
    rb"size ([1-9][0-9]*)\n"
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
LS_TREE_PATTERN = re.compile(
    rb"(100644) (blob) ([0-9a-f]{40,64}) +([0-9]+)\t([^\x00]+)"
)
MAX_POINTER_BLOB_BYTES = 512


def canonical_sha256(value: Any) -> str:
    """Return the canonical JSON SHA-256 used by Task 279 records."""

    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _load_json_bytes(payload: bytes, *, label: str) -> Any:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} is not UTF-8") from error
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {error.msg}") from error


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_relative_path(path: Any) -> str:
    if (
        not isinstance(path, str)
        or not path
        or path != path.strip()
        or path.startswith("/")
        or "\\" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or any(ord(character) < 0x20 for character in path)
        or not path.startswith(f"{TREE_PREFIX}/")
        or not path.endswith("/data/trajectory.hdf5")
    ):
        raise ValueError("upstream path is outside the exact Task 279 tree scope")
    return path


def parse_lfs_pointer(payload: bytes) -> tuple[str, int]:
    """Parse one canonical Git-LFS v1 pointer and reject extensions/drift."""

    if len(payload) > MAX_POINTER_BLOB_BYTES:
        raise ValueError("Git blob is too large to be an accepted LFS pointer")
    match = POINTER_PATTERN.fullmatch(payload)
    if match is None:
        raise ValueError("Git blob is not an exact canonical Git-LFS v1 pointer")
    return match.group(1).decode("ascii"), int(match.group(2))


def _extract_sidecar_paths(
    payload: bytes,
    *,
    expected_size: int,
    expected_sha256: str,
    expected_count: int,
) -> tuple[str, ...]:
    if len(payload) != expected_size:
        raise ValueError("sidecar byte size differs from the locked identity")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("sidecar SHA-256 differs from the locked identity")
    records = _load_json_bytes(payload, label="sidecar")
    if not isinstance(records, list) or len(records) != expected_count:
        raise ValueError("sidecar record count differs from the locked scope")

    paths: list[str] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("sidecar record is not an object")
        expected_id = f"{EPISODE_ID_PREFIX}{index:06d}"
        if record.get("id") != expected_id:
            raise ValueError(
                "sidecar episode IDs are not the exact 000000..000196 sequence"
            )
        metadata = record.get("meta")
        if not isinstance(metadata, dict):
            raise ValueError("sidecar record meta is not an object")
        relative_path = metadata.get("relative_path")
        if not isinstance(relative_path, str):
            raise ValueError("sidecar meta.relative_path is not a string")
        paths.append(_validate_relative_path(f"data/{relative_path}"))

    if len(set(paths)) != len(paths):
        raise ValueError("sidecar contains duplicate repository paths")
    return tuple(paths)


def _git(repository: Path, *arguments: str) -> bytes:
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    try:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "-c",
                "remote.origin.promisor=false",
                *arguments,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = ""
        if isinstance(error, subprocess.CalledProcessError):
            detail = error.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Git metadata read failed: {detail or error}") from error
    return completed.stdout


def _parse_tree(payload: bytes) -> tuple[tuple[str, str, int], ...]:
    records: list[tuple[str, str, int]] = []
    chunks = payload.split(b"\0")
    if not chunks or chunks[-1] != b"":
        raise ValueError("git ls-tree output is not NUL terminated")
    for chunk in chunks[:-1]:
        match = LS_TREE_PATTERN.fullmatch(chunk)
        if match is None:
            raise ValueError("git ls-tree returned an unsupported entry")
        try:
            path = match.group(5).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("git tree path is not UTF-8") from error
        path = _validate_relative_path(path)
        object_id = match.group(3).decode("ascii")
        blob_size = int(match.group(4))
        if blob_size <= 0 or blob_size > MAX_POINTER_BLOB_BYTES:
            raise ValueError("Git tree blob is not pointer-sized")
        records.append((path, object_id, blob_size))
    if len({path for path, _, _ in records}) != len(records):
        raise ValueError("Git tree returned duplicate paths")
    return tuple(records)


def _entries_from_metadata(
    *,
    sidecar_paths: Iterable[str],
    tree_records: Iterable[tuple[str, str, int]],
    pointer_payloads: dict[str, bytes],
) -> list[dict[str, Any]]:
    sidecar_set = set(sidecar_paths)
    records = tuple(tree_records)
    tree_set = {path for path, _, _ in records}
    if sidecar_set != tree_set:
        missing = sorted(sidecar_set - tree_set, key=lambda item: item.encode("utf-8"))
        extra = sorted(tree_set - sidecar_set, key=lambda item: item.encode("utf-8"))
        raise ValueError(
            "sidecar/tree path sets differ "
            f"(missing={len(missing)}, extra={len(extra)})"
        )
    if set(pointer_payloads) != {object_id for _, object_id, _ in records}:
        raise ValueError("pointer payload set does not match the Git tree object set")

    entries: list[dict[str, Any]] = []
    for path, object_id, blob_size in records:
        pointer = pointer_payloads[object_id]
        if len(pointer) != blob_size:
            raise ValueError("Git pointer blob size changed during the census")
        oid_sha256, declared_size = parse_lfs_pointer(pointer)
        entries.append(
            {
                "path": path,
                "lfs_declared_size_bytes": declared_size,
                "lfs_oid_sha256": oid_sha256,
            }
        )
    entries.sort(key=lambda item: item["path"].encode("utf-8"))
    return entries


def build_upstream_pointer_census(
    source_repository: str | Path,
    sidecar: str | Path,
    *,
    source_revision: str,
) -> dict[str, Any]:
    """Build the fixed Task 279 pointer-only census from a local Git clone."""

    if source_revision != SOURCE["revision"]:
        raise ValueError("source revision is not the frozen Task 279 revision")
    repository_input = Path(source_repository)
    if repository_input.is_symlink():
        raise ValueError("source repository must not be a symlink")
    repository = Path(os.path.abspath(repository_input))
    sidecar_input = Path(sidecar)
    if sidecar_input.is_symlink():
        raise ValueError("sidecar must not be a symlink")
    sidecar_path = Path(os.path.abspath(sidecar_input))
    if not repository.is_dir():
        raise ValueError("source repository is not a directory")
    if sidecar_path.is_symlink() or not sidecar_path.is_file():
        raise ValueError("sidecar must be a regular non-symlink file")

    head = (
        _git(repository, "rev-parse", "--verify", "HEAD^{commit}")
        .decode("ascii", errors="strict")
        .strip()
    )
    if head != source_revision:
        raise ValueError("source repository HEAD is not the exact requested revision")
    remote = (
        _git(repository, "remote", "get-url", "origin")
        .decode("utf-8", errors="strict")
        .strip()
    )
    if remote != SOURCE_REMOTE:
        raise ValueError(
            "source repository origin is not the frozen ModelScope repository"
        )

    sidecar_paths = _extract_sidecar_paths(
        sidecar_path.read_bytes(),
        expected_size=SIDECAR_LOCK["size_bytes"],
        expected_sha256=SIDECAR_LOCK["sha256"],
        expected_count=SIDECAR_LOCK["record_count"],
    )
    tree_records = _parse_tree(
        _git(
            repository,
            "ls-tree",
            "-r",
            "-z",
            "--long",
            "--full-tree",
            source_revision,
            "--",
            TREE_PREFIX,
        )
    )
    object_ids = sorted({object_id for _, object_id, _ in tree_records})
    pointer_payloads = {
        object_id: _git(repository, "cat-file", "blob", object_id)
        for object_id in object_ids
    }
    entries = _entries_from_metadata(
        sidecar_paths=sidecar_paths,
        tree_records=tree_records,
        pointer_payloads=pointer_payloads,
    )

    value: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": dict(TASK),
        "source": dict(SOURCE),
        "sidecar_lock": dict(SIDECAR_LOCK),
        "scope": dict(SCOPE),
        "entry_count": len(entries),
        "total_lfs_declared_bytes": sum(
            entry["lfs_declared_size_bytes"] for entry in entries
        ),
        "entries": entries,
        "claims": dict(CLAIMS),
    }
    value["upstream_pointer_census_sha256"] = canonical_sha256(value)
    validate_upstream_pointer_census(value)
    return value


def validate_upstream_pointer_census(value: Any) -> dict[str, Any]:
    """Validate the exact fixed schema and its canonical digest."""

    expected_root_fields = {
        "schema_version",
        "task",
        "source",
        "sidecar_lock",
        "scope",
        "entry_count",
        "total_lfs_declared_bytes",
        "entries",
        "claims",
        "upstream_pointer_census_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_root_fields:
        raise ValueError("upstream pointer census has unexpected root fields")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("upstream pointer census schema is unsupported")
    for field, expected in (
        ("task", TASK),
        ("source", SOURCE),
        ("sidecar_lock", SIDECAR_LOCK),
        ("scope", SCOPE),
        ("claims", CLAIMS),
    ):
        if value[field] != expected or set(value[field]) != set(expected):
            raise ValueError(f"upstream pointer census {field} is not exact")
    if value["entry_count"] != SIDECAR_LOCK["record_count"]:
        raise ValueError("upstream pointer census entry_count is not exact")
    if value["total_lfs_declared_bytes"] != EXPECTED_TOTAL_LFS_DECLARED_BYTES:
        raise ValueError("upstream pointer census declared byte total is not exact")
    if (
        not isinstance(value["entries"], list)
        or len(value["entries"]) != value["entry_count"]
    ):
        raise ValueError("upstream pointer census entries do not match entry_count")

    observed_paths: list[str] = []
    observed_total = 0
    for entry in value["entries"]:
        if not isinstance(entry, dict) or set(entry) != {
            "path",
            "lfs_declared_size_bytes",
            "lfs_oid_sha256",
        }:
            raise ValueError("upstream pointer census entry has unexpected fields")
        observed_paths.append(_validate_relative_path(entry["path"]))
        declared_size = entry["lfs_declared_size_bytes"]
        if not _is_non_bool_int(declared_size) or declared_size <= 0:
            raise ValueError("upstream pointer census declared size is invalid")
        if not isinstance(entry["lfs_oid_sha256"], str) or not SHA256_PATTERN.fullmatch(
            entry["lfs_oid_sha256"]
        ):
            raise ValueError("upstream pointer census LFS OID is invalid")
        observed_total += declared_size
    sorted_paths = sorted(observed_paths, key=lambda item: item.encode("utf-8"))
    if observed_paths != sorted_paths or len(set(observed_paths)) != len(
        observed_paths
    ):
        raise ValueError(
            "upstream pointer census paths are not unique UTF-8 sorted paths"
        )
    if observed_total != value["total_lfs_declared_bytes"]:
        raise ValueError("upstream pointer census declared byte sum differs from total")

    supplied_digest = value["upstream_pointer_census_sha256"]
    if not isinstance(supplied_digest, str) or not SHA256_PATTERN.fullmatch(
        supplied_digest
    ):
        raise ValueError("upstream pointer census digest is invalid")
    if supplied_digest != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256:
        raise ValueError("upstream pointer census does not match the trusted digest")
    unsigned = dict(value)
    unsigned.pop("upstream_pointer_census_sha256")
    if canonical_sha256(unsigned) != supplied_digest:
        raise ValueError("upstream pointer census digest does not match its content")
    return value


def load_upstream_pointer_census(path: str | Path) -> dict[str, Any]:
    census_path = Path(path)
    if census_path.is_symlink() or not census_path.is_file():
        raise ValueError("upstream pointer census must be a regular non-symlink file")
    return validate_upstream_pointer_census(
        _load_json_bytes(census_path.read_bytes(), label="upstream pointer census")
    )


def _require_plain_output_parent(path: Path) -> None:
    absolute = Path(os.path.abspath(path))
    parent = absolute.parent
    if not parent.is_dir() or parent.is_symlink():
        raise FileExistsError(f"upstream census parent must be a real directory: {parent}")


def write_new(path: str | Path, value: Any) -> None:
    """Create a canonical record, allowing only byte-identical rebuilds."""

    output = Path(path)
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    _require_plain_output_parent(output)
    if output.is_symlink():
        raise FileExistsError(f"refusing upstream census symlink: {output}")
    if output.exists():
        if output.is_file() and output.read_bytes() == payload:
            return
        raise FileExistsError(
            f"refusing to overwrite different upstream census: {output}"
        )
    with output.open("xb") as handle:
        handle.write(payload)
