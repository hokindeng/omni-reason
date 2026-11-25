"""Create-only local Gate B pre-publication evidence for Task 434.

This module deliberately does not emit ``tv2v-generation-run-manifest/1``.
That workflow record may be created only by a later authorized Validation S3
publisher, after it can bind actual S3 VersionIds.  The artifact here seals the
local eight-case packet and the byte-identical second generation pass that a
publisher must consume.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import secrets
import shlex
import stat
import subprocess
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from core import validate_metadata

from .config import (
    FULL_EVENT_FRAMES,
    PIPELINE_VERSION,
    PLAYBACK_FPS,
    PROMPT,
    TASK,
)
from .contracts import REQUIRED_SAMPLE_FILES, validate_model_visible_metadata
from .selection import (
    EXPECTED_BINDING_COUNT,
    EXPECTED_CANDIDATE_COUNT,
    EXPECTED_SOURCE_OBJECT_COUNT,
    GATE_B_SAMPLE_COUNT,
    SelectionError,
    selection_entry_sha256,
    verify_selection_publication,
)


PREPUBLICATION_SCHEMA = "task434-gate-b-prepublication-audit/1"
PREPUBLICATION_MARKER_SCHEMA = "task434-gate-b-prepublication-commit/1"
PREPUBLICATION_PROTOCOL = "task434-local-prepublication-create-only-v1"
PREPUBLICATION_STATE = "COMMITTED"
WORKFLOW = "engineering-workflow/3.5.0"
FORMAL_RUN_MANIFEST_SCHEMA = "tv2v-generation-run-manifest/1"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
SEALED_TIME = "%Y-%m-%dT%H:%M:%SZ"


class PrepublicationError(RuntimeError):
    """The local Gate B packet cannot be sealed as publication evidence."""


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise PrepublicationError("pre-publication evidence is not JSON-safe") from error
    return (text + "\n").encode("utf-8")


def _canonical_identity_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise PrepublicationError("run identity is not canonical JSON") from error


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise PrepublicationError(f"{field} must be a lowercase SHA-256")
    return value


def _run(*arguments: str, cwd: Path | None = None) -> bytes:
    try:
        return subprocess.run(
            list(arguments),
            cwd=cwd,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise PrepublicationError(
            f"command failed while constructing code identity: {shlex.join(arguments)}"
        ) from error


def compute_code_identity(task_root: Path, commit: str) -> dict[str, Any]:
    """Bind the producing commit, exact committed task tree, and dependency lock."""

    if not isinstance(commit, str) or COMMIT.fullmatch(commit) is None:
        raise PrepublicationError("pipeline commit must be a full lowercase Git SHA")
    task_root = Path(task_root).resolve(strict=True)
    repository_root = Path(
        _run("git", "-C", str(task_root), "rev-parse", "--show-toplevel")
        .decode("utf-8")
        .strip()
    ).resolve(strict=True)
    try:
        relative_root = task_root.relative_to(repository_root).as_posix()
    except ValueError as error:
        raise PrepublicationError("task root is outside its Git repository") from error
    observed_head = (
        _run("git", "-C", str(repository_root), "rev-parse", "HEAD")
        .decode("ascii")
        .strip()
    )
    if observed_head != commit:
        raise PrepublicationError("pipeline commit is not the current clean checkout HEAD")

    records: list[dict[str, str]] = []
    tree = _run(
        "git",
        "-C",
        str(repository_root),
        "ls-tree",
        "-r",
        "--full-tree",
        "-z",
        commit,
        "--",
        relative_root,
    )
    for raw in tree.split(b"\0"):
        if not raw:
            continue
        try:
            header, path_bytes = raw.split(b"\t", 1)
            mode, object_type, object_id = header.decode("ascii").split()
            path = path_bytes.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as error:
            raise PrepublicationError("Git returned a malformed task-tree record") from error
        records.append(
            {
                "mode": mode,
                "type": object_type,
                "object": object_id,
                "path": path,
            }
        )
    if not records:
        raise PrepublicationError("producing commit contains no Task 434 tree")
    dependency_path = f"{relative_root}/requirements.txt"
    dependency_bytes = _run(
        "git", "-C", str(repository_root), "show", f"{commit}:{dependency_path}"
    )
    return {
        "code_commit": commit,
        "task_root": relative_root,
        "task_tree_sha256": _sha256_bytes(_canonical_identity_bytes(records)),
        "dependency_lock_path": dependency_path,
        "dependency_lock_sha256": _sha256_bytes(dependency_bytes),
    }


def capture_runtime_environment(requirements_path: Path) -> dict[str, Any]:
    """Require every Python lock entry to match and record the media toolchain."""

    requirements_path = Path(requirements_path)
    try:
        lines = requirements_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise PrepublicationError("cannot read requirements.txt") from error
    locked: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.count("==") != 1:
            raise PrepublicationError("requirements.txt must contain exact == pins only")
        name, version = stripped.split("==", 1)
        if not name or not version or name.lower() in locked:
            raise PrepublicationError("requirements.txt contains an invalid lock entry")
        locked[name.lower()] = version
    if not locked:
        raise PrepublicationError("requirements.txt contains no dependency pins")
    installed: dict[str, str] = {}
    for name, expected in sorted(locked.items()):
        try:
            observed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise PrepublicationError(f"locked dependency is not installed: {name}") from error
        if observed != expected:
            raise PrepublicationError(
                f"locked dependency mismatch for {name}: {observed} != {expected}"
            )
        installed[name] = observed

    def tool_version(tool: str) -> str:
        try:
            result = subprocess.run(
                [tool, "-version"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise PrepublicationError(f"cannot identify required tool: {tool}") from error
        line = result.stdout.splitlines()[0].strip() if result.stdout else ""
        if not line:
            raise PrepublicationError(f"{tool} returned no version identity")
        return line

    return {
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "locked_python_dependencies": installed,
        "ffmpeg": tool_version("ffmpeg"),
        "ffprobe": tool_version("ffprobe"),
    }


def canonical_generation_invocation(
    *,
    manifest_path: Path,
    audit_path: Path,
    dataset_root: Path,
    raw_inventory_path: Path,
    output_root: Path,
    selection_path: Path,
    selection_sha256: str,
    python_executable: str = "python3.10",
) -> dict[str, Any]:
    """Return the one formal Task 434 Gate B generator invocation."""

    _require_sha256(selection_sha256, "selection_sha256")
    arguments = [
        "--manifest",
        str(Path(manifest_path).resolve()),
        "--audit-output",
        str(Path(audit_path).resolve()),
        "--dataset-root",
        str(Path(dataset_root).resolve()),
        "--raw-inventory",
        str(Path(raw_inventory_path).resolve()),
        "--output-root",
        str(Path(output_root).resolve()),
        "--selection",
        str(Path(selection_path).resolve()),
        "--selection-sha256",
        selection_sha256,
    ]
    if not isinstance(python_executable, str) or not python_executable:
        raise PrepublicationError("Python executable identity must be non-empty")
    command = [python_executable, "scripts/generate.py", *arguments]
    config = {
        "pipeline_version": PIPELINE_VERSION,
        "prompt": PROMPT,
        "full_event_frames": FULL_EVENT_FRAMES,
        "playback_fps": PLAYBACK_FPS,
        "sample_file_contract": sorted(REQUIRED_SAMPLE_FILES),
        "gate_b_sample_count": GATE_B_SAMPLE_COUNT,
    }
    return {
        "entrypoint": "scripts/generate.py",
        "python_executable": python_executable,
        "arguments": arguments,
        "command": shlex.join(command),
        "order": (
            "committed Gate B selection entry order 0..7; the exact ordered "
            "ordinals and sample IDs are bound in the selection section"
        ),
        "config": config,
        "config_sha256": _sha256_bytes(_canonical_identity_bytes(config)),
        "credentials_mode": "environment",
    }


def _read_descriptor(descriptor: int) -> bytes:
    os.lseek(descriptor, 0, os.SEEK_SET)
    blocks: list[bytes] = []
    while True:
        block = os.read(descriptor, 1024 * 1024)
        if not block:
            break
        blocks.append(block)
    os.lseek(descriptor, 0, os.SEEK_SET)
    return b"".join(blocks)


def _assert_same_entry(parent_fd: int, name: str, descriptor: int, *, directory: bool) -> None:
    opened = os.fstat(descriptor)
    current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    expected_kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not expected_kind(opened.st_mode)
        or not expected_kind(current.st_mode)
        or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
    ):
        raise PrepublicationError(f"unstable or noncanonical output entry: {name}")


def _selection_bindings(
    selection: Mapping[str, Any], *, selection_sha256: str
) -> dict[str, dict[str, Any]]:
    bindings: dict[str, dict[str, Any]] = {}
    _require_sha256(selection_sha256, "selection_sha256")
    for entry in selection["entries"]:
        sample_id = entry["sample_id"]
        if sample_id in bindings:
            raise PrepublicationError("selection contains duplicate sample IDs")
        bindings[sample_id] = {
            "schema_version": "task434-gate-b-selection-binding/1",
            "selection_sha256": selection_sha256,
            "entry_sha256": selection_entry_sha256(entry),
        }
    return bindings


def inventory_output_packet(
    output_root: Path,
    *,
    selection: Mapping[str, Any],
    selection_sha256: str,
    expected_commit: str,
) -> dict[str, Any]:
    """Hash an exact 8x4 packet through stable no-follow descriptors."""

    if COMMIT.fullmatch(expected_commit) is None:
        raise PrepublicationError("expected output commit is invalid")
    _selection_bindings(selection, selection_sha256=selection_sha256)
    selection_entries = {entry["sample_id"]: entry for entry in selection["entries"]}
    expected_ids = tuple(entry["sample_id"] for entry in selection["entries"])
    if len(expected_ids) != GATE_B_SAMPLE_COUNT:
        raise PrepublicationError("pre-publication output requires exactly eight samples")
    root = Path(output_root)
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as error:
        raise PrepublicationError("output root must be a real directory") from error
    entries: list[dict[str, Any]] = []
    try:
        root_stat = os.fstat(root_fd)
        if set(os.listdir(root_fd)) != set(expected_ids):
            raise PrepublicationError("output root is not the exact eight-sample cohort")
        for sample_id in expected_ids:
            try:
                sample_fd = os.open(
                    sample_id,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=root_fd,
                )
            except OSError as error:
                raise PrepublicationError(f"invalid sample directory: {sample_id}") from error
            try:
                _assert_same_entry(root_fd, sample_id, sample_fd, directory=True)
                if set(os.listdir(sample_fd)) != set(REQUIRED_SAMPLE_FILES):
                    raise PrepublicationError(
                        f"sample does not contain exactly four files: {sample_id}"
                    )
                for file_name in sorted(REQUIRED_SAMPLE_FILES):
                    try:
                        descriptor = os.open(
                            file_name,
                            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                            dir_fd=sample_fd,
                        )
                    except OSError as error:
                        raise PrepublicationError(
                            f"cannot safely open {sample_id}/{file_name}"
                        ) from error
                    try:
                        _assert_same_entry(sample_fd, file_name, descriptor, directory=False)
                        before = os.fstat(descriptor)
                        payload = _read_descriptor(descriptor)
                        after = os.fstat(descriptor)
                        _assert_same_entry(sample_fd, file_name, descriptor, directory=False)
                        if (
                            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                            or len(payload) != before.st_size
                        ):
                            raise PrepublicationError(
                                f"output changed while hashing: {sample_id}/{file_name}"
                            )
                        if file_name == "metadata.json":
                            try:
                                metadata = json.loads(payload)
                                validate_metadata(
                                    metadata,
                                    sample_id=sample_id,
                                    expected_commit=expected_commit,
                                    require_1_2=True,
                                )
                                validate_model_visible_metadata(metadata)
                            except (
                                UnicodeDecodeError,
                                json.JSONDecodeError,
                                TypeError,
                                ValueError,
                            ) as error:
                                raise PrepublicationError(
                                    f"invalid Metadata in output packet: {sample_id}"
                                ) from error
                            optional = metadata["optional"]
                            entry = selection_entries[sample_id]
                            source = metadata["source"]
                            modalities = optional.get("modalities", {})
                            if "gate_b_selection" in optional:
                                raise PrepublicationError(
                                    "selection provenance must remain outside sample identity"
                                )
                            # The committed selection and result retain the
                            # head/order/entry digest bindings. Independently
                            # match the visible source to that selected entry;
                            # an opaque digest in Metadata is not source proof.
                            if (
                                source["dataset"] != "SEVIR"
                                or not isinstance(modalities, dict)
                                or any(not isinstance(value, dict) for value in modalities.values())
                                or source["split"] != entry.get("split")
                                or source["sample_id"] != (
                                    f"{entry.get('event_id')}:{entry.get('spatial_id')}"
                                )
                                or optional.get("sevir_event_id") != entry.get("event_id")
                                or optional.get("sevir_spatial_id") != entry.get("spatial_id")
                                or set(modalities) != {"ir069", "ir107", "vil"}
                                or {
                                    modality: value.get("time_utc")
                                    for modality, value in modalities.items()
                                } != entry.get("source_times_utc")
                            ):
                                raise PrepublicationError(
                                    f"Metadata source differs from committed selection: {sample_id}"
                                )
                        entries.append(
                            {
                                "relative_key": f"{sample_id}/{file_name}",
                                "bytes": len(payload),
                                "sha256": _sha256_bytes(payload),
                            }
                        )
                    finally:
                        os.close(descriptor)
                if set(os.listdir(sample_fd)) != set(REQUIRED_SAMPLE_FILES):
                    raise PrepublicationError(f"sample changed during census: {sample_id}")
                _assert_same_entry(root_fd, sample_id, sample_fd, directory=True)
            finally:
                os.close(sample_fd)
        if set(os.listdir(root_fd)) != set(expected_ids):
            raise PrepublicationError("output root changed during census")
        current_root = os.stat(root, follow_symlinks=False)
        if (
            not stat.S_ISDIR(current_root.st_mode)
            or (current_root.st_dev, current_root.st_ino)
            != (root_stat.st_dev, root_stat.st_ino)
        ):
            raise PrepublicationError("output root changed during census")
    finally:
        os.close(root_fd)
    entries.sort(key=lambda item: item["relative_key"].encode("utf-8"))
    return {
        "sample_count": len(expected_ids),
        "payload_object_count": len(entries),
        "payload_bytes": sum(entry["bytes"] for entry in entries),
        "inventory_sha256": _sha256_bytes(_canonical_identity_bytes(entries)),
        "inventory": entries,
    }


def _validate_resume_result(
    result: Mapping[str, Any],
    *,
    selection: Mapping[str, Any],
    expected_selection_sha256: str,
) -> None:
    expected_preflight = {
        "candidate_count": EXPECTED_CANDIDATE_COUNT,
        "source_object_count": EXPECTED_SOURCE_OBJECT_COUNT,
        "verified_binding_count": EXPECTED_BINDING_COUNT,
        "verified_tensor_count": EXPECTED_BINDING_COUNT,
    }
    expected_ids = sorted(entry["sample_id"] for entry in selection["entries"])
    if (
        result.get("candidate_count") != GATE_B_SAMPLE_COUNT
        or result.get("written") != 0
        or result.get("skipped") != GATE_B_SAMPLE_COUNT
        or result.get("failed") != 0
        or result.get("source_preflight") != expected_preflight
        or result.get("sample_ids") != expected_ids
        or result.get("gate_b_selection_sha256") != expected_selection_sha256
    ):
        raise PrepublicationError(
            "sealing requires a complete second pass with 8/8 exact-byte resume skips"
        )
    expected_entry_hashes = {
        entry["sample_id"]: selection_entry_sha256(entry)
        for entry in selection["entries"]
    }
    if result.get("gate_b_selection_entry_sha256") != expected_entry_hashes:
        raise PrepublicationError("generation result has wrong selection-entry bindings")
    for field in (
        "manifest_sha256",
        "render_contract_sha256",
        "raw_inventory_sha256",
        "acquisition_receipt_sha256",
    ):
        _require_sha256(result.get(field), f"generation result {field}")
    output_inventory = result.get("output_inventory")
    if (
        not isinstance(output_inventory, list)
        or len(output_inventory) != GATE_B_SAMPLE_COUNT * len(REQUIRED_SAMPLE_FILES)
    ):
        raise PrepublicationError("generation result has no exact 8x4 output inventory")
    observed_digest = _sha256_bytes(_canonical_identity_bytes(output_inventory))
    if result.get("output_inventory_sha256") != observed_digest:
        raise PrepublicationError("generation result output inventory digest is invalid")


def _marker_path(path: Path) -> Path:
    return Path(path).with_name(f"{Path(path).name}.commit.json")


def _read_regular(path: Path) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as error:
        raise PrepublicationError(f"cannot safely read publication file: {path}") from error
    try:
        before = os.fstat(descriptor)
        payload = _read_descriptor(descriptor)
        after = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or len(payload) != before.st_size
        ):
            raise PrepublicationError(f"unstable publication file: {path}")
        return payload
    finally:
        os.close(descriptor)


def _stable_publication_directory(parent: Path) -> tuple[Path, int, os.stat_result]:
    raw = Path(parent)
    if ".." in raw.parts:
        raise PrepublicationError("pre-publication path must not contain '..'")
    try:
        resolved = raw.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        raise PrepublicationError(
            "pre-publication output parent must already exist"
        ) from error
    if resolved != raw.absolute():
        raise PrepublicationError(
            "pre-publication output parent must be a canonical real directory"
        )
    try:
        before = os.stat(resolved, follow_symlinks=False)
        descriptor = os.open(
            resolved,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        opened = os.fstat(descriptor)
    except OSError as error:
        raise PrepublicationError(
            "cannot safely open pre-publication output parent"
        ) from error
    if (
        not stat.S_ISDIR(before.st_mode)
        or not stat.S_ISDIR(opened.st_mode)
        or (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino)
    ):
        os.close(descriptor)
        raise PrepublicationError(
            "pre-publication output parent changed while opening"
        )
    return resolved, descriptor, opened


def _assert_publication_directory_stable(
    parent: Path, descriptor: int, opened: os.stat_result
) -> None:
    try:
        current = os.stat(parent, follow_symlinks=False)
        held = os.fstat(descriptor)
    except OSError as error:
        raise PrepublicationError(
            "pre-publication output parent cannot be revalidated"
        ) from error
    identity = (opened.st_dev, opened.st_ino)
    if (
        not stat.S_ISDIR(current.st_mode)
        or not stat.S_ISDIR(held.st_mode)
        or (current.st_dev, current.st_ino) != identity
        or (held.st_dev, held.st_ino) != identity
    ):
        raise PrepublicationError(
            "pre-publication output parent changed during publication"
        )


def _read_regular_at(directory_fd: int, name: str) -> bytes:
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=directory_fd,
        )
    except OSError as error:
        raise PrepublicationError(
            f"cannot safely read pre-publication file: {name}"
        ) from error
    try:
        before = os.fstat(descriptor)
        payload = _read_descriptor(descriptor)
        after = os.fstat(descriptor)
        try:
            bound = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            raise PrepublicationError(
                f"pre-publication file changed while reading: {name}"
            ) from error
        signature = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_nlink,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or len(payload) != before.st_size
            or signature(before) != signature(after)
            or signature(after) != signature(bound)
        ):
            raise PrepublicationError(
                f"pre-publication file changed while reading: {name}"
            )
        return payload
    finally:
        os.close(descriptor)


def _publish_bytes_at(directory_fd: int, name: str, payload: bytes) -> None:
    try:
        existing = _read_regular_at(directory_fd, name)
    except PrepublicationError:
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        except OSError as error:
            raise PrepublicationError(
                f"cannot inspect pre-publication entry: {name}"
            ) from error
        else:
            raise
    if existing is not None:
        if existing != payload:
            raise PrepublicationError(
                f"refusing to overwrite conflicting pre-publication file: {name}"
            )
        return
    temporary = f".{name}.{secrets.token_hex(16)}.tmp"
    descriptor = -1
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=directory_fd,
        )
        view = memoryview(payload)
        offset = 0
        while offset < len(view):
            written = os.write(descriptor, view[offset:])
            if written <= 0:
                raise PrepublicationError("short pre-publication evidence write")
            offset += written
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        try:
            os.link(
                temporary,
                name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            if _read_regular_at(directory_fd, name) != payload:
                raise PrepublicationError(
                    f"pre-publication publication raced with conflicting bytes: {name}"
                )
        os.fsync(directory_fd)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory_fd)


def _publish_prepublication(
    path: Path,
    payload_bytes: bytes,
    marker_bytes: bytes,
    *,
    precommit_check: Callable[[], None] | None = None,
) -> None:
    path = Path(path)
    if path.name in {"", ".", ".."}:
        raise PrepublicationError("pre-publication output filename is invalid")
    marker_path = _marker_path(path)
    parent, directory_fd, opened = _stable_publication_directory(path.parent)
    try:
        _assert_publication_directory_stable(parent, directory_fd, opened)
        try:
            committed_marker = _read_regular_at(directory_fd, marker_path.name)
        except PrepublicationError:
            try:
                os.stat(
                    marker_path.name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                committed_marker = None
            except OSError as error:
                raise PrepublicationError(
                    "cannot inspect pre-publication commit marker"
                ) from error
            else:
                raise
        if committed_marker is not None:
            if committed_marker != marker_bytes:
                raise PrepublicationError(
                    "refusing to overwrite conflicting pre-publication marker"
                )
            if _read_regular_at(directory_fd, path.name) != payload_bytes:
                raise PrepublicationError(
                    "committed pre-publication marker has no exact payload"
                )
        else:
            _publish_bytes_at(directory_fd, path.name, payload_bytes)
            _assert_publication_directory_stable(parent, directory_fd, opened)
            if precommit_check is not None:
                precommit_check()
            _assert_publication_directory_stable(parent, directory_fd, opened)
            # The marker is deliberately the only commit point and is last.
            _publish_bytes_at(directory_fd, marker_path.name, marker_bytes)
        _assert_publication_directory_stable(parent, directory_fd, opened)
        if (
            _read_regular_at(directory_fd, path.name) != payload_bytes
            or _read_regular_at(directory_fd, marker_path.name) != marker_bytes
        ):
            raise PrepublicationError("pre-publication bytes changed after commit")
    finally:
        os.close(directory_fd)


def _validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version",
        "workflow",
        "scope",
        "task",
        "generation_run_id",
        "identity",
        "environment",
        "sources",
        "selection",
        "invocation",
        "outputs",
        "reproducibility",
        "s3_publication",
        "sealed_at_utc",
    }:
        raise PrepublicationError("pre-publication payload has noncanonical fields")
    if (
        payload["schema_version"] != PREPUBLICATION_SCHEMA
        or payload["workflow"] != WORKFLOW
        or payload["scope"] != "local-gate-b-prepublication-only"
        or payload["task"] != TASK
    ):
        raise PrepublicationError("pre-publication payload has the wrong contract identity")
    identity = payload["identity"]
    if not isinstance(identity, dict) or set(identity) != {
        "code_commit",
        "task_root",
        "task_tree_sha256",
        "dependency_lock_path",
        "dependency_lock_sha256",
    }:
        raise PrepublicationError("pre-publication code identity is noncanonical")
    if COMMIT.fullmatch(identity["code_commit"]) is None:
        raise PrepublicationError("pre-publication commit is invalid")
    for field in ("task_tree_sha256", "dependency_lock_sha256"):
        _require_sha256(identity[field], field)
    sources = payload["sources"]
    if not isinstance(sources, dict) or set(sources) != {
        "source_manifest_path",
        "source_manifest_sha256",
        "render_contract_sha256",
        "raw_inventory_path",
        "raw_inventory_sha256",
        "raw_acquisition_receipt_sha256",
        "raw_objects_version_bound",
    }:
        raise PrepublicationError("pre-publication sources are noncanonical")
    for field in (
        "source_manifest_sha256",
        "render_contract_sha256",
        "raw_inventory_sha256",
        "raw_acquisition_receipt_sha256",
    ):
        _require_sha256(sources[field], field)
    if sources["raw_objects_version_bound"] is not True:
        raise PrepublicationError("pre-publication sources are not version-bound")
    selection = payload["selection"]
    if not isinstance(selection, dict) or set(selection) != {
        "path",
        "sha256",
        "sample_count",
        "selected_ordinals",
        "ordered_sample_ids",
        "entry_sha256",
    }:
        raise PrepublicationError("pre-publication selection is noncanonical")
    _require_sha256(selection["sha256"], "selection sha256")
    if selection["sample_count"] != GATE_B_SAMPLE_COUNT:
        raise PrepublicationError("pre-publication selection is not exactly eight cases")
    if (
        not isinstance(selection["selected_ordinals"], list)
        or len(selection["selected_ordinals"]) != GATE_B_SAMPLE_COUNT
        or len(set(selection["selected_ordinals"])) != GATE_B_SAMPLE_COUNT
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in selection["selected_ordinals"]
        )
        or not isinstance(selection["ordered_sample_ids"], list)
        or len(selection["ordered_sample_ids"]) != GATE_B_SAMPLE_COUNT
        or len(set(selection["ordered_sample_ids"])) != GATE_B_SAMPLE_COUNT
        or not isinstance(selection["entry_sha256"], dict)
        or set(selection["entry_sha256"]) != set(selection["ordered_sample_ids"])
    ):
        raise PrepublicationError("pre-publication ordered selection is invalid")
    for digest in selection["entry_sha256"].values():
        _require_sha256(digest, "selection entry sha256")
    invocation = payload["invocation"]
    if not isinstance(invocation, dict) or set(invocation) != {
        "entrypoint",
        "python_executable",
        "arguments",
        "command",
        "order",
        "config",
        "config_sha256",
        "credentials_mode",
    }:
        raise PrepublicationError("pre-publication invocation is noncanonical")
    if (
        invocation["entrypoint"] != "scripts/generate.py"
        or not isinstance(invocation["python_executable"], str)
        or not invocation["python_executable"]
        or not isinstance(invocation["arguments"], list)
        or any(not isinstance(value, str) or not value for value in invocation["arguments"])
        or not isinstance(invocation["command"], str)
        or not invocation["command"]
        or not isinstance(invocation["order"], str)
        or not invocation["order"]
        or invocation["credentials_mode"] != "environment"
        or not isinstance(invocation["config"], dict)
    ):
        raise PrepublicationError("pre-publication invocation values are invalid")
    _require_sha256(invocation["config_sha256"], "invocation config sha256")
    if invocation["config_sha256"] != _sha256_bytes(
        _canonical_identity_bytes(invocation["config"])
    ):
        raise PrepublicationError("pre-publication config digest is invalid")
    expected_flags = [
        "--manifest",
        "--audit-output",
        "--dataset-root",
        "--raw-inventory",
        "--output-root",
        "--selection",
        "--selection-sha256",
    ]
    if (
        len(invocation["arguments"]) != len(expected_flags) * 2
        or invocation["arguments"][::2] != expected_flags
        or invocation["command"]
        != shlex.join(
            [
                invocation["python_executable"],
                "scripts/generate.py",
                *invocation["arguments"],
            ]
        )
        or invocation["arguments"][1] != sources["source_manifest_path"]
        or invocation["arguments"][7] != sources["raw_inventory_path"]
        or invocation["arguments"][11] != selection["path"]
        or invocation["arguments"][13] != selection["sha256"]
    ):
        raise PrepublicationError("pre-publication command/path binding is invalid")
    expected_config = {
        "pipeline_version": PIPELINE_VERSION,
        "prompt": PROMPT,
        "full_event_frames": FULL_EVENT_FRAMES,
        "playback_fps": PLAYBACK_FPS,
        "sample_file_contract": sorted(REQUIRED_SAMPLE_FILES),
        "gate_b_sample_count": GATE_B_SAMPLE_COUNT,
    }
    if invocation["config"] != expected_config:
        raise PrepublicationError("pre-publication invocation has the wrong Task 434 config")
    outputs = payload["outputs"]
    if (
        not isinstance(outputs, dict)
        or set(outputs) != {
            "local_output_root",
            "sample_count",
            "payload_object_count",
            "payload_bytes",
            "inventory_sha256",
            "inventory",
        }
        or not isinstance(outputs.get("local_output_root"), str)
        or not outputs["local_output_root"]
        or outputs.get("sample_count") != GATE_B_SAMPLE_COUNT
        or outputs.get("payload_object_count")
        != GATE_B_SAMPLE_COUNT * len(REQUIRED_SAMPLE_FILES)
        or not isinstance(outputs.get("payload_bytes"), int)
        or outputs["payload_bytes"] <= 0
        or not isinstance(outputs.get("inventory"), list)
        or len(outputs["inventory"])
        != GATE_B_SAMPLE_COUNT * len(REQUIRED_SAMPLE_FILES)
    ):
        raise PrepublicationError("pre-publication output census is invalid")
    _require_sha256(outputs.get("inventory_sha256"), "output inventory sha256")
    if outputs["inventory_sha256"] != _sha256_bytes(
        _canonical_identity_bytes(outputs["inventory"])
    ):
        raise PrepublicationError("pre-publication output inventory digest is invalid")
    if invocation["arguments"][9] != outputs["local_output_root"]:
        raise PrepublicationError("pre-publication output path binding is invalid")
    expected_relative_keys = {
        f"{sample_id}/{file_name}"
        for sample_id in selection["ordered_sample_ids"]
        for file_name in REQUIRED_SAMPLE_FILES
    }
    observed_relative_keys: set[str] = set()
    for entry in outputs["inventory"]:
        if not isinstance(entry, dict) or set(entry) != {"relative_key", "bytes", "sha256"}:
            raise PrepublicationError("pre-publication output entry is noncanonical")
        if (
            not isinstance(entry["relative_key"], str)
            or not isinstance(entry["bytes"], int)
            or isinstance(entry["bytes"], bool)
            or entry["bytes"] <= 0
        ):
            raise PrepublicationError("pre-publication output entry is invalid")
        _require_sha256(entry["sha256"], "output entry sha256")
        observed_relative_keys.add(entry["relative_key"])
    if observed_relative_keys != expected_relative_keys or len(observed_relative_keys) != len(
        outputs["inventory"]
    ):
        raise PrepublicationError("pre-publication output keys are not the exact 8x4 set")
    reproducibility = payload["reproducibility"]
    if not isinstance(reproducibility, dict) or reproducibility != {
        "clean_checkout_verified": True,
        "complete_source_preflight_verified": True,
        "second_pass_written": 0,
        "second_pass_skipped": GATE_B_SAMPLE_COUNT,
        "second_pass_failed": 0,
        "exact_byte_resume_verified": True,
        "output_census_verified": True,
        "equivalence": "byte-identical",
    }:
        raise PrepublicationError("pre-publication reproducibility claim is invalid")
    if payload["s3_publication"] != {
        "authorized": False,
        "attempted": False,
        "status": "NOT_AUTHORIZED_NOT_ATTEMPTED",
        "required_formal_schema": FORMAL_RUN_MANIFEST_SCHEMA,
    }:
        raise PrepublicationError("pre-publication artifact misstates S3 publication")
    try:
        sealed = datetime.strptime(payload["sealed_at_utc"], SEALED_TIME).replace(
            tzinfo=timezone.utc
        )
    except (TypeError, ValueError) as error:
        raise PrepublicationError("pre-publication seal time is invalid") from error
    if sealed.strftime(SEALED_TIME) != payload["sealed_at_utc"]:
        raise PrepublicationError("pre-publication seal time is noncanonical")
    run_identity = {
        "identity": identity,
        "sources": sources,
        "selection": selection,
        "invocation": payload["invocation"],
    }
    if payload["generation_run_id"] != _sha256_bytes(
        _canonical_identity_bytes(run_identity)
    ):
        raise PrepublicationError("pre-publication generation run ID is invalid")


def _marker_for(path: Path, payload_bytes: bytes, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": PREPUBLICATION_MARKER_SCHEMA,
        "protocol": PREPUBLICATION_PROTOCOL,
        "state": PREPUBLICATION_STATE,
        "audit": {
            "file": Path(path).name,
            "bytes": len(payload_bytes),
            "sha256": _sha256_bytes(payload_bytes),
        },
        "bindings": {
            "pipeline_commit": payload["identity"]["code_commit"],
            "source_manifest_sha256": payload["sources"]["source_manifest_sha256"],
            "raw_acquisition_receipt_sha256": payload["sources"][
                "raw_acquisition_receipt_sha256"
            ],
            "raw_inventory_sha256": payload["sources"]["raw_inventory_sha256"],
            "gate_b_selection_sha256": payload["selection"]["sha256"],
            "output_inventory_sha256": payload["outputs"]["inventory_sha256"],
            "output_sample_count": payload["outputs"]["sample_count"],
            "output_object_count": payload["outputs"]["payload_object_count"],
        },
    }


def verify_prepublication_publication(
    path: Path,
    *,
    expected_commit: str | None = None,
    expected_selection_sha256: str | None = None,
    verify_local_outputs: bool = False,
) -> dict[str, Any]:
    """Verify canonical payload/marker bytes and optionally the live local packet."""

    path = Path(path)
    marker_path = _marker_path(path)
    parent, directory_fd, opened = _stable_publication_directory(path.parent)
    try:
        _assert_publication_directory_stable(parent, directory_fd, opened)
        payload_bytes = _read_regular_at(directory_fd, path.name)
        marker_bytes = _read_regular_at(directory_fd, marker_path.name)
        _assert_publication_directory_stable(parent, directory_fd, opened)
        payload = json.loads(payload_bytes)
        marker = json.loads(marker_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PrepublicationError("cannot parse pre-publication evidence") from error
    finally:
        os.close(directory_fd)
    if payload_bytes != _canonical_json_bytes(payload) or marker_bytes != _canonical_json_bytes(
        marker
    ):
        raise PrepublicationError("pre-publication publication is not canonical JSON")
    _validate_payload(payload)
    if not isinstance(marker, dict) or set(marker) != {
        "schema_version",
        "protocol",
        "state",
        "audit",
        "bindings",
    }:
        raise PrepublicationError("pre-publication marker has noncanonical fields")
    if marker != _marker_for(path, payload_bytes, payload):
        raise PrepublicationError("pre-publication marker does not bind the audit")
    if expected_commit is not None and payload["identity"]["code_commit"] != expected_commit:
        raise PrepublicationError("pre-publication audit binds the wrong commit")
    if (
        expected_selection_sha256 is not None
        and payload["selection"]["sha256"] != expected_selection_sha256
    ):
        raise PrepublicationError("pre-publication audit binds the wrong selection")
    if verify_local_outputs:
        selection_payload = verify_selection_publication(
            Path(payload["selection"]["path"]),
            expected_selection_sha256=payload["selection"]["sha256"],
            expected_source_manifest_sha256=payload["sources"]["source_manifest_sha256"],
            expected_raw_acquisition_receipt_sha256=payload["sources"][
                "raw_acquisition_receipt_sha256"
            ],
            expected_raw_inventory_sha256=payload["sources"]["raw_inventory_sha256"],
            expected_pipeline_commit=payload["identity"]["code_commit"],
            expected_render_contract_sha256=payload["sources"][
                "render_contract_sha256"
            ],
        )
        observed = inventory_output_packet(
            Path(payload["outputs"]["local_output_root"]),
            selection=selection_payload,
            selection_sha256=payload["selection"]["sha256"],
            expected_commit=payload["identity"]["code_commit"],
        )
        expected_output = dict(payload["outputs"])
        expected_output.pop("local_output_root")
        if observed != expected_output:
            raise PrepublicationError("local output packet changed after sealing")
    return payload


def seal_gate_b_prepublication(
    output_path: Path,
    *,
    output_root: Path,
    selection_path: Path,
    expected_selection_sha256: str,
    generation_result: Mapping[str, Any],
    code_identity: Mapping[str, Any],
    environment: Mapping[str, Any],
    invocation: Mapping[str, Any],
    sealed_at_utc: str | None = None,
    precommit_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Seal the exact local packet after a successful second generator pass."""

    commit = code_identity.get("code_commit")
    if not isinstance(commit, str) or COMMIT.fullmatch(commit) is None:
        raise PrepublicationError("code identity has an invalid commit")
    try:
        selection = verify_selection_publication(
            selection_path,
            expected_selection_sha256=expected_selection_sha256,
            expected_source_manifest_sha256=generation_result.get("manifest_sha256"),
            expected_raw_acquisition_receipt_sha256=generation_result.get(
                "acquisition_receipt_sha256"
            ),
            expected_raw_inventory_sha256=generation_result.get("raw_inventory_sha256"),
            expected_pipeline_commit=commit,
            expected_render_contract_sha256=generation_result.get(
                "render_contract_sha256"
            ),
        )
    except (OSError, SelectionError, TypeError, ValueError) as error:
        raise PrepublicationError(f"cannot bind committed Gate B selection: {error}") from error
    _validate_resume_result(
        generation_result,
        selection=selection,
        expected_selection_sha256=expected_selection_sha256,
    )
    output_inventory = inventory_output_packet(
        output_root,
        selection=selection,
        selection_sha256=expected_selection_sha256,
        expected_commit=commit,
    )
    second_pass_inventory = {
        "sample_count": GATE_B_SAMPLE_COUNT,
        "payload_object_count": len(generation_result["output_inventory"]),
        "payload_bytes": sum(
            int(entry["bytes"]) for entry in generation_result["output_inventory"]
        ),
        "inventory_sha256": generation_result["output_inventory_sha256"],
        "inventory": list(generation_result["output_inventory"]),
    }
    if second_pass_inventory != output_inventory:
        raise PrepublicationError(
            "output packet changed after the exact-byte second-pass validation"
        )
    selection_summary = {
        "path": str(Path(selection_path).resolve()),
        "sha256": expected_selection_sha256,
        "sample_count": selection["sample_count"],
        "selected_ordinals": list(selection["selected_ordinals"]),
        "ordered_sample_ids": [entry["sample_id"] for entry in selection["entries"]],
        "entry_sha256": {
            entry["sample_id"]: selection_entry_sha256(entry)
            for entry in selection["entries"]
        },
    }
    sources = {
        "source_manifest_path": invocation["arguments"][1],
        "source_manifest_sha256": generation_result["manifest_sha256"],
        "render_contract_sha256": generation_result["render_contract_sha256"],
        "raw_inventory_path": invocation["arguments"][7],
        "raw_inventory_sha256": generation_result["raw_inventory_sha256"],
        "raw_acquisition_receipt_sha256": generation_result[
            "acquisition_receipt_sha256"
        ],
        "raw_objects_version_bound": True,
    }
    run_identity = {
        "identity": dict(code_identity),
        "sources": sources,
        "selection": selection_summary,
        "invocation": dict(invocation),
    }
    if sealed_at_utc is None and Path(output_path).exists():
        try:
            prior = json.loads(_read_regular(Path(output_path)))
            if prior.get("schema_version") == PREPUBLICATION_SCHEMA:
                sealed_at_utc = prior.get("sealed_at_utc")
        except (UnicodeDecodeError, json.JSONDecodeError, PrepublicationError):
            pass
    if sealed_at_utc is None:
        sealed_at_utc = datetime.now(timezone.utc).strftime(SEALED_TIME)
    payload = {
        "schema_version": PREPUBLICATION_SCHEMA,
        "workflow": WORKFLOW,
        "scope": "local-gate-b-prepublication-only",
        "task": TASK,
        "generation_run_id": _sha256_bytes(_canonical_identity_bytes(run_identity)),
        "identity": dict(code_identity),
        "environment": dict(environment),
        "sources": sources,
        "selection": selection_summary,
        "invocation": dict(invocation),
        "outputs": {
            "local_output_root": str(Path(output_root).resolve()),
            **output_inventory,
        },
        "reproducibility": {
            "clean_checkout_verified": True,
            "complete_source_preflight_verified": True,
            "second_pass_written": 0,
            "second_pass_skipped": GATE_B_SAMPLE_COUNT,
            "second_pass_failed": 0,
            "exact_byte_resume_verified": True,
            "output_census_verified": True,
            "equivalence": "byte-identical",
        },
        "s3_publication": {
            "authorized": False,
            "attempted": False,
            "status": "NOT_AUTHORIZED_NOT_ATTEMPTED",
            "required_formal_schema": FORMAL_RUN_MANIFEST_SCHEMA,
        },
        "sealed_at_utc": sealed_at_utc,
    }
    _validate_payload(payload)
    payload_bytes = _canonical_json_bytes(payload)
    marker = _marker_for(Path(output_path), payload_bytes, payload)
    _publish_prepublication(
        Path(output_path),
        payload_bytes,
        _canonical_json_bytes(marker),
        precommit_check=precommit_check,
    )
    verified = verify_prepublication_publication(
        output_path,
        expected_commit=commit,
        expected_selection_sha256=expected_selection_sha256,
        verify_local_outputs=True,
    )
    return {
        "audit_path": str(Path(output_path).resolve()),
        "marker_path": str(_marker_path(Path(output_path)).resolve()),
        "audit_bytes": len(payload_bytes),
        "audit_sha256": _sha256_bytes(payload_bytes),
        "generation_run_id": verified["generation_run_id"],
        "sample_count": verified["outputs"]["sample_count"],
        "payload_object_count": verified["outputs"]["payload_object_count"],
        "s3_publication_status": verified["s3_publication"]["status"],
    }


__all__ = [
    "PREPUBLICATION_SCHEMA",
    "PrepublicationError",
    "canonical_generation_invocation",
    "capture_runtime_environment",
    "compute_code_identity",
    "inventory_output_packet",
    "seal_gate_b_prepublication",
    "verify_prepublication_publication",
]
