"""Resumable, fail-closed local payload observations for Task 279 episodes.

The pointer census is publisher-declared metadata.  Receipts from this module
are local payload/structure checks, but deliberately make no privacy or Gate B
claim. Work and receipt directories are a trusted single-user boundary, not an
adversarial multi-tenant filesystem sandbox.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urljoin, urlsplit

import cv2
import h5py
import numpy as np

from .config import DEFAULT_CONFIG
from .models import FormalEpisodeRecord
from .selection import (
    EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256,
    FORMAL_EPISODE_COUNT,
    load_formal_episode_evidence,
)
from .upstream_census import (
    EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256,
    load_upstream_pointer_census,
)


DOWNLOAD_META_SCHEMA = "task279-full-source-download-meta/1"
EPISODE_RECEIPT_SCHEMA = "task279-full-source-local-observation/1"
AGGREGATE_SCHEMA = "task279-full-source-local-progress-index/1"
MODEL_SCOPE_RESOLVE_ROOT = (
    "https://www.modelscope.cn/datasets/"
    "X-Humanoid/RoboMIND2.0-Agilex-mobile/resolve/"
    "d4869e71d3f01c8872da04a4a4837d68016fdf8e/"
)
CAMERA_STREAMS = (
    "camera_front",
    "camera_left",
    "camera_right",
)
STATE_DATASETS = (
    "puppet/arm_left_position_align/data",
    "puppet/arm_right_position_align/data",
)
TIMESTAMP_DATASET = "camera_observations/timestamp"
INSTRUCTION_GROUP = "/metadata"
INSTRUCTION_ATTRIBUTE = "language_instruction"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
CONTENT_RANGE_PATTERN = re.compile(r"^bytes ([0-9]+)-([0-9]+)/([0-9]+)$")
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_REDIRECTS = 5
ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "www.modelscope.cn",
        "cdn-lfs-cn-1.modelscope.cn",
    }
)
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _load_json(path: Path, *, label: str) -> Any:
    _require_regular(path, label=label)
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not canonical JSON") from error


def _absolute(path: str | Path) -> Path:
    return Path(os.path.abspath(path))


def _require_plain_directory(path: Path, *, label: str) -> None:
    # Do not walk system ancestors: on macOS /var is intentionally a symlink to
    # /private/var.  The caller-controlled directory itself must still be real.
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"{label} must be a real non-symlink directory")


def _require_regular(path: Path, *, label: str, allow_empty: bool = False) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"{label} is missing") from error
    if not stat.S_ISREG(metadata.st_mode) or (
        not allow_empty and metadata.st_size <= 0
    ):
        raise ValueError(f"{label} must be a regular non-symlink file")


def _existing_payload(path: Path, payload: bytes, *, label: str) -> bool:
    if path.is_symlink():
        raise FileExistsError(f"refusing {label} symlink: {path}")
    if not path.exists():
        return False
    _require_regular(path, label=label, allow_empty=True)
    if path.read_bytes() != payload:
        raise FileExistsError(f"refusing to overwrite different {label}: {path}")
    return True


def write_create_only_json(path: str | Path, value: Any, *, label: str) -> bool:
    """Create deterministic JSON, or accept an existing byte-identical file."""

    output = _absolute(path)
    payload = _json_bytes(value)
    _require_plain_directory(output.parent, label=f"{label} parent")
    if _existing_payload(output, payload, label=label):
        return False
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    linked = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
            linked = True
        except FileExistsError:
            if _existing_payload(output, payload, label=label):
                return False
            raise
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return True
    finally:
        temporary.unlink(missing_ok=True)
        if linked and output.is_symlink():
            raise FileExistsError(f"created {label} unexpectedly became a symlink")


def pinned_source_url(relative_path: str) -> str:
    """Return the sole accepted stable ModelScope URL for one pointer path."""

    expected_prefix = (
        "data/agilex_mobile/grab_blue_tray_and_place_on_right_shelf/"
        "success_episodes/"
    )
    if (
        not isinstance(relative_path, str)
        or not relative_path.startswith(expected_prefix)
        or not relative_path.endswith("/data/trajectory.hdf5")
        or relative_path.startswith("/")
        or "\\" in relative_path
        or any(part in {"", ".", ".."} for part in relative_path.split("/"))
        or any(ord(character) < 0x20 for character in relative_path)
    ):
        raise ValueError("formal source path is outside the exact pinned tree")
    return MODEL_SCOPE_RESOLVE_ROOT + quote(relative_path, safe="/")


def _validate_download_url(url: str) -> str:
    """Accept only the reviewed HTTPS ModelScope origin and LFS CDN."""

    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWED_DOWNLOAD_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or not parsed.path.startswith("/")
    ):
        raise ValueError("source redirect leaves the reviewed HTTPS host set")
    return url


def build_download_meta(episode: FormalEpisodeRecord) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": DOWNLOAD_META_SCHEMA,
        "episode_id": episode.episode_id,
        "source_repository": DEFAULT_CONFIG.source_repository,
        "source_revision": DEFAULT_CONFIG.source_revision,
        "relative_path": episode.source_pointer.relative_path,
        "source_url": pinned_source_url(episode.source_pointer.relative_path),
        "expected_size_bytes": episode.source_pointer.size_bytes,
        "expected_sha256": episode.source_pointer.sha256,
    }
    value["download_identity_sha256"] = canonical_sha256(value)
    return value


def validate_download_meta(value: Any, episode: FormalEpisodeRecord) -> dict[str, Any]:
    expected = build_download_meta(episode)
    if value != expected or set(value) != set(expected):
        raise ValueError("partial-download metadata differs from episode identity")
    return value


def load_trusted_formal_inputs(
    *,
    annotation_path: str | Path,
    upstream_pointer_census_path: str | Path,
    formal_episode_evidence_path: str | Path,
) -> tuple[dict[str, Any], tuple[FormalEpisodeRecord, ...]]:
    """Strictly load evidence rebound to both reviewed trust anchors."""

    # The existing loaders rebind content to reviewed digests.  These strict
    # parses additionally reject duplicate keys before any projection occurs.
    _load_json(_absolute(annotation_path), label="official sidecar")
    _load_json(_absolute(formal_episode_evidence_path), label="formal episode evidence")
    census = load_upstream_pointer_census(upstream_pointer_census_path)
    evidence, episodes = load_formal_episode_evidence(
        formal_episode_evidence_path,
        annotation_path=annotation_path,
        upstream_pointer_census=census,
        expected_upstream_pointer_census_sha256=(
            EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
        ),
    )
    if (
        evidence.get("formal_episode_evidence_sha256")
        != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256
    ):
        raise ValueError("formal episode evidence differs from the reviewed digest")
    return evidence, episodes


def _prepare_partial(
    part_path: Path,
    meta_path: Path,
    episode: FormalEpisodeRecord,
) -> tuple[dict[str, Any], int]:
    _require_plain_directory(part_path.parent, label="download work directory")
    if meta_path.parent != part_path.parent:
        raise ValueError("partial payload and identity metadata must share a directory")
    if part_path.is_symlink() or meta_path.is_symlink():
        raise ValueError("partial payload paths must not be symlinks")
    part_exists = part_path.exists()
    meta_exists = meta_path.exists()
    expected_meta = build_download_meta(episode)
    if meta_exists:
        validate_download_meta(
            _load_json(meta_path, label="partial-download metadata"), episode
        )
        if part_exists:
            _require_regular(part_path, label="partial payload", allow_empty=True)
        else:
            # A crash between metadata creation and payload creation is safe to
            # resume as an empty, already identity-bound partial.
            try:
                with part_path.open("xb") as handle:
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError as error:
                raise FileExistsError(
                    "partial payload appeared during recovery"
                ) from error
    elif part_exists:
        raise ValueError("partial payload exists without identity metadata")
    else:
        write_create_only_json(
            meta_path, expected_meta, label="partial-download metadata"
        )
        try:
            with part_path.open("xb") as handle:
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as error:
            raise FileExistsError("partial payload appeared during creation") from error
    size = part_path.stat().st_size
    if size > episode.source_pointer.size_bytes:
        raise ValueError("partial payload exceeds the exact pointer length")
    return expected_meta, size


def _header(response: Any, name: str) -> str | None:
    value = response.headers.get(name)
    if value is None:
        value = response.headers.get(name.lower())
    return str(value).strip() if value is not None else None


def _content_length(response: Any) -> int | None:
    value = _header(response, "Content-Length")
    if value is None or not value.isdigit():
        return None
    return int(value)


def _response_mode(response: Any, *, offset: int, expected_size: int) -> str:
    status = response.status_code
    if status == 416:
        if offset != expected_size:
            raise ValueError("HTTP 416 is valid only for a complete local payload")
        return "complete"
    if status == 206:
        match = CONTENT_RANGE_PATTERN.fullmatch(
            _header(response, "Content-Range") or ""
        )
        if match is None:
            raise ValueError("HTTP 206 lacks an exact Content-Range")
        start, end, total = (int(item) for item in match.groups())
        if (
            start != offset
            or end != expected_size - 1
            or total != expected_size
            or _content_length(response) != expected_size - offset
        ):
            raise ValueError("HTTP 206 range differs from the exact requested suffix")
        return "append"
    if status == 200:
        if _content_length(response) != expected_size:
            raise ValueError("HTTP 200 full response length differs from the pointer")
        return "reset"
    raise ValueError(f"unexpected HTTP status {status} from pinned ModelScope source")


def _remaining_deadline(
    deadline_guard: Callable[[], float] | None,
) -> float | None:
    if deadline_guard is None:
        return None
    remaining = deadline_guard()
    if (
        isinstance(remaining, bool)
        or not isinstance(remaining, (int, float))
        or not math.isfinite(float(remaining))
        or float(remaining) <= 0
    ):
        raise TimeoutError("Task 279 hard-stop deadline was reached")
    return float(remaining)


def _deadline_timeout(
    timeout: tuple[float, float], deadline_guard: Callable[[], float] | None
) -> tuple[float, float]:
    remaining = _remaining_deadline(deadline_guard)
    if remaining is None:
        return timeout
    return (min(float(timeout[0]), remaining), min(float(timeout[1]), remaining))


def _iter_response_bytes(
    response: Any, *, deadline_guard: Callable[[], float] | None
) -> Iterator[bytes]:
    iterator = iter(response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES))
    while True:
        _remaining_deadline(deadline_guard)
        try:
            chunk = next(iterator)
        except StopIteration:
            break
        _remaining_deadline(deadline_guard)
        if not isinstance(chunk, bytes):
            raise ValueError("source response yielded a non-byte chunk")
        if chunk:
            yield chunk


def _write_response(
    response: Any,
    *,
    part_path: Path,
    mode: str,
    offset: int,
    expected_size: int,
    deadline_guard: Callable[[], float] | None,
) -> None:
    if mode == "complete":
        return
    start = offset if mode == "append" else 0
    file_mode = "r+b"
    with part_path.open(file_mode) as handle:
        handle.seek(start)
        if mode == "reset":
            handle.truncate(0)
        written = start
        for chunk in _iter_response_bytes(response, deadline_guard=deadline_guard):
            written += len(chunk)
            if written > expected_size:
                raise ValueError("source response exceeds the exact pointer length")
            handle.write(chunk)
        _remaining_deadline(deadline_guard)
        handle.flush()
        os.fsync(handle.fileno())
        _remaining_deadline(deadline_guard)
    if part_path.stat().st_size != expected_size:
        raise ValueError("source response ended before the exact pointer length")


def download_exact_payload(
    episode: FormalEpisodeRecord,
    *,
    part_path: str | Path,
    meta_path: str | Path,
    session: Any,
    timeout: tuple[float, float] = (15.0, 120.0),
    deadline_guard: Callable[[], float] | None = None,
) -> Path:
    """Resume one exact object, following redirects without persisting secrets."""

    part = _absolute(part_path)
    meta = _absolute(meta_path)
    identity, offset = _prepare_partial(part, meta, episode)
    expected_size = episode.source_pointer.size_bytes
    expected_sha256 = episode.source_pointer.sha256
    _remaining_deadline(deadline_guard)
    if offset == expected_size:
        if sha256_file(part) != expected_sha256:
            raise ValueError(
                "complete partial payload SHA-256 differs from its LFS OID"
            )
        return part

    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    source_url = _validate_download_url(identity["source_url"])
    response = None
    try:
        for redirect_count in range(MAX_REDIRECTS + 1):
            request_timeout = _deadline_timeout(timeout, deadline_guard)
            response = session.get(
                source_url,
                headers=headers,
                stream=True,
                allow_redirects=False,
                timeout=request_timeout,
            )
            _remaining_deadline(deadline_guard)
            if response.status_code not in REDIRECT_STATUSES:
                break
            location = _header(response, "Location")
            response.close()
            response = None
            if location is None or redirect_count == MAX_REDIRECTS:
                raise ValueError("pinned ModelScope redirect chain is invalid")
            source_url = _validate_download_url(urljoin(source_url, location))
        if response is None:
            raise ValueError("pinned ModelScope source returned no payload")
    except ValueError:
        raise
    except Exception:
        # Never surface an exception that may contain a signed redirect URL.
        raise ValueError("pinned ModelScope source request failed") from None
    try:
        try:
            encoding = _header(response, "Content-Encoding")
            if encoding not in (None, "", "identity"):
                raise ValueError(
                    "source response applies an unsupported content encoding"
                )
            mode = _response_mode(response, offset=offset, expected_size=expected_size)
            _write_response(
                response,
                part_path=part,
                mode=mode,
                offset=offset,
                expected_size=expected_size,
                deadline_guard=deadline_guard,
            )
        except ValueError:
            raise
        except Exception:
            # Streaming errors can include the redirect target in their text.
            raise ValueError("pinned ModelScope source stream failed") from None
    finally:
        try:
            if response is not None:
                response.close()
        except Exception:
            pass
    _remaining_deadline(deadline_guard)
    if part.stat().st_size != expected_size or sha256_file(part) != expected_sha256:
        raise ValueError("downloaded payload differs from the exact Git-LFS identity")
    _remaining_deadline(deadline_guard)
    validate_download_meta(_load_json(meta, label="partial-download metadata"), episode)
    return part


def _decode_instruction(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise ValueError("embedded instruction must be scalar")
        value = value[()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("embedded instruction is not UTF-8") from error
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("embedded instruction must be non-empty trimmed UTF-8")
    return value


def _encoded_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, np.ndarray) and value.dtype == np.uint8:
        payload = value.tobytes(order="C")
    elif isinstance(value, np.void):
        payload = bytes(value)
    else:
        raise ValueError("encoded RGB payload must contain bytes or uint8 values")
    if not payload:
        raise ValueError("encoded RGB payload is empty")
    return payload


def _audit_finite_matrix(dataset: h5py.Dataset, *, rows: int) -> None:
    if dataset.shape != (rows, 6) or not np.issubdtype(dataset.dtype, np.number):
        raise ValueError("puppet state dataset must have numeric shape [N, 6]")
    for start in range(0, rows, 4096):
        if not np.isfinite(dataset[start : start + 4096]).all():
            raise ValueError("puppet state dataset contains non-finite values")


def _audit_timestamps(dataset: h5py.Dataset, *, rows: int) -> tuple[int, int]:
    if dataset.shape != (rows,) or not np.issubdtype(dataset.dtype, np.number):
        raise ValueError("camera timestamps must have numeric shape [N]")
    values = np.asarray(dataset[:])
    if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
        raise ValueError("camera timestamps must be finite and nondecreasing")
    unique = int(np.unique(values).size)
    return unique, rows - unique


def _sequence_hasher_update(digest: Any, payload_sha256: str, size: int) -> None:
    digest.update(size.to_bytes(8, byteorder="big", signed=False))
    digest.update(bytes.fromhex(payload_sha256))


def _require_internal_hdf5_object(
    handle: h5py.File,
    object_path: str,
    *,
    expected_type: type[h5py.Dataset] | type[h5py.Group],
) -> h5py.Dataset | h5py.Group:
    """Resolve only an all-hard-link path owned by the opened root file."""

    components = tuple(part for part in object_path.split("/") if part)
    if not components:
        raise ValueError("HDF5 required object path is empty")
    current = ""
    resolved: h5py.Dataset | h5py.Group | None = None
    for component in components:
        current = f"{current}/{component}"
        link = handle.get(current, getlink=True)
        if not isinstance(link, h5py.HardLink):
            raise ValueError(
                f"HDF5 required object path is not all internal hard links: {object_path}"
            )
        resolved = handle.get(current)
        if resolved is None or resolved.file.id != handle.id:
            raise ValueError(
                f"HDF5 required object resolves outside the root file: {object_path}"
            )
    if not isinstance(resolved, expected_type):
        raise ValueError(f"HDF5 required object has the wrong type: {object_path}")
    return resolved


def audit_episode_payload(
    path: str | Path,
    episode: FormalEpisodeRecord,
) -> dict[str, Any]:
    """Verify one complete HDF5 payload against formal episode evidence."""

    source = _absolute(path)
    _require_regular(source, label="formal source payload")
    if source.stat().st_size != episode.source_pointer.size_bytes:
        raise ValueError("formal source payload size differs from its LFS pointer")
    payload_sha256 = sha256_file(source)
    if payload_sha256 != episode.source_pointer.sha256:
        raise ValueError("formal source payload SHA-256 differs from its LFS OID")
    mapping = episode.sampled_frame_mapping
    rows = episode.trajectory_length
    if (
        not mapping
        or mapping[0] != 0
        or mapping[-1] != rows - 1
        or any(index < 0 or index >= rows for index in mapping)
        or any(right <= left for left, right in zip(mapping, mapping[1:]))
    ):
        raise ValueError("formal sampled-frame mapping is not exact for N")

    unique_payloads: set[str] = set()
    decoded_payloads = 0
    stream_records: list[dict[str, Any]] = []
    with h5py.File(source, "r") as handle:
        required = (
            TIMESTAMP_DATASET,
            *STATE_DATASETS,
            *(f"camera_observations/color_images/{view}" for view in CAMERA_STREAMS),
        )
        for dataset_path in required:
            dataset = _require_internal_hdf5_object(
                handle, dataset_path, expected_type=h5py.Dataset
            )
            if dataset.external is not None or dataset.is_virtual:
                raise ValueError(
                    f"HDF5 required dataset uses external or virtual storage: {dataset_path}"
                )
        metadata = _require_internal_hdf5_object(
            handle, INSTRUCTION_GROUP, expected_type=h5py.Group
        )
        if INSTRUCTION_ATTRIBUTE not in metadata.attrs:
            raise ValueError("HDF5 metadata instruction attribute is missing")
        trajectory_length = metadata.attrs.get("trajectory_length")
        if (
            isinstance(trajectory_length, (bool, np.bool_))
            or not isinstance(trajectory_length, (int, np.integer))
            or int(trajectory_length) != rows
        ):
            raise ValueError("HDF5 metadata trajectory_length differs from N")
        instruction = _decode_instruction(metadata.attrs[INSTRUCTION_ATTRIBUTE])
        if instruction != episode.instruction:
            raise ValueError(
                "embedded instruction differs from formal episode evidence"
            )
        for dataset_path in STATE_DATASETS:
            _audit_finite_matrix(handle[dataset_path], rows=rows)
        timestamp_unique, timestamp_duplicates = _audit_timestamps(
            handle[TIMESTAMP_DATASET], rows=rows
        )

        for view in CAMERA_STREAMS:
            dataset_path = f"camera_observations/color_images/{view}"
            stream = handle[dataset_path]
            if stream.shape != (rows,):
                raise ValueError("RGB camera stream shape must be exactly [N]")
            stream_unique: set[str] = set()
            sequence_digest = hashlib.sha256()
            encoded_bytes = 0
            for index in range(rows):
                payload = _encoded_bytes(stream[index])
                encoded_bytes += len(payload)
                digest = hashlib.sha256(payload).hexdigest()
                _sequence_hasher_update(sequence_digest, digest, len(payload))
                stream_unique.add(digest)
                if digest not in unique_payloads:
                    frame = cv2.imdecode(
                        np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if frame is None or frame.shape != (480, 640, 3):
                        raise ValueError(
                            "decoded RGB payload must have shape [480, 640, 3]"
                        )
                    unique_payloads.add(digest)
                    decoded_payloads += 1
            stream_records.append(
                {
                    "view": view,
                    "dataset": dataset_path,
                    "frame_count": rows,
                    "encoded_bytes": encoded_bytes,
                    "unique_payload_count": len(stream_unique),
                    "encoded_sequence_sha256": sequence_digest.hexdigest(),
                    "unique_payload_set_sha256": canonical_sha256(
                        sorted(stream_unique)
                    ),
                }
            )

    return {
        "payload": {
            "size_bytes": episode.source_pointer.size_bytes,
            "sha256": payload_sha256,
        },
        "hdf5": {
            "trajectory_length": rows,
            "state_datasets": list(STATE_DATASETS),
            "state_shape": [rows, 6],
            "timestamp_dataset": TIMESTAMP_DATASET,
            "timestamp_unique_count": timestamp_unique,
            "timestamp_duplicate_count": timestamp_duplicates,
            "instruction_group": INSTRUCTION_GROUP,
            "instruction_attribute": INSTRUCTION_ATTRIBUTE,
            "instruction_sha256": hashlib.sha256(
                episode.instruction.encode("utf-8")
            ).hexdigest(),
        },
        "sampled_frame_mapping": {
            "count": len(mapping),
            "first_raw_index": mapping[0],
            "last_raw_index": mapping[-1],
            "sha256": canonical_sha256(list(mapping)),
        },
        "rgb_streams": stream_records,
        "rgb_payload_count": rows * len(CAMERA_STREAMS),
        "globally_unique_rgb_payload_count": len(unique_payloads),
        "decoded_unique_rgb_payload_count": decoded_payloads,
        "checks_passed": True,
    }


def build_episode_receipt(
    episode: FormalEpisodeRecord,
    audit: dict[str, Any],
    *,
    formal_episode_evidence_sha256: str,
) -> dict[str, Any]:
    """Checksum one local observation; this is not an authenticity signature."""

    if formal_episode_evidence_sha256 != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256:
        raise ValueError("episode receipt requires the reviewed formal evidence")
    _validate_audit_record(audit, episode)
    value: dict[str, Any] = {
        "schema_version": EPISODE_RECEIPT_SCHEMA,
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "source_repository": DEFAULT_CONFIG.source_repository,
        "source_revision": DEFAULT_CONFIG.source_revision,
        "upstream_pointer_census_sha256": (EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256),
        "formal_episode_evidence_sha256": formal_episode_evidence_sha256,
        "episode_id": episode.episode_id,
        "source_pointer": episode.source_pointer.safe_record(),
        "sidecar_record_sha256": episode.sidecar_record_sha256,
        "audit": audit,
        "privacy_status": episode.privacy_status,
        "observation_status": "unsealed-local-observation",
        "claims": {
            "trusted_payload_verified": False,
            "trusted_hdf5_verified": False,
            "trusted_media_verified": False,
            "corpus_privacy_verified": False,
            "deduplication_completed": False,
            "formal_candidate_count_derived": False,
            "formal_gate_b_evidence": False,
        },
        "schema_valid": True,
    }
    value["episode_receipt_sha256"] = canonical_sha256(value)
    return value


def validate_episode_receipt(
    value: Any,
    episode: FormalEpisodeRecord,
    *,
    formal_episode_evidence_sha256: str,
) -> dict[str, Any]:
    if formal_episode_evidence_sha256 != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256:
        raise ValueError("episode receipt requires the reviewed formal evidence")
    expected_fields = {
        "schema_version",
        "task",
        "source_repository",
        "source_revision",
        "upstream_pointer_census_sha256",
        "formal_episode_evidence_sha256",
        "episode_id",
        "source_pointer",
        "sidecar_record_sha256",
        "audit",
        "privacy_status",
        "observation_status",
        "claims",
        "schema_valid",
        "episode_receipt_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError("episode receipt has unexpected fields")
    unsigned = dict(value)
    digest = unsigned.pop("episode_receipt_sha256")
    if (
        not isinstance(digest, str)
        or not SHA256_PATTERN.fullmatch(digest)
        or canonical_sha256(unsigned) != digest
    ):
        raise ValueError("episode receipt digest is invalid")
    identity = {
        "schema_version": value["schema_version"],
        "task": value["task"],
        "source_repository": value["source_repository"],
        "source_revision": value["source_revision"],
        "upstream_pointer_census_sha256": value["upstream_pointer_census_sha256"],
        "formal_episode_evidence_sha256": value["formal_episode_evidence_sha256"],
        "episode_id": value["episode_id"],
        "source_pointer": value["source_pointer"],
        "sidecar_record_sha256": value["sidecar_record_sha256"],
        "privacy_status": value["privacy_status"],
        "observation_status": value["observation_status"],
        "claims": value["claims"],
        "schema_valid": value["schema_valid"],
    }
    expected_identity = {
        "schema_version": EPISODE_RECEIPT_SCHEMA,
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "source_repository": DEFAULT_CONFIG.source_repository,
        "source_revision": DEFAULT_CONFIG.source_revision,
        "upstream_pointer_census_sha256": (EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256),
        "formal_episode_evidence_sha256": formal_episode_evidence_sha256,
        "episode_id": episode.episode_id,
        "source_pointer": episode.source_pointer.safe_record(),
        "sidecar_record_sha256": episode.sidecar_record_sha256,
        "privacy_status": episode.privacy_status,
        "observation_status": "unsealed-local-observation",
        "claims": {
            "trusted_payload_verified": False,
            "trusted_hdf5_verified": False,
            "trusted_media_verified": False,
            "corpus_privacy_verified": False,
            "deduplication_completed": False,
            "formal_candidate_count_derived": False,
            "formal_gate_b_evidence": False,
        },
        "schema_valid": True,
    }
    if identity != expected_identity:
        raise ValueError("episode receipt identity or claims differ from evidence")
    _validate_audit_record(value["audit"], episode)
    return value


def _positive_non_bool_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _canonical_digest(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a canonical SHA-256")
    return value


def _validate_audit_record(audit: Any, episode: FormalEpisodeRecord) -> None:
    expected_fields = {
        "payload",
        "hdf5",
        "sampled_frame_mapping",
        "rgb_streams",
        "rgb_payload_count",
        "globally_unique_rgb_payload_count",
        "decoded_unique_rgb_payload_count",
        "checks_passed",
    }
    if not isinstance(audit, dict) or set(audit) != expected_fields:
        raise ValueError("episode payload audit has unexpected fields")
    if audit["payload"] != {
        "size_bytes": episode.source_pointer.size_bytes,
        "sha256": episode.source_pointer.sha256,
    }:
        raise ValueError("episode receipt does not bind the exact payload")
    rows = episode.trajectory_length
    expected_hdf5 = {
        "trajectory_length": rows,
        "state_datasets": list(STATE_DATASETS),
        "state_shape": [rows, 6],
        "timestamp_dataset": TIMESTAMP_DATASET,
        "instruction_group": INSTRUCTION_GROUP,
        "instruction_attribute": INSTRUCTION_ATTRIBUTE,
        "instruction_sha256": hashlib.sha256(
            episode.instruction.encode("utf-8")
        ).hexdigest(),
    }
    hdf5 = audit["hdf5"]
    if not isinstance(hdf5, dict) or set(hdf5) != {
        *expected_hdf5,
        "timestamp_unique_count",
        "timestamp_duplicate_count",
    }:
        raise ValueError("episode HDF5 audit has unexpected fields")
    if any(hdf5[field] != expected for field, expected in expected_hdf5.items()):
        raise ValueError("episode HDF5 audit differs from formal evidence")
    unique_timestamps = _positive_non_bool_int(
        hdf5["timestamp_unique_count"], label="timestamp unique count"
    )
    duplicate_timestamps = hdf5["timestamp_duplicate_count"]
    if (
        isinstance(duplicate_timestamps, bool)
        or not isinstance(duplicate_timestamps, int)
        or duplicate_timestamps < 0
        or unique_timestamps + duplicate_timestamps != rows
    ):
        raise ValueError("timestamp audit counts are inconsistent with N")
    mapping = audit["sampled_frame_mapping"]
    expected_mapping = {
        "count": len(episode.sampled_frame_mapping),
        "first_raw_index": 0,
        "last_raw_index": rows - 1,
        "sha256": canonical_sha256(list(episode.sampled_frame_mapping)),
    }
    if mapping != expected_mapping:
        raise ValueError("receipt sampled-frame mapping differs from evidence")
    streams = audit["rgb_streams"]
    if not isinstance(streams, list) or len(streams) != len(CAMERA_STREAMS):
        raise ValueError("receipt must contain exactly three RGB stream audits")
    total_unique_bound = 0
    for stream, view in zip(streams, CAMERA_STREAMS):
        if not isinstance(stream, dict) or set(stream) != {
            "view",
            "dataset",
            "frame_count",
            "encoded_bytes",
            "unique_payload_count",
            "encoded_sequence_sha256",
            "unique_payload_set_sha256",
        }:
            raise ValueError("RGB stream audit has unexpected fields")
        if (
            stream["view"] != view
            or stream["dataset"] != f"camera_observations/color_images/{view}"
            or stream["frame_count"] != rows
        ):
            raise ValueError("RGB stream audit identity or length differs from N")
        _positive_non_bool_int(stream["encoded_bytes"], label="encoded byte count")
        unique = _positive_non_bool_int(
            stream["unique_payload_count"], label="unique RGB payload count"
        )
        if unique > rows:
            raise ValueError("unique RGB payload count exceeds stream length")
        total_unique_bound += unique
        _canonical_digest(
            stream["encoded_sequence_sha256"], label="RGB sequence digest"
        )
        _canonical_digest(
            stream["unique_payload_set_sha256"], label="RGB payload-set digest"
        )
    global_unique = _positive_non_bool_int(
        audit["globally_unique_rgb_payload_count"],
        label="global unique RGB payload count",
    )
    decoded_unique = _positive_non_bool_int(
        audit["decoded_unique_rgb_payload_count"],
        label="decoded unique RGB payload count",
    )
    if (
        audit["rgb_payload_count"] != rows * len(CAMERA_STREAMS)
        or global_unique != decoded_unique
        or global_unique > total_unique_bound
        or audit["checks_passed"] is not True
    ):
        raise ValueError("RGB audit counts or completion flag are inconsistent")


def load_episode_receipt(
    path: str | Path,
    episode: FormalEpisodeRecord,
    *,
    formal_episode_evidence_sha256: str,
) -> dict[str, Any]:
    return validate_episode_receipt(
        _load_json(_absolute(path), label="episode receipt"),
        episode,
        formal_episode_evidence_sha256=formal_episode_evidence_sha256,
    )


def _safe_episode_filename(episode: FormalEpisodeRecord) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", episode.episode_id):
        raise ValueError("episode ID is unsafe for a local receipt filename")
    return episode.episode_id


def process_episode(
    episode: FormalEpisodeRecord,
    *,
    work_directory: str | Path,
    receipt_directory: str | Path,
    formal_episode_evidence_sha256: str,
    session: Any,
    cleanup_payload: bool = True,
    timeout: tuple[float, float] = (15.0, 120.0),
) -> dict[str, Any]:
    work = _absolute(work_directory)
    receipts = _absolute(receipt_directory)
    _require_plain_directory(work, label="download work directory")
    _require_plain_directory(receipts, label="episode receipt directory")
    name = _safe_episode_filename(episode)
    receipt_path = receipts / f"{name}.json"
    if receipt_path.exists() or receipt_path.is_symlink():
        receipt = load_episode_receipt(
            receipt_path,
            episode,
            formal_episode_evidence_sha256=formal_episode_evidence_sha256,
        )
        if cleanup_payload:
            _cleanup_after_valid_receipt(
                episode,
                part_path=work / f"{name}.trajectory.hdf5.part",
                meta_path=work / f"{name}.trajectory.hdf5.part.meta.json",
            )
        return receipt

    part_path = work / f"{name}.trajectory.hdf5.part"
    meta_path = work / f"{name}.trajectory.hdf5.part.meta.json"
    payload = download_exact_payload(
        episode,
        part_path=part_path,
        meta_path=meta_path,
        session=session,
        timeout=timeout,
    )
    audit = audit_episode_payload(payload, episode)
    receipt = build_episode_receipt(
        episode,
        audit,
        formal_episode_evidence_sha256=formal_episode_evidence_sha256,
    )
    write_create_only_json(receipt_path, receipt, label="episode receipt")
    validated = load_episode_receipt(
        receipt_path,
        episode,
        formal_episode_evidence_sha256=formal_episode_evidence_sha256,
    )
    if cleanup_payload:
        _cleanup_after_valid_receipt(episode, part_path=part_path, meta_path=meta_path)
    return validated


def _cleanup_after_valid_receipt(
    episode: FormalEpisodeRecord,
    *,
    part_path: Path,
    meta_path: Path,
) -> None:
    """Idempotently clean leftovers after a receipt has already validated.

    Re-running after interruption handles either one-file remainder.  The
    payload is deleted only after its complete size/SHA identity is rechecked.
    """

    if part_path.is_symlink() or meta_path.is_symlink():
        raise ValueError("cleanup paths must not be symlinks")
    if part_path.exists():
        _require_regular(part_path, label="audited payload")
        if (
            part_path.stat().st_size != episode.source_pointer.size_bytes
            or sha256_file(part_path) != episode.source_pointer.sha256
        ):
            raise ValueError("refusing cleanup of payload with an unverified identity")
    if meta_path.exists():
        validate_download_meta(
            _load_json(meta_path, label="partial-download metadata"), episode
        )
    # Removing the large payload first minimizes leaks.  A remaining identity
    # file is recognized and safely removed on the next receipt-backed run.
    if part_path.exists():
        part_path.unlink()
    if meta_path.exists():
        meta_path.unlink()


def build_aggregate(
    episodes: Iterable[FormalEpisodeRecord],
    *,
    receipt_directory: str | Path,
    formal_episode_evidence_sha256: str,
    full_scope_episode_count: int,
) -> dict[str, Any]:
    """Index unsealed local progress after every requested receipt validates."""

    if formal_episode_evidence_sha256 != EXPECTED_FORMAL_EPISODE_EVIDENCE_SHA256:
        raise ValueError("aggregate requires the reviewed formal episode evidence")
    records = tuple(episodes)
    if not records:
        raise ValueError("local source observation request must contain an episode")
    if full_scope_episode_count != FORMAL_EPISODE_COUNT:
        raise ValueError("Task 279 full scope must remain exactly 197 episodes")
    expected_ids = [
        f"grab_blue_tray_and_place_on_right_shelf_{index:06d}"
        for index in range(len(records))
    ]
    if [episode.episode_id for episode in records] != expected_ids:
        raise ValueError("bounded census episodes must be the canonical first N")
    receipts = _absolute(receipt_directory)
    _require_plain_directory(receipts, label="episode receipt directory")
    expected_files = {f"{_safe_episode_filename(episode)}.json" for episode in records}
    actual_files: set[str] = set()
    for path in receipts.iterdir():
        if path.suffix != ".json":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError("episode receipt inventory contains a non-regular JSON")
        actual_files.add(path.name)
    if actual_files != expected_files:
        raise ValueError("episode receipt inventory is missing or has unexpected JSON")
    entries: list[dict[str, Any]] = []
    for episode in records:
        name = _safe_episode_filename(episode)
        receipt = load_episode_receipt(
            receipts / f"{name}.json",
            episode,
            formal_episode_evidence_sha256=formal_episode_evidence_sha256,
        )
        entries.append(
            {
                "episode_id": episode.episode_id,
                "source_pointer": episode.source_pointer.safe_record(),
                "episode_receipt_sha256": receipt["episode_receipt_sha256"],
                "observation_status": "unsealed-local-observation",
            }
        )
    value: dict[str, Any] = {
        "schema_version": AGGREGATE_SCHEMA,
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "source_repository": DEFAULT_CONFIG.source_repository,
        "source_revision": DEFAULT_CONFIG.source_revision,
        "upstream_pointer_census_sha256": (EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256),
        "formal_episode_evidence_sha256": formal_episode_evidence_sha256,
        "scope": "full"
        if len(records) == full_scope_episode_count
        else "bounded-prefix",
        "requested_episode_count": len(records),
        "full_scope_episode_count": full_scope_episode_count,
        "locally_observed_payload_bytes": sum(
            episode.source_pointer.size_bytes for episode in records
        ),
        "episodes": entries,
        "observation_status": "unsealed-local-progress-index",
        "formal_ready": False,
        "claims": {
            "trusted_payload_verified": False,
            "trusted_hdf5_verified": False,
            "trusted_media_verified": False,
            "corpus_privacy_verified": False,
            "deduplication_completed": False,
            "formal_candidate_count_derived": False,
            "formal_gate_b_evidence": False,
        },
        "schema_valid": True,
    }
    value["local_progress_index_sha256"] = canonical_sha256(value)
    return value
