"""Offline VTE metadata selection plus explicit, guarded VTE media download."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Protocol
from urllib.error import URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import (
    VTE_DATASET_ID,
    VTE_DEMO_COUNT,
    VTE_DOWNLOAD_DEADLINE_SECONDS,
    VTE_LICENSE,
    VTE_MAX_ASSET_BYTES,
    VTE_MAX_COHORT_BYTES,
    VTE_MIN_FRAMES,
    VTE_REVISION,
    VTE_REVIEWED_VISUAL_PROFILES,
    VTE_SUBSET,
    VTE_TARGET_PROVENANCE,
    VTE_EXPECTED_RECORDS,
)
from .media import MediaDecision, normalize_text, validate_aligned_pair


UPSTREAM_COLUMNS = (
    "video",
    "prompt",
    "vace_video",
    "vace_video_mask",
    "vace_reference_image",
    "vace_style_image",
    "gt_text",
    "src_text",
)
SELECTOR_VERSION = "vte-bench-demo-selector-v1"
_STRATA = (("short", 1, 8), ("medium", 9, 20), ("long", 21, None))
if VTE_DEMO_COUNT != len(_STRATA):
    raise RuntimeError("VTE_DEMO_COUNT must equal the number of selector strata")


class VTEContractError(ValueError):
    """The pinned upstream CSV does not satisfy the offline demo contract."""


_APPROVED_DOWNLOAD_HOSTS = frozenset(
    ("huggingface.co", "cdn-lfs.huggingface.co", "us.aws.cdn.hf.co")
)
_DOWNLOAD_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class VTEBenchRecord:
    source_id: str
    input_path: str
    target_path: str
    mask_path: str
    reference_image_path: str
    style_image_path: str
    source_text: str
    target_text: str
    upstream_prompt: str


@dataclass(frozen=True)
class DownloadReceipt:
    """A local download fact containing only non-secret, portable fields."""

    logical_path: str
    resolved_url_host: str
    byte_size: int
    sha256: str
    etag: Optional[str] = None
    dataset_id: str = VTE_DATASET_ID
    revision: str = VTE_REVISION
    request_url_sha256: str = ""


class VTETransport(Protocol):
    def get(self, url: str): ...


def _validated_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise VTEContractError("download URL is malformed") from error
    if parsed.scheme != "https" or parsed.username is not None or parsed.password is not None:
        raise VTEContractError("download URL must use HTTPS without userinfo")
    if parsed.hostname not in _APPROVED_DOWNLOAD_HOSTS:
        raise VTEContractError("download URL host is not approved")
    return parsed.hostname


def _safe_etag_value(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    if re.fullmatch(r'"?[A-Za-z0-9._:-]{1,256}"?', value) is None:
        return None
    return value


def _safe_etag(headers: object) -> Optional[str]:
    if not hasattr(headers, "get"):
        return None
    return _safe_etag_value(headers.get("ETag"))


def _content_length(headers: object) -> int:
    if not hasattr(headers, "get"):
        raise VTEContractError("Content-Length is required")
    value = headers.get("Content-Length")
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value):
        raise VTEContractError("Content-Length is required")
    length = int(value)
    return length


def _safe_logical_path(logical_path: str) -> Path:
    if not isinstance(logical_path, str) or not logical_path or logical_path.startswith("/") or "\\" in logical_path:
        raise VTEContractError("logical path is unsafe")
    parts = tuple(logical_path.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        raise VTEContractError("logical path is unsafe")
    path = Path(*parts)
    return path


def _request_url_sha256(url: str) -> str:
    _validated_url(url)
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _lstat_not_symlink(path: Path, label: str) -> bool:
    """Return whether a path exists, rejecting a symlink without following it."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    except OSError as error:
        raise VTEContractError(f"unable to inspect {label}") from error
    if stat.S_ISLNK(mode):
        raise VTEContractError(f"{label} must not be a symlink")
    return True


def _prepare_download_root(download_root: Path) -> Path:
    try:
        download_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise VTEContractError("unable to prepare download root") from error
    if not _lstat_not_symlink(download_root, "download root"):
        raise VTEContractError("download root is missing")
    try:
        resolved = download_root.resolve(strict=True)
    except OSError as error:
        raise VTEContractError("unable to resolve download root") from error
    if not resolved.is_dir():
        raise VTEContractError("download root must be a directory")
    return resolved


def _secure_destination_parent(download_root: Path, destination: Path) -> None:
    """Create only real directories below root and verify the resolved boundary."""
    if not _lstat_not_symlink(download_root, "download root"):
        raise VTEContractError("download root is missing")
    try:
        if download_root.resolve(strict=True) != download_root:
            raise VTEContractError("download root changed during download")
    except OSError as error:
        raise VTEContractError("unable to resolve download root") from error
    try:
        relative = destination.relative_to(download_root)
    except ValueError as error:
        raise VTEContractError("destination escapes download root") from error
    if not destination.is_absolute() or destination != download_root / Path(*relative.parts):
        raise VTEContractError("destination is not a canonical path below download root")
    current = download_root
    for component in relative.parts[:-1]:
        current = current / component
        if _lstat_not_symlink(current, "download target component"):
            if not current.is_dir():
                raise VTEContractError("download target component must be a directory")
        else:
            try:
                current.mkdir()
            except OSError as error:
                raise VTEContractError("unable to prepare download destination") from error
            _lstat_not_symlink(current, "download target component")
    _lstat_not_symlink(destination, "download destination")
    try:
        resolved_parent = destination.parent.resolve(strict=True)
        resolved_parent.relative_to(download_root)
    except (OSError, ValueError) as error:
        raise VTEContractError("destination escapes download root") from error


def pinned_asset_url(logical_path: str) -> str:
    """Build the only accepted resolve URL for a pinned VTE-Bench object."""
    safe_path = _safe_logical_path(logical_path).as_posix()
    return (
        "https://huggingface.co/datasets/"
        f"{quote(VTE_DATASET_ID, safe='/')}/resolve/{quote(VTE_REVISION, safe='')}/"
        f"{quote(safe_path, safe='/')}"
    )


class _SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        _validated_url(urljoin(request.full_url, newurl))
        return super().redirect_request(request, fp, code, msg, headers, newurl)


class _UrllibResponse:
    def __init__(self, response):
        self.final_url = response.geturl()
        self.status = response.status
        self.headers = response.headers
        self._response = response

    def iter_bytes(self, chunk_size: int):
        while chunk := self._response.read(chunk_size):
            yield chunk

    def close(self) -> None:
        self._response.close()


class UrllibVTETransport:
    """Production transport; tests must inject a fake and never call this object."""

    def get(self, url: str) -> _UrllibResponse:
        _validated_url(url)
        try:
            response = build_opener(_SafeRedirectHandler()).open(Request(url), timeout=30)
        except (OSError, URLError) as error:
            raise VTEContractError("download transport failed") from error
        return _UrllibResponse(response)


def _receipt_path(destination: Path) -> Path:
    return destination.with_name(destination.name + ".receipt.json")


def _receipt_payload(receipt: DownloadReceipt) -> bytes:
    return json.dumps(
        {
            "logical_path": receipt.logical_path,
            "resolved_url_host": receipt.resolved_url_host,
            "byte_size": receipt.byte_size,
            "sha256": receipt.sha256,
            "etag": receipt.etag,
            "dataset_id": receipt.dataset_id,
            "revision": receipt.revision,
            "request_url_sha256": receipt.request_url_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _read_existing_receipt(destination: Path, logical_path: str, request_url: str) -> DownloadReceipt:
    try:
        _lstat_not_symlink(_receipt_path(destination), "download receipt")
        raw = json.loads(_receipt_path(destination).read_text(encoding="utf-8"))
        if set(raw) != {
            "logical_path", "resolved_url_host", "byte_size", "sha256", "etag",
            "dataset_id", "revision", "request_url_sha256",
        }:
            raise VTEContractError("existing destination has no valid receipt")
        receipt = DownloadReceipt(**raw)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise VTEContractError("existing destination has no valid receipt") from error
    if not isinstance(receipt.logical_path, str) or receipt.logical_path != logical_path:
        raise VTEContractError("existing destination receipt does not match requested asset")
    try:
        _safe_logical_path(receipt.logical_path)
    except VTEContractError as error:
        raise VTEContractError("existing destination has no valid receipt") from error
    if not isinstance(receipt.resolved_url_host, str) or receipt.resolved_url_host not in _APPROVED_DOWNLOAD_HOSTS:
        raise VTEContractError("existing destination receipt does not match requested asset")
    if type(receipt.byte_size) is not int or receipt.byte_size <= 0:
        raise VTEContractError("existing destination has no valid receipt")
    if not isinstance(receipt.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", receipt.sha256) is None:
        raise VTEContractError("existing destination has no valid receipt")
    if receipt.etag != _safe_etag_value(receipt.etag):
        raise VTEContractError("existing destination has no valid receipt")
    if (
        receipt.dataset_id != VTE_DATASET_ID
        or receipt.revision != VTE_REVISION
        or receipt.request_url_sha256 != _request_url_sha256(request_url)
    ):
        raise VTEContractError("existing destination receipt provenance does not match request")
    return receipt


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    byte_size = 0
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_DOWNLOAD_CHUNK_SIZE):
                digest.update(chunk)
                byte_size += len(chunk)
    except OSError as error:
        raise VTEContractError("unable to read existing destination") from error
    return byte_size, digest.hexdigest()


def _verified_receipt_for_current_file(
    destination: Path, logical_path: str, request_url: str
) -> DownloadReceipt:
    """Read a receipt only when it still matches stable current file bytes."""
    receipt = _read_existing_receipt(destination, logical_path, request_url)
    try:
        before = _regular_file_identity(destination.lstat(), "existing destination")
        byte_size, digest = _hash_file(destination)
        after = _regular_file_identity(destination.lstat(), "existing destination")
    except OSError as error:
        raise VTEContractError("unable to verify current media bytes") from error
    if before != after or (byte_size, digest) != (receipt.byte_size, receipt.sha256):
        raise VTEContractError("existing destination hash does not match receipt or current media bytes")
    return receipt


def _regular_file_identity(file_stat: os.stat_result, label: str) -> tuple[int, int]:
    if not stat.S_ISREG(file_stat.st_mode):
        raise VTEContractError(f"{label} must be a regular file")
    return file_stat.st_dev, file_stat.st_ino


def _verify_temporary_path(temporary: Path, identity: tuple[int, int]) -> None:
    try:
        actual = temporary.lstat()
    except OSError as error:
        raise VTEContractError("temporary download path is unavailable") from error
    if stat.S_ISLNK(actual.st_mode):
        raise VTEContractError("temporary download path must not be a symlink")
    if _regular_file_identity(actual, "temporary download path") != identity:
        raise VTEContractError("temporary download path was substituted")


def _unlink_own_temporary(temporary: Path, identity: Optional[tuple[int, int]]) -> None:
    try:
        actual = temporary.lstat()
    except FileNotFoundError:
        return
    except OSError:
        return
    if stat.S_ISLNK(actual.st_mode) or (
        identity is not None and stat.S_ISREG(actual.st_mode) and (actual.st_dev, actual.st_ino) == identity
    ):
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _unlink_own_destination(destination: Path, identity: tuple[int, int]) -> None:
    try:
        actual = destination.lstat()
    except FileNotFoundError:
        return
    except OSError:
        return
    if stat.S_ISLNK(actual.st_mode) or (stat.S_ISREG(actual.st_mode) and (actual.st_dev, actual.st_ino) == identity):
        try:
            destination.unlink()
        except FileNotFoundError:
            pass


def _unlink_matching_receipt(destination: Path, receipt: DownloadReceipt) -> None:
    receipt_path = _receipt_path(destination)
    try:
        actual = receipt_path.lstat()
        if stat.S_ISLNK(actual.st_mode) or not stat.S_ISREG(actual.st_mode):
            return
        if receipt_path.read_bytes() != _receipt_payload(receipt):
            return
        receipt_path.unlink()
    except OSError:
        return


def _verify_installed_destination(
    destination: Path, identity: tuple[int, int], expected_size: int, expected_sha256: str
) -> None:
    try:
        installed = destination.lstat()
    except OSError as error:
        raise VTEContractError("installed destination is unavailable") from error
    if stat.S_ISLNK(installed.st_mode):
        raise VTEContractError("installed destination must not be a symlink")
    if _regular_file_identity(installed, "installed destination") != identity:
        raise VTEContractError("installed destination does not match temporary file")
    byte_size, digest = _hash_file(destination)
    try:
        verified = destination.lstat()
    except OSError as error:
        raise VTEContractError("installed destination is unavailable") from error
    if (
        stat.S_ISLNK(verified.st_mode)
        or _regular_file_identity(verified, "installed destination") != identity
        or (byte_size, digest) != (expected_size, expected_sha256)
    ):
        raise VTEContractError("installed destination does not match streamed content")


def _write_receipt(destination: Path, receipt: DownloadReceipt) -> None:
    receipt_path = _receipt_path(destination)
    _lstat_not_symlink(receipt_path, "download receipt")
    if receipt_path.exists():
        existing = _read_existing_receipt(destination, receipt.logical_path, pinned_asset_url(receipt.logical_path))
        if existing != receipt:
            raise VTEContractError("existing destination receipt conflicts")
        return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{receipt_path.name}.", suffix=".partial", dir=receipt_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_receipt_payload(receipt))
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, receipt_path)
        except FileExistsError:
            existing = _read_existing_receipt(destination, receipt.logical_path, pinned_asset_url(receipt.logical_path))
            if existing != receipt:
                raise VTEContractError("existing destination receipt conflicts")
    except OSError as error:
        raise VTEContractError("unable to write download receipt") from error
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def stream_download(
    url: str,
    destination: Path,
    logical_path: str,
    transport: VTETransport,
    *,
    download_root: Path,
    deadline: float | None = None,
) -> DownloadReceipt:
    """Safely stream one approved object without overwriting a destination."""
    safe_logical_path = _safe_logical_path(logical_path)
    _validated_url(url)
    if deadline is not None and time.monotonic() > deadline:
        raise VTEContractError("download cohort deadline exceeded")
    try:
        lexical_root = download_root.absolute()
        if destination.absolute() != lexical_root / safe_logical_path:
            raise VTEContractError("destination does not match the requested logical path")
    except OSError as error:
        raise VTEContractError("unable to inspect download destination") from error
    root = _prepare_download_root(download_root)
    expected_destination = root / safe_logical_path
    if destination != expected_destination:
        raise VTEContractError("destination does not match the requested logical path")
    _secure_destination_parent(root, destination)
    if destination.exists():
        return _verified_receipt_for_current_file(destination, logical_path, url)
    response = None
    temporary: Optional[Path] = None
    temporary_identity: Optional[tuple[int, int]] = None
    handle = None
    try:
        try:
            response = transport.get(url)
            status = getattr(response, "status")
            if not isinstance(status, int) or not 200 <= status < 300:
                raise VTEContractError("download HTTP status is not successful")
            final_host = _validated_url(getattr(response, "final_url"))
            expected_length = _content_length(getattr(response, "headers"))
            if expected_length > VTE_MAX_ASSET_BYTES:
                raise VTEContractError("download exceeds asset size limit")
        except VTEContractError:
            raise
        except Exception as error:
            raise VTEContractError("download transport failed") from error
        _secure_destination_parent(root, destination)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent
        )
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        byte_size = 0
        handle = os.fdopen(descriptor, "wb")
        temporary_identity = _regular_file_identity(os.fstat(handle.fileno()), "temporary download file")
        try:
            for chunk in response.iter_bytes(_DOWNLOAD_CHUNK_SIZE):
                if deadline is not None and time.monotonic() > deadline:
                    raise VTEContractError("download cohort deadline exceeded")
                if not isinstance(chunk, bytes):
                    raise VTEContractError("download stream returned non-bytes")
                byte_size += len(chunk)
                if byte_size > expected_length or byte_size > VTE_MAX_ASSET_BYTES:
                    raise VTEContractError("download exceeds declared or asset size limit")
                handle.write(chunk)
                digest.update(chunk)
        except VTEContractError:
            raise
        except Exception as error:
            raise VTEContractError("download stream failed") from error
        handle.flush()
        os.fsync(handle.fileno())
        if _regular_file_identity(os.fstat(handle.fileno()), "temporary download file") != temporary_identity:
            raise VTEContractError("temporary download file changed during streaming")
        _verify_temporary_path(temporary, temporary_identity)
        if byte_size <= 0:
            raise VTEContractError("download is empty")
        if byte_size != expected_length:
            raise VTEContractError("download length does not match Content-Length")
        receipt = DownloadReceipt(
            logical_path=logical_path,
            resolved_url_host=final_host,
            byte_size=byte_size,
            sha256=digest.hexdigest(),
            etag=_safe_etag(response.headers),
            request_url_sha256=_request_url_sha256(url),
        )
        _secure_destination_parent(root, destination)
        _verify_temporary_path(temporary, temporary_identity)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            _secure_destination_parent(root, destination)
            existing_size, existing_digest = _hash_file(destination)
            if (existing_size, existing_digest) != (receipt.byte_size, receipt.sha256):
                raise VTEContractError("existing destination hash differs from downloaded asset")
            return _read_existing_receipt(destination, logical_path, url)
        try:
            _verify_installed_destination(destination, temporary_identity, receipt.byte_size, receipt.sha256)
            handle.close()
            handle = None
            _verify_installed_destination(destination, temporary_identity, receipt.byte_size, receipt.sha256)
            _write_receipt(destination, receipt)
        except (VTEContractError, OSError):
            _unlink_own_destination(destination, temporary_identity)
            _unlink_matching_receipt(destination, receipt)
            raise
        return receipt
    except VTEContractError:
        raise
    except OSError as error:
        raise VTEContractError("download I/O failed") from error
    finally:
        had_primary_exception = sys.exc_info()[0] is not None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        if temporary is not None:
            _unlink_own_temporary(temporary, temporary_identity)
        if response is not None and hasattr(response, "close"):
            try:
                response.close()
            except Exception as error:
                if not had_primary_exception:
                    raise VTEContractError("download response close failed") from error


def download_selected_assets(
    selected: Iterable[tuple[VTEBenchRecord, str]], download_root: Path, transport: VTETransport
) -> tuple[DownloadReceipt, ...]:
    """Download src/tgt/mask for a deterministic demo or fallback cohort."""
    selected_rows = tuple(selected)
    if len({record.source_id for record, _ in selected_rows}) != len(selected_rows):
        raise VTEContractError("selected demo records must have unique source_id")
    if type(VTE_DOWNLOAD_DEADLINE_SECONDS) is not int or VTE_DOWNLOAD_DEADLINE_SECONDS <= 0:
        raise VTEContractError("download deadline must be positive")
    deadline = time.monotonic() + VTE_DOWNLOAD_DEADLINE_SECONDS
    root_existed = download_root.exists()
    staging: Path | None = None
    if root_existed:
        root = _prepare_download_root(download_root)
    else:
        download_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{download_root.name}.", suffix=".staging", dir=download_root.parent))
        root = _prepare_download_root(staging)
    receipts: list[DownloadReceipt] = []
    created: list[tuple[Path, tuple[int, int], DownloadReceipt]] = []
    total_bytes = 0
    try:
        for record, _ in selected_rows:
            for logical_path in (record.input_path, record.target_path, record.mask_path):
                path = _safe_logical_path(logical_path)
                destination = root / path
                destination_existed = destination.exists()
                request_url = pinned_asset_url(logical_path)
                try:
                    receipt = stream_download(
                        request_url,
                        destination,
                        logical_path,
                        transport,
                        download_root=root,
                        deadline=deadline,
                    )
                except VTEContractError:
                    if root_existed and not destination_existed and destination.exists():
                        try:
                            published_receipt = _verified_receipt_for_current_file(
                                destination, logical_path, request_url
                            )
                            created.append(
                                (
                                    destination,
                                    _regular_file_identity(
                                        destination.lstat(), "installed destination"
                                    ),
                                    published_receipt,
                                )
                            )
                        except (OSError, VTEContractError):
                            pass
                    raise
                if root_existed and not destination_existed:
                    created.append(
                        (
                            destination,
                            _regular_file_identity(destination.lstat(), "installed destination"),
                            receipt,
                        )
                    )
                total_bytes += receipt.byte_size
                if total_bytes > VTE_MAX_COHORT_BYTES:
                    raise VTEContractError("download exceeds cohort size limit")
                receipts.append(receipt)
        if staging is not None:
            try:
                staging.rename(download_root)
            except FileExistsError as error:
                raise VTEContractError("download destination appeared during cohort publication") from error
            staging = None
        return tuple(receipts)
    finally:
        if staging is not None:
            shutil.rmtree(staging)
        elif sys.exc_info()[0] is not None:
            for destination, identity, receipt in reversed(created):
                _unlink_matching_receipt(destination, receipt)
                _unlink_own_destination(destination, identity)


def scale_manifest_records(
    records: Iterable[VTEBenchRecord], receipts: Iterable[DownloadReceipt]
) -> tuple[dict[str, object], ...]:
    """Bind all pinned VTE rows to an exact, source-neutral receipt manifest."""
    record_rows = tuple(records)
    receipt_rows = tuple(receipts)
    if len(record_rows) != VTE_EXPECTED_RECORDS:
        raise VTEContractError(f"VTE scale requires exactly {VTE_EXPECTED_RECORDS} records")

    expected_paths: set[str] = set()
    source_ids: set[str] = set()
    for record in record_rows:
        if not isinstance(record, VTEBenchRecord):
            raise VTEContractError("VTE scale records must use the validated record type")
        if not record.source_id.isascii() or not record.source_id.isdigit():
            raise VTEContractError("VTE scale source_id must contain ASCII digits only")
        if record.source_id in source_ids:
            raise VTEContractError("VTE scale contains duplicate source_id")
        source_ids.add(record.source_id)
        try:
            source_text = normalize_text(record.source_text)
            target_text = normalize_text(record.target_text)
            upstream_prompt = _normalise(record.upstream_prompt, "prompt", 0)
        except ValueError as error:
            raise VTEContractError("VTE scale text contains a control character") from error
        if source_text != record.source_text or target_text != record.target_text:
            raise VTEContractError("VTE scale text must already be normalized")
        if not upstream_prompt:
            raise VTEContractError("VTE scale upstream prompt is empty")
        paths = (record.input_path, record.target_path, record.mask_path)
        if len(set(paths)) != 3:
            raise VTEContractError("VTE scale contains duplicate logical path")
        for logical_path in paths:
            _safe_logical_path(logical_path)
            if logical_path in expected_paths:
                raise VTEContractError("VTE scale contains duplicate logical path")
            expected_paths.add(logical_path)

    receipt_by_path: dict[str, DownloadReceipt] = {}
    for receipt in receipt_rows:
        if not isinstance(receipt, DownloadReceipt):
            raise VTEContractError("VTE scale receipt has invalid type")
        if receipt.logical_path in receipt_by_path:
            raise VTEContractError("VTE scale contains duplicate receipt logical path")
        _safe_logical_path(receipt.logical_path)
        if receipt.dataset_id != VTE_DATASET_ID or receipt.revision != VTE_REVISION:
            raise VTEContractError("VTE scale receipt provenance mismatch")
        if type(receipt.byte_size) is not int or receipt.byte_size <= 0:
            raise VTEContractError("VTE scale receipt byte size is invalid")
        if not isinstance(receipt.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", receipt.sha256) is None:
            raise VTEContractError("VTE scale receipt hash is invalid")
        expected_url_digest = _request_url_sha256(pinned_asset_url(receipt.logical_path))
        if receipt.request_url_sha256 != expected_url_digest:
            raise VTEContractError("VTE scale receipt request identity mismatch")
        receipt_by_path[receipt.logical_path] = receipt
    if set(receipt_by_path) != expected_paths:
        raise VTEContractError("VTE scale receipts do not exactly match all media assets")

    scaled: list[dict[str, object]] = []
    for record in record_rows:
        role_paths = {
            "input": record.input_path,
            "target": record.target_path,
            "mask": record.mask_path,
        }
        assets = {
            role: {
                "logical_path": logical_path,
                "byte_size": receipt_by_path[logical_path].byte_size,
                "sha256": receipt_by_path[logical_path].sha256,
            }
            for role, logical_path in role_paths.items()
        }
        scaled.append(
            {
                "source_kind": "vte-bench",
                "source_id": record.source_id,
                "dataset_name": "VTE-Bench",
                "dataset_id": VTE_DATASET_ID,
                "split": VTE_SUBSET,
                "revision": VTE_REVISION,
                "license": VTE_LICENSE,
                "target_provenance": VTE_TARGET_PROVENANCE,
                "source_text": record.source_text,
                "target_text": record.target_text,
                "upstream_prompt": record.upstream_prompt,
                "input_path": record.input_path,
                "target_path": record.target_path,
                "mask_path": record.mask_path,
                "reference_image_path": record.reference_image_path,
                "style_image_path": record.style_image_path,
                "input_byte_size": assets["input"]["byte_size"],
                "target_byte_size": assets["target"]["byte_size"],
                "mask_byte_size": assets["mask"]["byte_size"],
                "input_sha256": assets["input"]["sha256"],
                "target_sha256": assets["target"]["sha256"],
                "mask_sha256": assets["mask"]["sha256"],
                "assets": assets,
            }
        )
    return tuple(scaled)


def validate_scale_records(
    records: Iterable[VTEBenchRecord],
    asset_root: Path,
    *,
    validator=validate_aligned_pair,
) -> tuple[dict[str, object], ...]:
    """Validate every VTE scale row exactly once and retain every decision."""
    record_rows = tuple(records)
    if len(record_rows) != VTE_EXPECTED_RECORDS:
        raise VTEContractError(f"VTE scale requires exactly {VTE_EXPECTED_RECORDS} records")
    decisions: list[dict[str, object]] = []
    for record in record_rows:
        decision = validator(
            asset_root / Path(record.input_path),
            asset_root / Path(record.target_path),
            asset_root / Path(record.mask_path),
            record.source_text,
            record.target_text,
            VTE_MIN_FRAMES,
        )
        if not isinstance(decision, MediaDecision):
            raise VTEContractError("media validator returned an invalid decision")
        decisions.append(decision_record(record, stratum_for(record), decision))
    return tuple(decisions)


def _normalise(value: object, field: str, row_number: int) -> str:
    if not isinstance(value, str):
        raise VTEContractError(f"row {row_number}: {field} must be text")
    normalised = unicodedata.normalize("NFC", value)
    if any(unicodedata.category(character).startswith("C") for character in normalised):
        raise VTEContractError(f"row {row_number}: {field} contains a control character")
    return normalised


def _asset_path(
    value: object,
    field: str,
    expected_name: str,
    row_number: int,
    source_id: Optional[str] = None,
) -> tuple[str, str]:
    path_text = _normalise(value, field, row_number)
    if not path_text:
        raise VTEContractError(f"row {row_number}: {field} path is empty")
    if path_text.startswith("/"):
        raise VTEContractError(f"row {row_number}: {field} path must be relative")
    if "\\" in path_text:
        raise VTEContractError(f"row {row_number}: {field} path must use POSIX separators")
    parts = tuple(path_text.split("/"))
    if ".." in parts:
        raise VTEContractError(f"row {row_number}: {field} path has parent traversal")
    if not parts or parts[0] != VTE_SUBSET:
        raise VTEContractError(f"row {row_number}: {field} path must begin {VTE_SUBSET}/")
    if len(parts) != 3 or any(part in {"", "."} for part in parts):
        raise VTEContractError(f"row {row_number}: {field} path must have exact Synth/<id>/{expected_name} layout")
    row_source_id = parts[1]
    if re.fullmatch(r"[0-9]+", row_source_id) is None:
        raise VTEContractError(f"row {row_number}: source_id must contain ASCII digits only")
    if source_id is not None and row_source_id != source_id:
        raise VTEContractError(f"row {row_number}: {field} path source_id does not match input path")
    if parts[2] != expected_name:
        raise VTEContractError(f"row {row_number}: {field} path must end {expected_name}")
    return path_text, row_source_id


def _record_from_row(row: dict[str, str], row_number: int) -> VTEBenchRecord:
    if set(row) != set(UPSTREAM_COLUMNS):
        raise VTEContractError(f"row {row_number}: malformed upstream CSV row")
    input_path, source_id = _asset_path(row["vace_video"], "input", "src.mp4", row_number)
    target_path, _ = _asset_path(row["video"], "target", "tgt.mp4", row_number, source_id)
    mask_path, _ = _asset_path(row["vace_video_mask"], "mask", "mask.mp4", row_number, source_id)
    reference_image_path, _ = _asset_path(
        row["vace_reference_image"], "reference", "tgt_content.png", row_number, source_id
    )
    style_image_path, _ = _asset_path(
        row["vace_style_image"], "style", "src_style.png", row_number, source_id
    )
    try:
        source_text = normalize_text(row["src_text"])
    except ValueError as error:
        raise VTEContractError(f"row {row_number}: src_text is empty or contains a control character") from error
    try:
        target_text = normalize_text(row["gt_text"])
    except ValueError as error:
        raise VTEContractError(f"row {row_number}: gt_text is empty or contains a control character") from error
    upstream_prompt = _normalise(row["prompt"], "prompt", row_number)
    if not source_text:
        raise VTEContractError(f"row {row_number}: src_text is empty")
    if not target_text:
        raise VTEContractError(f"row {row_number}: gt_text is empty")
    if source_text == target_text:
        raise VTEContractError(f"row {row_number}: source and target text are identical after NFC")
    return VTEBenchRecord(
        source_id=source_id,
        input_path=input_path,
        target_path=target_path,
        mask_path=mask_path,
        reference_image_path=reference_image_path,
        style_image_path=style_image_path,
        source_text=source_text,
        target_text=target_text,
        upstream_prompt=upstream_prompt,
    )


def load_vte_csv(path: Path) -> tuple[VTEBenchRecord, ...]:
    """Load an exact-schema CSV without resolving, downloading, or opening assets."""
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = tuple(reader.fieldnames or ())
            if columns != UPSTREAM_COLUMNS:
                raise VTEContractError(
                    "upstream CSV columns must exactly equal " + ",".join(UPSTREAM_COLUMNS)
                )
            records = [_record_from_row(row, row_number) for row_number, row in enumerate(reader, 2)]
    except (OSError, UnicodeError, csv.Error) as error:
        raise VTEContractError("unable to read upstream CSV") from error
    source_ids = [record.source_id for record in records]
    if len(source_ids) != len(set(source_ids)):
        raise VTEContractError("duplicate source_id")
    return tuple(sorted(records, key=lambda record: (int(record.source_id), record.source_id)))


def stratum_for(record: VTEBenchRecord) -> str:
    """Classify a normalized target by Unicode code-point length."""
    length = len(record.target_text)
    for name, minimum, maximum in _STRATA:
        if length >= minimum and (maximum is None or length <= maximum):
            return name
    raise AssertionError("target text lengths are always positive")


def _selector_digest(record: VTEBenchRecord) -> str:
    payload = "\0".join((VTE_REVISION, record.source_id, record.source_text, record.target_text))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_demo_records(records: Iterable[VTEBenchRecord]) -> tuple[tuple[VTEBenchRecord, str], ...]:
    """Select exactly one lowest-hash record from each target-text stratum."""
    grouped: dict[str, list[VTEBenchRecord]] = {name: [] for name, _, _ in _STRATA}
    for record in records:
        grouped[stratum_for(record)].append(record)
    selected: list[tuple[VTEBenchRecord, str]] = []
    for name, _, _ in _STRATA:
        candidates = grouped[name]
        if not candidates:
            raise VTEContractError(f"insufficient records for {name} stratum")
        chosen = min(candidates, key=lambda record: (_selector_digest(record), record.source_id))
        selected.append((chosen, name))
    return tuple(selected)


def selection_digest(selected: Iterable[tuple[VTEBenchRecord, str]]) -> str:
    canonical = [
        {"source_id": record.source_id, "stratum": stratum, "selector_digest": _selector_digest(record)}
        for record, stratum in selected
    ]
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def metadata_rows(selected: Iterable[tuple[VTEBenchRecord, str]]) -> tuple[dict[str, object], ...]:
    """Render metadata from the already-selected deterministic demo cohort."""
    selected = tuple(selected)
    if len(selected) != VTE_DEMO_COUNT:
        raise VTEContractError(f"selected demo count must equal {VTE_DEMO_COUNT}")
    digest = selection_digest(selected)
    return tuple(
        {
            "dataset_id": VTE_DATASET_ID,
            "revision": VTE_REVISION,
            "subset": VTE_SUBSET,
            "source_id": record.source_id,
            "paths": {
                "input": record.input_path,
                "mask": record.mask_path,
                "reference": record.reference_image_path,
                "style": record.style_image_path,
                "target": record.target_path,
            },
            "text": {
                "source": record.source_text,
                "target": record.target_text,
                "upstream_prompt": record.upstream_prompt,
            },
            "stratum": stratum,
            "selector_version": SELECTOR_VERSION,
            "selection_digest": digest,
        }
        for record, stratum in selected
    )


def downloaded_metadata_rows(
    selected: Iterable[tuple[VTEBenchRecord, str]], receipts: Iterable[DownloadReceipt]
) -> tuple[dict[str, object], ...]:
    """Bind each selected row to the exact downloaded bytes and provenance."""
    selected_rows = tuple(selected)
    receipt_rows = tuple(receipts)
    expected_paths = {
        path
        for record, _ in selected_rows
        for path in (record.input_path, record.target_path, record.mask_path)
    }
    by_path = {receipt.logical_path: receipt for receipt in receipt_rows}
    if len(by_path) != len(receipt_rows) or set(by_path) != expected_paths:
        raise VTEContractError("download receipts do not exactly match selected media assets")
    rows = metadata_rows(selected_rows)
    enriched: list[dict[str, object]] = []
    reviewed_profiles: list[dict[str, str]] = []
    for row, (record, _) in zip(rows, selected_rows):
        bound = dict(row)
        bound["license"] = VTE_LICENSE
        bound["target_provenance"] = VTE_TARGET_PROVENANCE
        bound["downloaded_assets"] = {
            role: {
                "logical_path": receipt.logical_path,
                "receipt_path": receipt.logical_path + ".receipt.json",
                "byte_size": receipt.byte_size,
                "sha256": receipt.sha256,
                "resolved_url_host": receipt.resolved_url_host,
                "etag": receipt.etag,
                "request_url_sha256": receipt.request_url_sha256,
            }
            for role, receipt in (
                ("input", by_path[record.input_path]),
                ("target", by_path[record.target_path]),
                ("mask", by_path[record.mask_path]),
            )
        }
        profile = VTE_REVIEWED_VISUAL_PROFILES.get(
            (record.source_id, by_path[record.input_path].sha256)
        )
        if profile is None:
            raise VTEContractError("selected input bytes have no reviewed visual diversity profile")
        if set(profile) != {"scene", "motion", "text_layout", "style"} or any(
            not isinstance(value, str) or not value for value in profile.values()
        ):
            raise VTEContractError("reviewed visual diversity profile is invalid")
        reviewed_profiles.append(profile)
        bound["visual_profile"] = profile
        enriched.append(bound)
    for dimension in ("scene", "motion", "text_layout", "style"):
        if len({profile[dimension] for profile in reviewed_profiles}) != VTE_DEMO_COUNT:
            raise VTEContractError(f"reviewed cohort lacks distinct {dimension} profiles")
    diversity_payload = json.dumps(
        reviewed_profiles, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    diversity_digest = hashlib.sha256(diversity_payload.encode("utf-8")).hexdigest()
    for row in enriched:
        row["visual_diversity_digest"] = diversity_digest
    return tuple(enriched)


@dataclass(frozen=True)
class ValidatedDemoSelection:
    """The same-stratum replacements and complete records for one validation run."""

    selected: tuple[tuple[VTEBenchRecord, str], ...]
    decision_records: tuple[dict[str, object], ...]
    exhausted_strata: tuple[str, ...]


def ranked_candidates(records: Iterable[VTEBenchRecord]) -> dict[str, tuple[VTEBenchRecord, ...]]:
    """Return all eligible candidates in deterministic selector order per stratum."""
    grouped: dict[str, list[VTEBenchRecord]] = {name: [] for name, _, _ in _STRATA}
    for record in records:
        grouped[stratum_for(record)].append(record)
    return {
        name: tuple(sorted(grouped[name], key=lambda record: (_selector_digest(record), record.source_id)))
        for name, _, _ in _STRATA
    }


def ranked_download_cohort(
    records: Iterable[VTEBenchRecord],
) -> tuple[tuple[VTEBenchRecord, str], ...]:
    """Materialize every deterministic same-stratum fallback needed by validation."""
    candidates = ranked_candidates(records)
    return tuple(
        (record, stratum)
        for stratum, _, _ in _STRATA
        for record in candidates[stratum]
    )


def decision_record_digest(record: dict[str, object]) -> str:
    """Hash a record after excluding its self-referential digest field."""
    canonical = {key: value for key, value in record.items() if key != "decision_digest"}
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def decision_record(candidate: VTEBenchRecord, stratum: str, decision: MediaDecision) -> dict[str, object]:
    """Render one portable, canonical media eligibility attempt record."""
    record: dict[str, object] = {
        "source_id": candidate.source_id,
        "stratum": stratum,
        "selector_digest": _selector_digest(candidate),
    }
    record.update(decision.record())
    record["decision_digest"] = decision_record_digest(record)
    return record


def validate_ranked_candidates(
    records: Iterable[VTEBenchRecord],
    asset_root: Path,
    *,
    validator=validate_aligned_pair,
) -> ValidatedDemoSelection:
    """Validate ranked candidates, replacing failures only within the same stratum.

    This only reads already-materialized files.  It neither downloads, repairs,
    nor writes media.  Every validator invocation gets exactly one evidence row.
    """
    selected: list[tuple[VTEBenchRecord, str]] = []
    records_out: list[dict[str, object]] = []
    exhausted: list[str] = []
    candidates_by_stratum = ranked_candidates(records)
    for stratum, _, _ in _STRATA:
        accepted = False
        for record in candidates_by_stratum[stratum]:
            decision = validator(
                asset_root / Path(record.input_path),
                asset_root / Path(record.target_path),
                asset_root / Path(record.mask_path),
                record.source_text,
                record.target_text,
                VTE_MIN_FRAMES,
            )
            if not isinstance(decision, MediaDecision):
                raise VTEContractError("media validator returned an invalid decision")
            records_out.append(decision_record(record, stratum, decision))
            if decision.result == "PASS" and not decision.reason_codes:
                selected.append((record, stratum))
                accepted = True
                break
        if not accepted:
            exhausted.append(stratum)
    return ValidatedDemoSelection(tuple(selected), tuple(records_out), tuple(exhausted))


def validated_metadata_rows(
    validation: ValidatedDemoSelection, asset_root: Path
) -> tuple[dict[str, object], ...]:
    """Bind the actual post-validation selection to its verified local receipts."""
    if validation.exhausted_strata or len(validation.selected) != VTE_DEMO_COUNT:
        raise VTEContractError("validated demo selection is incomplete")
    receipts = tuple(
        _verified_receipt_for_current_file(
            asset_root / Path(logical_path), logical_path, pinned_asset_url(logical_path)
        )
        for record, _ in validation.selected
        for logical_path in (record.input_path, record.target_path, record.mask_path)
    )
    receipt_by_path = {receipt.logical_path: receipt for receipt in receipts}
    pass_records = {
        row["source_id"]: row
        for row in validation.decision_records
        if row.get("result") == "PASS"
    }
    for record, _ in validation.selected:
        decision = pass_records.get(record.source_id)
        if decision is None:
            raise VTEContractError("selected record has no PASS media decision")
        actual_hashes = (
            receipt_by_path[record.input_path].sha256,
            receipt_by_path[record.target_path].sha256,
            receipt_by_path[record.mask_path].sha256,
        )
        expected_hashes = (
            decision.get("input_sha256"),
            decision.get("target_sha256"),
            decision.get("mask_sha256"),
        )
        if actual_hashes != expected_hashes:
            raise VTEContractError("PASS decision hashes do not match current media bytes")
    return downloaded_metadata_rows(validation.selected, receipts)
