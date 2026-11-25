"""Fail-closed audit of one private, non-authoritative acquisition receipt."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG
from .manifests import canonical_sha256, loads_unique_json


RECEIPT_SCHEMA = "task293-private-observation-extraction/1"
INVENTORY_SCHEMA = "task293-local-tar-logical-member-inventory/1"
REPOSITORY = "agibot-world/AgiBotWorld-Beta"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
REVISION = re.compile(r"^[0-9a-f]{40}$")
SAFE_MEMBER = re.compile(r"^[A-Za-z0-9._~!$&'()*+,;=:@/-]+$")
SAFE_LOCAL_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_RECEIPT_BYTES = 16 * 1024 * 1024
BLOCK = 512


@dataclass(frozen=True)
class AcquisitionAudit:
    receipt_sha256: str
    inventory_sha256: str
    container_sha256: str
    container_size_bytes: int
    member_count: int
    output_count: int

    def safe_record(self) -> dict[str, Any]:
        return {
            "schema_version": "task293-acquisition-receipt-audit/1",
            "authoritative": False,
            "receipt_sha256": self.receipt_sha256,
            "inventory_sha256": self.inventory_sha256,
            "container_sha256": self.container_sha256,
            "container_size_bytes": self.container_size_bytes,
            "member_count": self.member_count,
            "output_count": self.output_count,
            "verified_checks": [
                "receipt structure and canonical digests verified",
                "receipt inventory matches the complete PAX-free local tar census and zero tail",
                "selected container ranges match extracted local output bytes",
            ],
            "non_claims": [
                "audit does not make the receipt authoritative",
                "audit does not establish camera roles, privacy, or cross-modal sync",
                "audit does not establish acquisition authorization or license compliance",
                "audit is not a source manifest, candidate inventory, or Gate B artifact",
                "audit does not authorize publication or formal generation",
            ],
        }


def _object(value: Any, keys: tuple[str, ...], *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or tuple(value) != keys:
        raise ValueError(f"{label} does not use the canonical key profile")
    return value


def _string(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
    ):
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def _digest(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _integer(value: Any, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _safe_member(value: Any, *, label: str) -> str:
    name = _string(value, label=label)
    if (
        name.startswith("/")
        or name.endswith("/")
        or "//" in name
        or "\\" in name
        or "%" in name
        or SAFE_MEMBER.fullmatch(name) is None
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError(f"{label} is not a canonical safe member name")
    return name


def _signature(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _path_facts(path: Path, *, dir_fd: int | None) -> os.stat_result:
    if dir_fd is None:
        return path.lstat()
    return os.stat(path, dir_fd=dir_fd, follow_symlinks=False)


def _open_private(
    path: Path,
    *,
    label: str,
    dir_fd: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    if not all(hasattr(os, name) for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC")):
        raise ValueError("platform cannot enforce private no-follow file access")
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=dir_fd,
        )
    except OSError as error:
        raise ValueError(f"{label} cannot be opened safely") from error
    facts = os.fstat(descriptor)
    if (
        not stat.S_ISREG(facts.st_mode)
        or facts.st_uid != os.getuid()
        or stat.S_IMODE(facts.st_mode) & 0o077
        or facts.st_size <= 0
    ):
        os.close(descriptor)
        raise ValueError(f"{label} must be a private user-owned regular file")
    try:
        pathname_facts = _path_facts(path, dir_fd=dir_fd)
    except OSError as error:
        os.close(descriptor)
        raise ValueError(f"{label} pathname changed while opening") from error
    signature = _signature(facts)
    if _signature(pathname_facts) != signature:
        os.close(descriptor)
        raise ValueError(f"{label} pathname does not bind the opened file")
    return descriptor, signature


def _read_descriptor(
    descriptor: int,
    *,
    start: int,
    size: int,
    label: str,
) -> bytes:
    chunks: list[bytes] = []
    cursor = start
    remaining = size
    while remaining:
        try:
            block = os.pread(descriptor, min(1024 * 1024, remaining), cursor)
        except OSError as error:
            raise ValueError(f"{label} could not be read") from error
        if not block:
            raise ValueError(f"{label} range is truncated")
        chunks.append(block)
        cursor += len(block)
        remaining -= len(block)
    return b"".join(chunks)


def _hash_descriptor(
    descriptor: int,
    *,
    start: int,
    size: int,
    label: str,
) -> str:
    digest = hashlib.sha256()
    cursor = start
    remaining = size
    while remaining:
        block_size = min(1024 * 1024, remaining)
        try:
            block = os.pread(descriptor, block_size, cursor)
        except OSError as error:
            raise ValueError(f"{label} could not be read") from error
        if not block:
            raise ValueError(f"{label} range is truncated")
        digest.update(block)
        cursor += len(block)
        remaining -= len(block)
    return digest.hexdigest()


def _ensure_open_identity(
    path: Path,
    descriptor: int,
    signature: tuple[int, ...],
    *,
    label: str,
    dir_fd: int | None = None,
) -> None:
    try:
        current = _signature(os.fstat(descriptor))
        pathname = _signature(_path_facts(path, dir_fd=dir_fd))
    except OSError as error:
        raise ValueError(f"{label} changed while it was read") from error
    if current != signature or pathname != signature:
        raise ValueError(f"{label} changed while it was read")


def _hash_private_file(
    path: Path,
    *,
    label: str,
    dir_fd: int | None = None,
) -> tuple[int, str, tuple[int, ...]]:
    descriptor, signature = _open_private(path, label=label, dir_fd=dir_fd)
    try:
        digest = _hash_descriptor(
            descriptor,
            start=0,
            size=signature[4],
            label=label,
        )
        _ensure_open_identity(
            path,
            descriptor,
            signature,
            label=label,
            dir_fd=dir_fd,
        )
        return signature[4], digest, signature
    finally:
        os.close(descriptor)


def _hash_private_range(
    path: Path,
    *,
    expected_signature: tuple[int, ...],
    start: int,
    size: int,
    label: str,
) -> str:
    descriptor, signature = _open_private(path, label=label)
    try:
        if signature != expected_signature or start < 0 or start + size > signature[4]:
            raise ValueError(f"{label} does not bind the frozen container")
        digest = _hash_descriptor(
            descriptor,
            start=start,
            size=size,
            label=label,
        )
        _ensure_open_identity(path, descriptor, signature, label=label)
        return digest
    finally:
        os.close(descriptor)


def _open_private_directory(
    path: Path,
    *,
    label: str,
) -> tuple[int, tuple[int, ...]]:
    if not all(
        hasattr(os, name)
        for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC")
    ):
        raise ValueError("platform cannot enforce private directory access")
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
        )
    except OSError as error:
        raise ValueError(f"{label} cannot be opened safely") from error
    facts = os.fstat(descriptor)
    if (
        not stat.S_ISDIR(facts.st_mode)
        or facts.st_uid != os.getuid()
        or stat.S_IMODE(facts.st_mode) != 0o700
    ):
        os.close(descriptor)
        raise ValueError(f"{label} must be a private user-owned mode-0700 directory")
    try:
        pathname_facts = path.lstat()
    except OSError as error:
        os.close(descriptor)
        raise ValueError(f"{label} pathname changed while opening") from error
    signature = _signature(facts)
    if _signature(pathname_facts) != signature:
        os.close(descriptor)
        raise ValueError(f"{label} pathname does not bind the opened directory")
    return descriptor, signature


def _ensure_path_identity(
    path: Path,
    signature: tuple[int, ...],
    *,
    label: str,
    dir_fd: int | None = None,
) -> None:
    try:
        current = _signature(_path_facts(path, dir_fd=dir_fd))
    except OSError as error:
        raise ValueError(f"{label} changed during the audit") from error
    if current != signature:
        raise ValueError(f"{label} changed during the audit")


def _ensure_directory_identity(
    path: Path,
    descriptor: int,
    signature: tuple[int, ...],
    *,
    label: str,
) -> None:
    try:
        opened = _signature(os.fstat(descriptor))
        pathname = _signature(path.lstat())
    except OSError as error:
        raise ValueError(f"{label} changed during the audit") from error
    if opened != signature or pathname != signature:
        raise ValueError(f"{label} changed during the audit")


def _load_receipt(
    path: Path,
    *,
    dir_fd: int,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    descriptor, signature = _open_private(
        path,
        label="acquisition receipt",
        dir_fd=dir_fd,
    )
    if signature[4] > MAX_RECEIPT_BYTES:
        os.close(descriptor)
        raise ValueError("acquisition receipt exceeds the fixed size bound")
    try:
        raw = _read_descriptor(
            descriptor,
            start=0,
            size=signature[4],
            label="acquisition receipt",
        )
        _ensure_open_identity(
            path,
            descriptor,
            signature,
            label="acquisition receipt",
            dir_fd=dir_fd,
        )
    finally:
        os.close(descriptor)
    try:
        payload = loads_unique_json(
            raw.decode("utf-8"),
            label="acquisition receipt",
        )
    except UnicodeDecodeError as error:
        raise ValueError("acquisition receipt is not UTF-8 JSON") from error
    return (
        _object(
            payload,
            (
                "authoritative",
                "non_claims",
                "outputs",
                "private_header_inventory",
                "receipt_sha256",
                "scanner",
                "schema_version",
                "selection_evidence",
                "source",
            ),
            label="acquisition receipt",
        ),
        signature,
    )


def _audit_members(
    inventory: dict[str, Any],
    *,
    container_size: int,
) -> dict[str, dict[str, Any]]:
    raw_members = inventory["members"]
    if not isinstance(raw_members, list) or not raw_members:
        raise ValueError("header inventory must contain explicit members")
    members: dict[str, dict[str, Any]] = {}
    previous_extent = 0
    regular_count = 0
    directory_count = 0
    regular_padding_bytes = 0
    for index, raw in enumerate(raw_members):
        member = _object(
            raw,
            (
                "name",
                "offset",
                "offset_data",
                "pax_key_count",
                "pax_sha256",
                "size_bytes",
                "type",
            ),
            label=f"header member {index}",
        )
        name = _safe_member(member["name"], label=f"header member {index}.name")
        if name in members:
            raise ValueError("header inventory contains duplicate member names")
        offset = _integer(member["offset"], label=f"header member {index}.offset")
        offset_data = _integer(
            member["offset_data"], label=f"header member {index}.offset_data"
        )
        size = _integer(member["size_bytes"], label=f"header member {index}.size_bytes")
        pax_count = _integer(
            member["pax_key_count"], label=f"header member {index}.pax_key_count"
        )
        pax_digest = member["pax_sha256"]
        if pax_count != 0 or pax_digest is not None:
            raise ValueError("receipt audit schema v1 does not support PAX metadata")
        kind = member["type"]
        if kind not in {"regular", "directory"}:
            raise ValueError("header member type is unsupported")
        if offset_data != offset + BLOCK:
            raise ValueError(
                "receipt audit schema v1 does not support extended headers"
            )
        if (
            offset % BLOCK
            or offset != previous_extent
            or offset_data + ((size + BLOCK - 1) // BLOCK) * BLOCK > container_size
        ):
            raise ValueError("header member offset/extent is invalid")
        if kind == "directory":
            directory_count += 1
            if size != 0:
                raise ValueError("header directory has nonzero size")
        else:
            regular_count += 1
            regular_padding_bytes += (-size) % BLOCK
        previous_extent = offset_data + ((size + BLOCK - 1) // BLOCK) * BLOCK
        members[name] = member

    scan = _object(
        inventory["scan"],
        (
            "complete_logical_member_inventory",
            "local_range_bytes",
            "local_range_read_count",
            "member_count",
            "pax_payload_bytes",
            "physical_header_count",
            "regular_file_count",
            "regular_file_padding_bytes_read",
            "regular_file_payload_bytes_read",
            "zero_size_directory_count",
        ),
        label="header inventory scan",
    )
    if scan["complete_logical_member_inventory"] is not True:
        raise ValueError("header inventory is not complete")
    numeric_scan_fields = tuple(
        key for key in scan if key != "complete_logical_member_inventory"
    )
    for key in numeric_scan_fields:
        _integer(scan[key], label=f"header inventory scan.{key}")
    if (
        scan["member_count"] != len(raw_members)
        or scan["regular_file_count"] != regular_count
        or scan["zero_size_directory_count"] != directory_count
        or scan["physical_header_count"] != len(raw_members)
        or scan["pax_payload_bytes"] != 0
        or scan["regular_file_padding_bytes_read"] != regular_padding_bytes
        or scan["regular_file_payload_bytes_read"] != 0
    ):
        raise ValueError("header inventory scan counts are inconsistent")
    return members


def _require_zero_range(
    descriptor: int,
    *,
    start: int,
    stop: int,
    label: str,
) -> None:
    cursor = start
    while cursor < stop:
        block = _read_descriptor(
            descriptor,
            start=cursor,
            size=min(1024 * 1024, stop - cursor),
            label=label,
        )
        if any(block):
            raise ValueError(f"{label} contains nonzero data")
        cursor += len(block)


def _require_zero_tar_tail(
    descriptor: int,
    *,
    start: int,
    total_size: int,
) -> None:
    if start < 0 or total_size - start < 2 * BLOCK:
        raise ValueError("source tar is missing its two-block logical EOF")
    _require_zero_range(
        descriptor,
        start=start,
        stop=total_size,
        label="source tar logical EOF/padding",
    )


def _audit_tar_inventory(
    path: Path,
    expected: dict[str, dict[str, Any]],
    *,
    expected_signature: tuple[int, ...],
) -> None:
    descriptor, signature = _open_private(path, label="source container")
    try:
        if signature != expected_signature:
            raise ValueError("tar census does not bind the frozen source container")
        with os.fdopen(os.dup(descriptor), "rb") as source:
            try:
                with tarfile.open(fileobj=source, mode="r:") as archive:
                    observed = list(archive)
            except (OSError, tarfile.TarError) as error:
                raise ValueError(
                    "source container is not a readable plain tar"
                ) from error
        if len(observed) != len(expected):
            raise ValueError("receipt inventory differs from local tar member count")
        for index, ((expected_name, member), observed_member) in enumerate(
            zip(expected.items(), observed)
        ):
            if observed_member.isdir():
                kind = "directory"
                observed_name = observed_member.name.rstrip("/")
            elif observed_member.isfile():
                kind = "regular"
                observed_name = observed_member.name
            else:
                raise ValueError("local tar contains a non-file/non-directory member")
            _safe_member(observed_name, label=f"local tar member {index}.name")
            if (
                observed_name != expected_name
                or observed_member.offset != member["offset"]
                or observed_member.offset_data != member["offset_data"]
                or observed_member.size != member["size_bytes"]
                or kind != member["type"]
                or observed_member.pax_headers
            ):
                raise ValueError(
                    "receipt inventory differs from local tar member facts"
                )
            payload_end = observed_member.offset_data + observed_member.size
            padded_end = (
                observed_member.offset_data
                + ((observed_member.size + BLOCK - 1) // BLOCK) * BLOCK
            )
            _require_zero_range(
                descriptor,
                start=payload_end,
                stop=padded_end,
                label=f"source tar member {index} padding",
            )
        last = observed[-1]
        logical_end = last.offset_data + ((last.size + BLOCK - 1) // BLOCK) * BLOCK
        _require_zero_tar_tail(
            descriptor,
            start=logical_end,
            total_size=signature[4],
        )
        _ensure_open_identity(
            path,
            descriptor,
            signature,
            label="source container",
        )
    finally:
        os.close(descriptor)


def _audit_acquisition_receipt_with_root(
    receipt_source: Path,
    *,
    root: Path,
    root_descriptor: int,
    container: Path,
) -> AcquisitionAudit:
    if receipt_source.parent != root:
        raise ValueError("acquisition receipt must be directly inside output root")
    receipt_name = receipt_source.name
    if SAFE_LOCAL_NAME.fullmatch(receipt_name) is None:
        raise ValueError("acquisition receipt name is unsafe")
    receipt, receipt_signature = _load_receipt(
        Path(receipt_name),
        dir_fd=root_descriptor,
    )
    if receipt["schema_version"] != RECEIPT_SCHEMA:
        raise ValueError("unsupported acquisition receipt schema")
    if receipt["authoritative"] is not False:
        raise ValueError("private acquisition receipt must remain non-authoritative")
    non_claims = receipt["non_claims"]
    if (
        not isinstance(non_claims, list)
        or not non_claims
        or any(not isinstance(item, str) or not item.strip() for item in non_claims)
        or len(set(non_claims)) != len(non_claims)
    ):
        raise ValueError("acquisition receipt non-claims are invalid")
    receipt_digest = _digest(
        receipt["receipt_sha256"], label="acquisition receipt digest"
    )
    unsigned_receipt = dict(receipt)
    unsigned_receipt.pop("receipt_sha256")
    if canonical_sha256(unsigned_receipt) != receipt_digest:
        raise ValueError("acquisition receipt digest mismatch")

    source = _object(
        receipt["source"],
        (
            "acquisition_scope",
            "container_sha256",
            "container_size_bytes",
            "repo_path",
            "repository",
            "revision",
            "upstream_final_entity_etag_sha256",
            "upstream_lfs_sha256",
        ),
        label="acquisition source",
    )
    if source["repository"] != REPOSITORY:
        raise ValueError("acquisition source repository mismatch")
    revision = source["revision"]
    if not isinstance(revision, str) or REVISION.fullmatch(revision) is None:
        raise ValueError("acquisition source revision must be a full Git SHA")
    _safe_member(source["repo_path"], label="acquisition source repo_path")
    _string(source["acquisition_scope"], label="acquisition source scope")
    container_size = _integer(
        source["container_size_bytes"],
        label="acquisition source container size",
        minimum=BLOCK,
    )
    if container_size % BLOCK:
        raise ValueError("acquisition source container is not tar-block aligned")
    container_digest = _digest(
        source["container_sha256"], label="acquisition source container digest"
    )
    lfs_digest = _digest(
        source["upstream_lfs_sha256"], label="acquisition source LFS digest"
    )
    _digest(
        source["upstream_final_entity_etag_sha256"],
        label="acquisition source entity digest",
    )
    (
        observed_container_size,
        observed_container_digest,
        container_signature,
    ) = _hash_private_file(container, label="source container")
    if (
        observed_container_size != container_size
        or observed_container_digest != container_digest
        or lfs_digest != container_digest
    ):
        raise ValueError("local source container identity mismatch")

    inventory = _object(
        receipt["private_header_inventory"],
        (
            "authoritative",
            "container_sha256",
            "container_size_bytes",
            "inventory_sha256",
            "members",
            "non_claims",
            "scan",
            "schema_version",
        ),
        label="private header inventory",
    )
    if (
        inventory["schema_version"] != INVENTORY_SCHEMA
        or inventory["authoritative"] is not False
        or inventory["container_sha256"] != container_digest
        or inventory["container_size_bytes"] != container_size
    ):
        raise ValueError("header inventory source identity mismatch")
    inventory_digest = _digest(
        inventory["inventory_sha256"], label="header inventory digest"
    )
    unsigned_inventory = dict(inventory)
    unsigned_inventory.pop("inventory_sha256")
    if canonical_sha256(unsigned_inventory) != inventory_digest:
        raise ValueError("header inventory digest mismatch")
    members = _audit_members(inventory, container_size=container_size)
    _audit_tar_inventory(
        container,
        members,
        expected_signature=container_signature,
    )

    scanner = _object(
        receipt["scanner"],
        ("complete_logical_member_inventory", "schema_version", "sha256"),
        label="scanner identity",
    )
    if scanner["complete_logical_member_inventory"] is not True:
        raise ValueError("scanner did not claim a complete logical inventory")
    _string(scanner["schema_version"], label="scanner schema")
    _digest(scanner["sha256"], label="scanner digest")
    selection = _object(
        receipt["selection_evidence"],
        ("repository", "revision", "rule", "source_file_sha256", "source_lines"),
        label="selection evidence",
    )
    if (
        selection["repository"] != DEFAULT_CONFIG.source_code_repository
        or selection["revision"] != DEFAULT_CONFIG.source_code_revision
    ):
        raise ValueError("selection evidence source identity mismatch")
    _string(selection["rule"], label="selection evidence rule")
    _digest(selection["source_file_sha256"], label="selection evidence digest")
    _string(selection["source_lines"], label="selection evidence source lines")

    raw_outputs = receipt["outputs"]
    if not isinstance(raw_outputs, list) or len(raw_outputs) != 3:
        raise ValueError("observation receipt must select exactly three outputs")
    local_names: set[str] = set()
    source_members: set[str] = set()
    output_digests: set[str] = set()
    output_signatures: list[tuple[Path, tuple[int, ...], str]] = []
    for index, raw in enumerate(raw_outputs):
        output = _object(
            raw,
            (
                "local_name",
                "observed_sha256",
                "ordinal",
                "size_bytes",
                "source_member",
                "source_offset_data",
            ),
            label=f"selected output {index}",
        )
        if output["ordinal"] != index:
            raise ValueError("selected output ordinals must be 0,1,2 in order")
        local_name = _string(output["local_name"], label="selected output local name")
        if SAFE_LOCAL_NAME.fullmatch(local_name) is None or local_name in local_names:
            raise ValueError("selected output local names are unsafe or duplicated")
        member_name = _safe_member(
            output["source_member"], label="selected output source member"
        )
        member = members.get(member_name)
        if (
            member is None
            or member["type"] != "regular"
            or member_name in source_members
        ):
            raise ValueError("selected output source member is absent or duplicated")
        size = _integer(output["size_bytes"], label="selected output size", minimum=1)
        offset = _integer(
            output["source_offset_data"], label="selected output source offset"
        )
        digest = _digest(output["observed_sha256"], label="selected output digest")
        if size != member["size_bytes"] or offset != member["offset_data"]:
            raise ValueError("selected output does not match its header member")
        local_path = Path(local_name)
        observed_size, observed_digest, output_signature = _hash_private_file(
            local_path,
            label=f"selected output {index} local file",
            dir_fd=root_descriptor,
        )
        if observed_size != size or observed_digest != digest:
            raise ValueError("selected output local byte identity mismatch")
        if (
            _hash_private_range(
                container,
                expected_signature=container_signature,
                start=offset,
                size=size,
                label=f"selected output {index} source container range",
            )
            != digest
        ):
            raise ValueError("selected output digest differs from its container range")
        local_names.add(local_name)
        source_members.add(member_name)
        output_digests.add(digest)
        output_signatures.append(
            (local_path, output_signature, f"selected output {index} local file")
        )
    if len(output_digests) != len(raw_outputs):
        raise ValueError("selected camera outputs contain identical encoded bytes")

    _ensure_path_identity(
        Path(receipt_name),
        receipt_signature,
        label="acquisition receipt",
        dir_fd=root_descriptor,
    )
    for local_path, signature, label in output_signatures:
        _ensure_path_identity(
            local_path,
            signature,
            label=label,
            dir_fd=root_descriptor,
        )
    _ensure_path_identity(
        container,
        container_signature,
        label="source container",
    )

    return AcquisitionAudit(
        receipt_sha256=receipt_digest,
        inventory_sha256=inventory_digest,
        container_sha256=container_digest,
        container_size_bytes=container_size,
        member_count=len(members),
        output_count=len(raw_outputs),
    )


def audit_acquisition_receipt(
    receipt_path: str | Path,
    *,
    output_root: str | Path,
    container_file: str | Path,
) -> AcquisitionAudit:
    receipt_source = Path(os.path.abspath(os.fspath(receipt_path)))
    root = Path(os.path.abspath(os.fspath(output_root)))
    container = Path(os.path.abspath(os.fspath(container_file)))
    root_descriptor, root_signature = _open_private_directory(
        root,
        label="private output root",
    )
    try:
        audit = _audit_acquisition_receipt_with_root(
            receipt_source,
            root=root,
            root_descriptor=root_descriptor,
            container=container,
        )
        _ensure_directory_identity(
            root,
            root_descriptor,
            root_signature,
            label="private output root",
        )
        return audit
    finally:
        os.close(root_descriptor)
