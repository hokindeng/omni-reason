"""Deterministic, read-only Task Catalog XLSX export for Task 293."""

from __future__ import annotations

import hashlib
import posixpath
import re
import zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree

from .manifests import canonical_sha256


TASK_CATALOG_EXPORT_SCHEMA = "task293-task-catalog-export/1"
BETA_SHEET_NAME = "AgiBotWorld-Beta"
ELIGIBLE_END_EFFECTOR = "grippers"
EXPECTED_HEADERS = (
    "task_id",
    "task_name_EN",
    "end-effector",
    "total_action-slices",
    "duration(s)",
    "scenarios",
    "example of action_text",
)

_CELL_REFERENCE = re.compile(r"^([A-Z]+)([1-9][0-9]*)$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SPREADSHEET_NAMESPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELATIONSHIP_NAMESPACE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
)
_PACKAGE_RELATIONSHIP_NAMESPACE = (
    "http://schemas.openxmlformats.org/package/2006/relationships"
)
_WORKSHEET_RELATIONSHIP = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
)
_MAX_XLSX_BYTES = 10 * 1024 * 1024
_MAX_MEMBER_BYTES = 16 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
_MAX_ROWS = 100_000


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _column_index(reference: str) -> tuple[int, int]:
    match = _CELL_REFERENCE.fullmatch(reference)
    if match is None:
        raise ValueError(
            f"Task Catalog contains an invalid cell reference: {reference}"
        )
    column = 0
    for character in match.group(1):
        column = column * 26 + ord(character) - ord("A") + 1
    return column, int(match.group(2))


def _safe_member_name(name: str) -> str:
    candidate = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or candidate.is_absolute()
        or name != candidate.as_posix()
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise ValueError("Task Catalog XLSX contains an unsafe ZIP member name")
    return candidate.as_posix()


def _safe_relative_path(value: str) -> str:
    candidate = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or candidate.is_absolute()
        or value != candidate.as_posix()
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise ValueError("upstream_relative_path must be a safe relative POSIX path")
    return candidate.as_posix()


def _integer_cell(value: str, *, label: str) -> int:
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"{label} must be an integer-valued numeric cell") from error
    if not parsed.is_finite() or parsed != parsed.to_integral_value() or parsed < 0:
        raise ValueError(f"{label} must be an integer-valued numeric cell")
    return int(parsed)


def _read_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    try:
        payload = archive.read(name)
    except KeyError as error:
        raise ValueError(f"Task Catalog XLSX is missing {name}") from error
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise ValueError("Task Catalog XLSX XML must not contain a DTD or entity")
    try:
        return ElementTree.fromstring(payload)
    except ElementTree.ParseError as error:
        raise ValueError(f"Task Catalog XLSX contains invalid XML in {name}") from error


def _shared_strings(archive: zipfile.ZipFile) -> tuple[str, ...]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return ()
    root = _read_xml(archive, "xl/sharedStrings.xml")
    namespace = f"{{{_SPREADSHEET_NAMESPACE}}}"
    return tuple(
        "".join(node.text or "" for node in item.iter(namespace + "t"))
        for item in root.findall(namespace + "si")
    )


def _worksheet_name(archive: zipfile.ZipFile, sheet_name: str) -> str:
    namespace = f"{{{_SPREADSHEET_NAMESPACE}}}"
    relationship_key = f"{{{_RELATIONSHIP_NAMESPACE}}}id"
    workbook = _read_xml(archive, "xl/workbook.xml")
    matching_ids = [
        sheet.get(relationship_key)
        for sheet in workbook.findall(f"{namespace}sheets/{namespace}sheet")
        if sheet.get("name") == sheet_name
    ]
    if len(matching_ids) != 1 or matching_ids[0] is None:
        raise ValueError(f"Task Catalog must contain exactly one {sheet_name!r} sheet")

    package_namespace = f"{{{_PACKAGE_RELATIONSHIP_NAMESPACE}}}"
    relationships = _read_xml(archive, "xl/_rels/workbook.xml.rels")
    matches = [
        relationship
        for relationship in relationships.findall(package_namespace + "Relationship")
        if relationship.get("Id") == matching_ids[0]
    ]
    if len(matches) != 1:
        raise ValueError("Task Catalog sheet relationship is missing or duplicated")
    relationship = matches[0]
    if (
        relationship.get("Type") != _WORKSHEET_RELATIONSHIP
        or relationship.get("TargetMode") == "External"
    ):
        raise ValueError(
            "Task Catalog sheet must use an internal worksheet relationship"
        )
    target = relationship.get("Target")
    if target is None or "\\" in target:
        raise ValueError("Task Catalog worksheet relationship target is invalid")
    normalized = posixpath.normpath(posixpath.join("xl", target))
    if (
        not normalized.startswith("xl/worksheets/")
        or ".." in PurePosixPath(normalized).parts
    ):
        raise ValueError("Task Catalog worksheet relationship escapes worksheets/")
    return normalized


def _cell_text(
    cell: ElementTree.Element,
    *,
    shared_strings: tuple[str, ...],
) -> str:
    namespace = f"{{{_SPREADSHEET_NAMESPACE}}}"
    if cell.find(namespace + "f") is not None:
        raise ValueError("Task Catalog formulas are not accepted")
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        inline = cell.find(namespace + "is")
        return (
            ""
            if inline is None
            else "".join(node.text or "" for node in inline.iter(namespace + "t"))
        )
    value = cell.find(namespace + "v")
    if value is None or value.text is None:
        return ""
    if cell_type == "s":
        try:
            index = int(value.text)
            return shared_strings[index]
        except (IndexError, ValueError) as error:
            raise ValueError("Task Catalog shared-string index is invalid") from error
    if cell_type not in {None, "n"}:
        raise ValueError(f"Task Catalog cell type {cell_type!r} is unsupported")
    return value.text


def _xlsx_rows(path: Path) -> list[tuple[int, list[str]]]:
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if not members:
                raise ValueError("Task Catalog XLSX ZIP is empty")
            names: set[str] = set()
            total_uncompressed = 0
            for member in members:
                name = _safe_member_name(member.filename)
                if name in names:
                    raise ValueError("Task Catalog XLSX contains duplicate ZIP members")
                names.add(name)
                if member.flag_bits & 0x1:
                    raise ValueError(
                        "Task Catalog XLSX must not contain encrypted members"
                    )
                if member.file_size > _MAX_MEMBER_BYTES:
                    raise ValueError("Task Catalog XLSX member exceeds the size limit")
                total_uncompressed += member.file_size
            if total_uncompressed > _MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise ValueError(
                    "Task Catalog XLSX exceeds the uncompressed size limit"
                )

            shared = _shared_strings(archive)
            sheet_path = _worksheet_name(archive, BETA_SHEET_NAME)
            sheet = _read_xml(archive, sheet_path)
    except zipfile.BadZipFile as error:
        raise ValueError("Task Catalog is not a valid XLSX ZIP") from error

    namespace = f"{{{_SPREADSHEET_NAMESPACE}}}"
    rows: list[tuple[int, list[str]]] = []
    seen_rows: set[int] = set()
    for row in sheet.iter(namespace + "row"):
        raw_row_number = row.get("r")
        if raw_row_number is None or not raw_row_number.isdigit():
            raise ValueError("Task Catalog row number is invalid")
        row_number = int(raw_row_number)
        if row_number < 1 or row_number > _MAX_ROWS or row_number in seen_rows:
            raise ValueError("Task Catalog row number is duplicated or outside limits")
        seen_rows.add(row_number)
        cells = [""] * len(EXPECTED_HEADERS)
        seen_columns: set[int] = set()
        for cell in row.findall(namespace + "c"):
            reference = cell.get("r")
            if reference is None:
                raise ValueError("Task Catalog cell is missing its reference")
            column, referenced_row = _column_index(reference)
            if referenced_row != row_number or column in seen_columns:
                raise ValueError(
                    "Task Catalog cell reference is inconsistent or duplicated"
                )
            seen_columns.add(column)
            value = _cell_text(cell, shared_strings=shared)
            if column <= len(EXPECTED_HEADERS):
                cells[column - 1] = value
            elif value:
                raise ValueError("Task Catalog has non-empty cells after column G")
        rows.append((row_number, cells))
    rows.sort(key=lambda item: item[0])
    return rows


def build_task_catalog_export(
    workbook: str | Path,
    *,
    upstream_relative_path: str,
    expected_upstream_sha256: str,
) -> dict[str, Any]:
    """Export exact gripper rows without upgrading the workbook's authority."""

    source = Path(workbook)
    if (
        source.is_symlink()
        or not source.is_file()
        or source.stat().st_size <= 0
        or source.stat().st_size > _MAX_XLSX_BYTES
    ):
        raise ValueError("Task Catalog workbook must be a bounded regular file")
    if not _SHA256.fullmatch(expected_upstream_sha256):
        raise ValueError("expected_upstream_sha256 must be a lowercase SHA-256")
    relative_path = _safe_relative_path(upstream_relative_path)
    before = source.stat()
    signature = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    observed_sha256 = _sha256_file(source)
    if observed_sha256 != expected_upstream_sha256:
        raise ValueError("Task Catalog workbook differs from the expected digest")
    rows = _xlsx_rows(source)
    after = source.stat()
    if signature != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("Task Catalog workbook changed during export")
    if not rows or rows[0] != (1, list(EXPECTED_HEADERS)):
        raise ValueError(
            "Task Catalog Beta sheet headers differ from the frozen contract"
        )

    records: list[dict[str, str]] = []
    all_task_ids: set[str] = set()
    action_slices_total = 0
    footer_total: int | None = None
    for row_number, cells in rows[1:]:
        if not any(cells):
            continue
        if all(not value for index, value in enumerate(cells) if index != 3):
            if footer_total is not None:
                raise ValueError("Task Catalog contains duplicate summary footers")
            footer_total = _integer_cell(
                cells[3], label=f"row {row_number} action-slices footer"
            )
            continue
        if footer_total is not None:
            raise ValueError("Task Catalog contains task rows after its summary footer")
        if any(
            not value or value != value.strip() or "\x00" in value for value in cells
        ):
            raise ValueError(
                f"Task Catalog row {row_number} is incomplete or untrimmed"
            )
        task_id = str(_integer_cell(cells[0], label=f"row {row_number} task_id"))
        action_slices = _integer_cell(
            cells[3], label=f"row {row_number} total_action-slices"
        )
        action_slices_total += action_slices
        if task_id in all_task_ids:
            raise ValueError("Task Catalog contains a duplicate task_id")
        all_task_ids.add(task_id)
        if cells[2] != ELIGIBLE_END_EFFECTOR:
            continue
        source_row = {
            "sheet": BETA_SHEET_NAME,
            "row": row_number,
            "task_id": task_id,
            "task_name_EN": cells[1],
            "end-effector": cells[2],
            "total_action-slices": action_slices,
            "duration(s)": cells[4],
            "scenarios": cells[5],
            "example of action_text": cells[6],
        }
        records.append(
            {
                "task_id": task_id,
                "end_effector": ELIGIBLE_END_EFFECTOR,
                "source_row_sha256": canonical_sha256(source_row),
            }
        )
    if not records:
        raise ValueError("Task Catalog has no exact grippers records")
    if footer_total is None or footer_total != action_slices_total:
        raise ValueError("Task Catalog action-slices footer does not match task rows")

    result: dict[str, Any] = {
        "schema_version": TASK_CATALOG_EXPORT_SCHEMA,
        "upstream_relative_path": relative_path,
        "upstream_sha256": observed_sha256,
        "record_count": len(records),
        "records": records,
    }
    result["task_catalog_export_sha256"] = canonical_sha256(result)
    return result
