#!/usr/bin/env python3
"""Range-extract a deterministic minimal Core 1.0 source pool for 3,600 units."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path
from collections import defaultdict, deque

from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for value in (ROOT, SCRIPTS):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from build_candidate_inventory import scan_file  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    DATASET_ARCHIVE_BYTES,
    DATASET_ARCHIVE_URL,
    DEFAULT_CONFIG,
    GATE_B_REQUIRED_SOURCE_RELPATHS,
    NO_ARM_COMPRESSED_BYTES,
    NO_ARM_MANIFEST_SHA256,
    NO_ARM_MEMBER_COUNT,
    NO_ARM_NONEMPTY_MEMBER_COUNT,
    NO_ARM_UNCOMPRESSED_BYTES,
)

BATCH_SIZE = 8
GRF_RICH_STUDIES = {
    "Camargo2021",
    "Carter2023",
    "Fregly2012",
    "Hamner2013",
    "Li2021",
    "Moore2015",
    "Santos2017",
    "Tan2021",
    "Tan2022",
    "Uhlrich2023",
    "Wang2023",
    "vanderZee2022",
}


def crc32_file(path: Path) -> int:
    value = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value = zlib.crc32(chunk, value)
    return value & 0xFFFFFFFF


def central_digest(infos: list) -> str:
    rows = [
        {
            "path": info.filename,
            "size": info.file_size,
            "compressed_size": info.compress_size,
            "crc32": f"{info.CRC:08x}",
        }
        for info in sorted(infos, key=lambda item: item.filename)
    ]
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def extract_member(archive: RemoteZip, info, raw_root: Path) -> tuple[Path, str]:
    destination = (raw_root / info.filename).resolve()
    root = raw_root.resolve()
    if root not in destination.parents or destination.suffix.lower() != ".b3d":
        raise ValueError(f"unsafe archive member: {info.filename}")
    if destination.exists():
        if destination.is_symlink() or destination.stat().st_size != info.file_size or crc32_file(destination) != info.CRC:
            raise ValueError(f"existing extraction identity mismatch: {info.filename}")
        return destination, "verified-existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        raise ValueError(f"stale partial extraction requires inspection: {temporary}")
    crc = 0
    size = 0
    try:
        with archive.open(info) as source, temporary.open("xb") as target:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                target.write(chunk)
                crc = zlib.crc32(chunk, crc)
                size += len(chunk)
        if size != info.file_size or (crc & 0xFFFFFFFF) != info.CRC:
            raise ValueError(f"extracted member identity mismatch: {info.filename}")
        os.rename(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination, "created"


def extract_remote(filename: str, raw_root: Path) -> tuple[Path, str]:
    with RemoteZip(DATASET_ARCHIVE_URL) as archive:
        return extract_member(archive, archive.getinfo(filename), raw_root)


def member_study(filename: str) -> str:
    matches = [
        part.removesuffix("_Formatted_No_Arm")
        for part in filename.split("/")
        if part.endswith("_Formatted_No_Arm")
    ]
    if len(matches) != 1:
        raise ValueError(f"cannot identify one study from {filename}")
    return matches[0]


def balanced_source_order(infos: list) -> list:
    grouped: dict[str, deque] = defaultdict(deque)
    for info in infos:
        grouped[member_study(info.filename)].append(info)
    for study in grouped:
        grouped[study] = deque(
            sorted(grouped[study], key=lambda info: (-info.file_size, info.filename))
        )
    result = []
    while any(grouped.values()):
        for study in sorted(grouped):
            if grouped[study]:
                result.append(grouped[study].popleft())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", type=int, default=DEFAULT_CONFIG.full_target_count)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    if args.target != DEFAULT_CONFIG.full_target_count:
        raise SystemExit(f"formal acquisition target must equal {DEFAULT_CONFIG.full_target_count}")
    with RemoteZip(DATASET_ARCHIVE_URL) as archive:
        all_infos = archive.infolist()
        no_arm = [
            info for info in all_infos
            if "/No_Arm/" in info.filename and info.filename.endswith(".b3d")
        ]
        nonempty = [info for info in no_arm if info.file_size > 0]
        if (
            len(no_arm) != NO_ARM_MEMBER_COUNT
            or len(nonempty) != NO_ARM_NONEMPTY_MEMBER_COUNT
            or sum(info.file_size for info in no_arm) != NO_ARM_UNCOMPRESSED_BYTES
            or sum(info.compress_size for info in no_arm) != NO_ARM_COMPRESSED_BYTES
            or central_digest(no_arm) != NO_ARM_MANIFEST_SHA256
        ):
            raise SystemExit("official No_Arm archive census/digest changed")
        by_name = {info.filename: info for info in nonempty}
        missing_required = sorted(set(GATE_B_REQUIRED_SOURCE_RELPATHS) - set(by_name))
        if missing_required:
            raise SystemExit(f"required Gate B members are absent: {missing_required}")
        required = [by_name[name] for name in GATE_B_REQUIRED_SOURCE_RELPATHS]
        remaining = balanced_source_order(
            [
                info
                for info in nonempty
                if info.filename not in GATE_B_REQUIRED_SOURCE_RELPATHS
                and member_study(info.filename) in GRF_RICH_STUDIES
            ]
        )
        ordered = required + remaining
        rows = []
        total_candidates = 0
        candidate_studies: set[str] = set()
        rejected = []
        for batch_start in range(0, len(ordered), BATCH_SIZE):
            batch = ordered[batch_start : batch_start + BATCH_SIZE]
            with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as executor:
                extracted = list(
                    executor.map(
                        lambda info: extract_remote(info.filename, args.raw_root),
                        batch,
                    )
                )
            for batch_offset, (info, (path, status)) in enumerate(zip(batch, extracted)):
                source_rank = batch_start + batch_offset
                try:
                    candidates = scan_file(path, args.raw_root, {})
                except Exception as exc:
                    candidates = []
                    rejected.append({"path": info.filename, "reason": str(exc)})
                total_candidates += len(candidates)
                candidate_studies.update(row["study"] for row in candidates)
                rows.append(
                    {
                        "source_rank": source_rank,
                        "path": info.filename,
                        "size_bytes": info.file_size,
                        "compressed_size_bytes": info.compress_size,
                        "crc32": f"{info.CRC:08x}",
                        "eligible_windows": len(candidates),
                        "extraction_status": status,
                    }
                )
                print(json.dumps({"source_rank": source_rank, "path": info.filename, "eligible_windows": len(candidates), "cumulative_candidates": total_candidates}), flush=True)
            if (
                total_candidates >= args.target
                and len(candidate_studies) >= 5
                and all(
                    name in {row["path"] for row in rows}
                    for name in GATE_B_REQUIRED_SOURCE_RELPATHS
                )
            ):
                break
    if total_candidates < args.target:
        raise SystemExit(f"complete archive cannot satisfy target: {total_candidates} < {args.target}")
    receipt = {
        "schema": "task-614-source-acquisition/1",
        "archive_url": DATASET_ARCHIVE_URL,
        "archive_size_bytes": DATASET_ARCHIVE_BYTES,
        "no_arm_manifest_sha256": NO_ARM_MANIFEST_SHA256,
        "selection_order": "three-frozen-gate-b-members-then-eight-member-study-round-robin-batches-from-frozen-grf-rich-studies-each-by-descending-uncompressed-size-and-path-until-target-and-five-studies",
        "required_members": list(GATE_B_REQUIRED_SOURCE_RELPATHS),
        "target_candidate_count": args.target,
        "selected_source_count": len(rows),
        "eligible_window_count": total_candidates,
        "candidate_study_count": len(candidate_studies),
        "candidate_studies": sorted(candidate_studies),
        "selected_compressed_bytes": sum(row["compressed_size_bytes"] for row in rows),
        "selected_uncompressed_bytes": sum(row["size_bytes"] for row in rows),
        "rejected_sources": rejected,
        "sources": rows,
    }
    receipt["source_pool_sha256"] = hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "sources"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
