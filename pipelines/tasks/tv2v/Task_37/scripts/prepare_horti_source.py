#!/usr/bin/env python3
"""Verify Horti-M3 and stage the seven audited 2023 Task 37 source windows."""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import zipfile
import zlib


ARCHIVE_BYTES = 28_284_894_698
ARCHIVE_MD5 = "7f1f5e84b5ab0846efefb507dee14c79"
ARCHIVE_JPEG_COUNT = 7_856
ANNOTATION_SCHEMA = "task37-horti-m3-treatment-annotations/1"
DATE_BASIS = (
    "derived from the source-recorded 2023-05-01 planting date and "
    "source-recorded 15-day fertilization cadence"
)
TREATMENT_DATE = date(2023, 5, 16)
INPUT_DAYS = set(range(10, 16))
TARGET_DAYS = set(range(17, 23))
CAPTURES_PER_DAY = 4
ARCHIVE_RELATIVE_KEY = "upstream/2023-2025 Tomato dataset.zip"

FORMULATIONS = {
    "T1": "KNO3=134, NH4H2PO4=77, KH2PO4=0, K2SO4=348, MgSO4.7H2O=246, CaCl2=444, CaNO3.4H2O=0",
    "T2": "KNO3=269, NH4H2PO4=77, KH2PO4=0, K2SO4=174, MgSO4.7H2O=246, CaCl2=444, CaNO3.4H2O=0",
    "T3": "KNO3=404, NH4H2PO4=77, KH2PO4=0, K2SO4=0, MgSO4.7H2O=246, CaCl2=444, CaNO3.4H2O=0",
    "T4": "KNO3=404, NH4H2PO4=77, KH2PO4=0, K2SO4=0, MgSO4.7H2O=246, CaCl2=296, CaNO3.4H2O=118",
    "T5": "KNO3=404, NH4H2PO4=77, KH2PO4=0, K2SO4=0, MgSO4.7H2O=246, CaCl2=148, CaNO3.4H2O=236",
    "T6": "KNO3=404, NH4H2PO4=77, KH2PO4=0, K2SO4=0, MgSO4.7H2O=246, CaCl2=0, CaNO3.4H2O=354",
    "CK": "KNO3=0, NH4H2PO4=0, KH2PO4=272, K2SO4=523, MgSO4.7H2O=246, CaCl2=444, CaNO3.4H2O=0",
}

ZONES = (
    ("111,211", "zone-111-211", ("T1", "T2"), "train"),
    ("214,311", "zone-214-311", ("T2", "T3"), "train"),
    ("314,711", "zone-314-711", ("CK", "T3"), "val"),
    ("511,411", "zone-511-411", ("T4", "T5"), "train"),
    ("514,611", "zone-514-611", ("T5", "T6"), "train"),
    ("517,614", "zone-517-614", ("T5", "T6"), "train"),
    ("714,", "zone-714", ("CK",), "test"),
)

FILENAME_PATTERN = re.compile(
    r"^5_(?P<day>[0-9]{1,2})_(?P<order>[0-9]+)\.(?:jpg|jpeg)$",
    re.IGNORECASE,
)


def _archive_digests(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def _normalise_zone(value: str) -> str:
    return value.strip().replace("，", ",")


def _copy_zip_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
) -> None:
    if destination.exists():
        crc = 0
        with destination.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                crc = zlib.crc32(block, crc)
        if destination.stat().st_size != info.file_size or crc != info.CRC:
            raise ValueError(f"existing staged Raw object differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(info, "r") as source, destination.open("xb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)


def _one_member(infos: list[zipfile.ZipInfo], basename: str) -> zipfile.ZipInfo:
    matches = [
        info
        for info in infos
        if not info.is_dir()
        and PurePosixPath(info.filename).name.casefold() == basename.casefold()
        and info.filename.startswith("2023-2025 Tomato dataset/")
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {basename!r} member, found {len(matches)}")
    return matches[0]


def _summary(codes: tuple[str, ...]) -> str:
    details = "; ".join(f"{code}: {FORMULATIONS[code]}" for code in codes)
    joined = " and ".join(codes)
    return (
        f"Camera zone plant IDs map to treatment codes {joined}. Apply the source-recorded "
        "Yamazaki-based tomato nutrient-solution plan every 15 days after planting. "
        f"Source formulation-table values (the source does not state units): {details}"
    )


def _select_required_window(
    upstream_zone: str,
    candidates: list[tuple[date, int, zipfile.ZipInfo]],
) -> list[tuple[date, int, zipfile.ZipInfo]]:
    positions = [(capture_date, order) for capture_date, order, _ in candidates]
    if len(positions) != len(set(positions)):
        raise ValueError(f"May capture grid for {upstream_zone} has duplicate positions")
    required_positions = {
        (date(2023, 5, day), order)
        for day in sorted(INPUT_DAYS | TARGET_DAYS)
        for order in range(1, CAPTURES_PER_DAY + 1)
    }
    selected = [
        item
        for item in candidates
        if item[0].day in INPUT_DAYS or item[0].day in TARGET_DAYS
    ]
    selected_positions = {(capture_date, order) for capture_date, order, _ in selected}
    if selected_positions != required_positions or len(selected) != len(required_positions):
        missing = sorted(required_positions - selected_positions)
        unexpected = sorted(selected_positions - required_positions)
        raise ValueError(
            f"required 48-position window for {upstream_zone} differs: "
            f"missing={missing}, unexpected={unexpected}"
        )
    return selected


def _stage(
    archive_path: Path,
    raw_root: Path,
    dataset_card: Path,
) -> dict[str, object]:
    if archive_path.resolve() != (raw_root / ARCHIVE_RELATIVE_KEY).resolve():
        raise ValueError(f"archive must be staged at Raw/{ARCHIVE_RELATIVE_KEY}")
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("archive byte size differs from the audited Zenodo release")
    archive_md5, archive_sha256 = _archive_digests(archive_path)
    if archive_md5 != ARCHIVE_MD5:
        raise ValueError("archive MD5 differs from the audited Zenodo release")

    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC validation failed at {bad_member}")
        infos = archive.infolist()
        jpeg_infos = [
            info
            for info in infos
            if not info.is_dir()
            and PurePosixPath(info.filename).suffix.casefold() in {".jpg", ".jpeg"}
        ]
        if len(jpeg_infos) != ARCHIVE_JPEG_COUNT:
            raise ValueError("archive JPEG count differs from the audited central directory")

        readme_info = _one_member(infos, "README.md")
        scheme_info = _one_member(infos, "Fertilization Scheme.docx")
        record_targets = (
            (readme_info, raw_root / "records" / "README.md"),
            (scheme_info, raw_root / "records" / "Fertilization Scheme.docx"),
        )
        for info, target in record_targets:
            _copy_zip_member(archive, info, target)

        frames: list[dict[str, object]] = []
        events: list[dict[str, object]] = []
        may_capture_counts: dict[str, int] = {}
        nonselected_missing_positions: dict[str, list[str]] = {}
        for upstream_zone, camera_zone, codes, split in ZONES:
            candidates: list[tuple[date, int, zipfile.ZipInfo]] = []
            for info in jpeg_infos:
                member = PurePosixPath(info.filename)
                if "/2023/" not in f"/{info.filename}":
                    continue
                if _normalise_zone(member.parent.name) != upstream_zone:
                    continue
                match = FILENAME_PATTERN.fullmatch(member.name)
                if match is None:
                    continue
                capture_date = date(2023, 5, int(match.group("day")))
                capture_order = int(match.group("order"))
                candidates.append((capture_date, capture_order, info))
            candidates.sort(key=lambda item: (item[0], item[1], item[2].filename))
            may_capture_counts[camera_zone] = len(candidates)
            expected_positions = {
                (date(2023, 5, day), order)
                for day in range(1, 32)
                for order in range(1, CAPTURES_PER_DAY + 1)
            }
            observed_positions = {
                (capture_date, order) for capture_date, order, _ in candidates
            }
            gaps = sorted(expected_positions - observed_positions)
            nonselected_missing_positions[camera_zone] = [
                f"{capture_date.isoformat()}#{order}" for capture_date, order in gaps
            ]
            selected = _select_required_window(upstream_zone, candidates)
            sequence_id = f"2023-{camera_zone}"
            for capture_date, capture_order, info in selected:
                relative_key = (
                    f"frames/2023/{camera_zone}/{capture_date.isoformat()}-"
                    f"{capture_order:02d}.jpg"
                )
                _copy_zip_member(archive, info, raw_root / relative_key)
                frames.append(
                    {
                        "relative_key": relative_key,
                        "archive_member": info.filename,
                        "capture_date": capture_date.isoformat(),
                        "capture_order": capture_order,
                        "sequence_id": sequence_id,
                        "camera_zone": camera_zone,
                    }
                )
            event_id = f"2023-first-15-day-fertilization-{camera_zone}"
            events.append(
                {
                    "event_id": event_id,
                    "sequence_id": sequence_id,
                    "camera_zone": camera_zone,
                    "crop": "tomato",
                    "type": "fertilization",
                    "start_date": TREATMENT_DATE.isoformat(),
                    "end_date": TREATMENT_DATE.isoformat(),
                    "date_basis": DATE_BASIS,
                    "treatment_codes": list(codes),
                    "prompt_treatment_summary": _summary(codes),
                    "split": split,
                    "record": {
                        "relative_key": "records/README.md",
                        "locator": (
                            "Acquisition time; Appendix > Fertilizer application scheme; "
                            "Other files > 2023 planting date"
                        ),
                    },
                }
            )

    annotation = {
        "schema_version": ANNOTATION_SCHEMA,
        "upstream": {
            "dataset": "Horti-M3-Tomato",
            "doi": "10.5281/zenodo.17217565",
            "archive_filename": "2023-2025 Tomato dataset.zip",
            "archive_bytes": ARCHIVE_BYTES,
            "archive_md5": ARCHIVE_MD5,
        },
        "archive_sha256": archive_sha256,
        "selection": {
            "year": 2023,
            "planting_date": "2023-05-01",
            "derived_first_fertilization_date": TREATMENT_DATE.isoformat(),
            "input_dates": ["2023-05-10", "2023-05-15"],
            "excluded_boundary_date": TREATMENT_DATE.isoformat(),
            "target_dates": ["2023-05-17", "2023-05-22"],
            "captures_per_day": CAPTURES_PER_DAY,
            "camera_zone_count": len(ZONES),
            "may_capture_counts_by_zone": may_capture_counts,
            "nonselected_missing_positions_by_zone": nonselected_missing_positions,
        },
        "frames": sorted(
            frames,
            key=lambda frame: (
                str(frame["sequence_id"]),
                str(frame["capture_date"]),
                int(frame["capture_order"]),
            ),
        ),
        "events": sorted(events, key=lambda event: str(event["sequence_id"])),
    }
    annotation_path = raw_root / "annotations" / "treatment_annotations.json"
    annotation_text = json.dumps(annotation, ensure_ascii=False, indent=2) + "\n"
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    if annotation_path.exists():
        if annotation_path.read_text(encoding="utf-8") != annotation_text:
            raise ValueError(f"existing staged Raw object differs: {annotation_path}")
    else:
        annotation_path.write_text(annotation_text, encoding="utf-8")
    card_target = raw_root / "DATASET_CARD.md"
    if card_target.exists():
        if hashlib.sha256(card_target.read_bytes()).digest() != hashlib.sha256(
            dataset_card.read_bytes()
        ).digest():
            raise ValueError(f"existing staged Raw object differs: {card_target}")
    else:
        shutil.copy2(dataset_card, card_target)
    return {
        "schema": "task37-horti-source-preparation/1",
        "status": "PASS",
        "archive_bytes": ARCHIVE_BYTES,
        "archive_md5": archive_md5,
        "archive_sha256": archive_sha256,
        "selected_frames": len(frames),
        "events": len(events),
        "input_dates": ["2023-05-10", "2023-05-15"],
        "target_dates": ["2023-05-17", "2023-05-22"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--dataset-card", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    if not args.dataset_card.is_file():
        raise FileNotFoundError(args.dataset_card)
    print(json.dumps(_stage(args.archive, args.raw_root, args.dataset_card), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
