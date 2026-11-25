"""Read-only deterministic HyperKvasir catalog and source identity helpers."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    filename: str
    finding: str
    location: str
    width: int
    height: int
    source_frames: int
    source_fps: float
    length_seconds: float



@dataclass(frozen=True)
class DataUnit:
    ordinal: int
    source: Candidate
    temporal_view: str

    @property
    def sample_id(self) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{self.ordinal:09d}"


def expand_data_units(candidates: list[Candidate]) -> list[DataUnit]:
    units = [
        DataUnit(ordinal=source.ordinal * len(config.TEMPORAL_VIEWS) + view_index,
                 source=source, temporal_view=temporal_view)
        for source in candidates
        for view_index, temporal_view in enumerate(config.TEMPORAL_VIEWS)
    ]
    if len(units) != config.EXPECTED_DATA_UNITS:
        raise ValueError("expanded data-unit census differs from the frozen contract")
    return units


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def infer_location(finding: str) -> str:
    text = finding.casefold()
    for term, label in (
        ("ileocecal", "ileocecal valve"),
        ("ileo cecal", "ileocecal valve"),
        ("rectum", "rectum"),
        ("rectal", "rectum"),
        ("cecum", "cecum"),
        ("caecum", "cecum"),
        ("cecal", "cecum"),
        ("caecal", "cecum"),
        ("colon", "colon"),
        ("colonic", "colon"),
        ("anastomosis", "anastomosis"),
        ("anastomotic", "anastomosis"),
        ("duodenum", "duodenum"),
        ("duodenal", "duodenum"),
        ("pylorus", "pylorus"),
        ("stomach", "stomach"),
        ("gastric", "stomach"),
        ("antrum", "stomach"),
        ("antral", "stomach"),
        ("oesoph", "oesophagus"),
        ("esoph", "oesophagus"),
        ("barrett", "oesophagus"),
        ("upper gi", "upper gastrointestinal tract"),
    ):
        if term in text:
            return label
    return "unspecified"


def load_catalog(metadata_path: Path, archive: zipfile.ZipFile) -> list[Candidate]:
    """Build the canonical catalog from the archive's authoritative videoID map.

    The repository CSV is retained and hash-checked as the official technical metadata source, but
    20 historical human-readable filenames in that CSV do not match the immutable archive members.
    The archive's own `video-annotations.csv` is therefore the pairing authority; this prevents a
    silent row-order or basename substitution.
    """
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        technical_rows = list(csv.DictReader(handle, delimiter=";"))
    if len(technical_rows) != config.EXPECTED_CANDIDATES:
        raise ValueError(f"expected {config.EXPECTED_CANDIDATES} technical metadata rows, got {len(technical_rows)}")
    annotation_member = "hyper-kvasir-videos/video-annotations.csv"
    try:
        annotation_bytes = archive.read(annotation_member)
    except KeyError as exc:
        raise ValueError(f"missing archive annotation member: {annotation_member}") from exc
    rows = list(csv.DictReader(io.StringIO(annotation_bytes.decode("utf-8-sig")), delimiter=";"))
    if len(rows) != config.EXPECTED_CANDIDATES or set(rows[0]) != {"videoID", "finding"}:
        raise ValueError("archive annotation catalog differs from the pinned 373-row contract")
    technical_by_stem = {Path(row["file-name"]).stem.casefold(): row for row in technical_rows}
    if len(technical_by_stem) != config.EXPECTED_CANDIDATES:
        raise ValueError("technical metadata contains duplicate source IDs")
    annotation_ids = {row["videoID"].strip().casefold() for row in rows}
    if len(annotation_ids) != config.EXPECTED_CANDIDATES:
        raise ValueError("archive annotation catalog contains empty or duplicate videoIDs")
    match_count = len(annotation_ids & set(technical_by_stem))
    if match_count != config.EXPECTED_TECHNICAL_ID_MATCHES:
        raise ValueError(
            f"expected {config.EXPECTED_TECHNICAL_ID_MATCHES} archive/technical ID matches, got {match_count}"
        )
    candidates: list[Candidate] = []
    seen_video_ids: set[str] = set()
    for ordinal, row in enumerate(rows):
        required = {"videoID", "finding"}
        if not required.issubset(row):
            raise ValueError(f"metadata columns differ at row {ordinal}")
        video_id = row["videoID"].strip()
        if not video_id or video_id.casefold() in seen_video_ids:
            raise ValueError(f"archive videoID is empty or duplicated at row {ordinal}")
        seen_video_ids.add(video_id.casefold())
        filename = f"{video_id}.avi"
        finding = re.sub(r"\s+", " ", row["finding"].strip()) or "unspecified"
        technical = technical_by_stem.get(video_id.casefold(), {})
        frames = int(technical.get("number-of-frames") or 0)
        fps = float(technical.get("fps") or 0)
        candidates.append(Candidate(
            ordinal=ordinal, filename=filename, finding=finding,
            location=infer_location(finding), width=int(technical.get("width") or 0), height=int(technical.get("height") or 0),
            source_frames=frames, source_fps=fps, length_seconds=float(technical.get("length") or 0),
        ))
    return candidates


def archive_member_for(zf: zipfile.ZipFile, filename: str) -> str:
    matches = [name for name in zf.namelist() if Path(name).name == filename]
    if len(matches) != 1:
        folded = [name for name in zf.namelist() if Path(name).name.casefold() == filename.casefold()]
        matches = folded
    if len(matches) != 1:
        raise ValueError(f"archive member is not uniquely identified: {filename!r} ({matches[:3]})")
    return matches[0]
