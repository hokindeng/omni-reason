"""Exact source discovery, candidate ordering, and video probing."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import (
    SOURCE_EXPECTED_FRAMES,
    SOURCE_EXPECTED_UNITS,
    SOURCE_FILELIST,
    SOURCE_HEIGHT,
    SOURCE_VIDEO_DIRECTORY,
    SOURCE_WIDTH,
    TASK_ID,
    TASK_NAME,
)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    file_name: str
    ef: float
    split: str
    frame_height: int
    frame_width: int
    declared_fps: float
    declared_frames: int

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:09d}"

    def source_path(self, source_root: Path) -> Path:
        return source_root / SOURCE_VIDEO_DIRECTORY / self.file_name


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    bytes: int
    sha256: str
    channel_sum: tuple[int, int, int]
    channel_square_sum: tuple[int, int, int]
    pixel_count: int


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(row: dict[str, str], key: str, cast):
    value = row.get(key)
    if value is None or not str(value).strip():
        raise ValueError(f"FileList.csv row has no {key}")
    return cast(float(value))


def interpret_publisher_geometry(row: dict[str, str]) -> tuple[int, int, int]:
    """Return decoded height, width, and frames from the published metadata.

    EchoNet-Synthetic-v1 Dynamic's published ``FileList.csv`` contains the
    constant tuple ``FrameHeight=192, FrameWidth=112, NumberOfFrames=8`` even
    though every AVI decodes as 192 frames of 112x112 pixels.  Preserve a
    narrow compatibility rule for that exact upstream tuple and reject every
    other unexpected layout through the caller's normal geometry checks.
    """
    raw_height = _number(row, "FrameHeight", int)
    raw_width = _number(row, "FrameWidth", int)
    raw_frames = _number(row, "NumberOfFrames", int)
    if (raw_height, raw_width, raw_frames) == (192, 112, 8):
        return 112, 112, 192
    return raw_height, raw_width, raw_frames


def load_candidates(source_root: Path) -> list[Candidate]:
    filelist = source_root / SOURCE_FILELIST
    if not filelist.is_file():
        raise FileNotFoundError(filelist)
    with filelist.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "FileName",
        "EF",
        "FrameHeight",
        "FrameWidth",
        "FPS",
        "NumberOfFrames",
        "Split",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError("FileList.csv does not have the EchoNet-Synthetic columns")
    normalized: list[tuple[str, float, str, int, int, float, int]] = []
    for row in rows:
        name = row["FileName"].strip()
        if not Path(name).suffix:
            name += ".avi"
        if Path(name).name != name or name.startswith("."):
            raise ValueError(f"unsafe source file name: {name!r}")
        ef = float(row["EF"])
        if not np.isfinite(ef) or not 0.0 <= ef <= 100.0:
            raise ValueError(f"invalid EF for {name}: {ef}")
        split = row["Split"].strip().upper()
        if split not in {"TRAIN", "VAL", "TEST"}:
            raise ValueError(f"invalid split for {name}: {split!r}")
        frame_height, frame_width, declared_frames = interpret_publisher_geometry(row)
        normalized.append(
            (
                name,
                ef,
                split,
                frame_height,
                frame_width,
                _number(row, "FPS", float),
                declared_frames,
            )
        )
    normalized.sort(key=lambda item: item[0])
    names = [item[0] for item in normalized]
    if len(names) != len(set(names)):
        raise ValueError("FileList.csv contains duplicate FileName values")
    if len(normalized) != SOURCE_EXPECTED_UNITS:
        raise ValueError(
            f"expected {SOURCE_EXPECTED_UNITS} FileList rows, found {len(normalized)}"
        )
    candidates = [Candidate(index, *item) for index, item in enumerate(normalized)]
    video_names = {
        path.name
        for path in (source_root / SOURCE_VIDEO_DIRECTORY).iterdir()
        if path.is_file()
    }
    expected_names = set(names)
    if video_names != expected_names:
        missing = sorted(expected_names - video_names)[:3]
        extra = sorted(video_names - expected_names)[:3]
        raise ValueError(f"source video inventory mismatch: missing={missing}, extra={extra}")
    for candidate in candidates:
        if (
            candidate.frame_width != SOURCE_WIDTH
            or candidate.frame_height != SOURCE_HEIGHT
            or candidate.declared_frames != SOURCE_EXPECTED_FRAMES
        ):
            raise ValueError(
                f"unexpected declared geometry for {candidate.file_name}: "
                f"{candidate.frame_width}x{candidate.frame_height}, "
                f"{candidate.declared_frames} frames"
            )
    return candidates


def read_video(path: Path) -> tuple[np.ndarray, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open source video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
                raise ValueError(f"invalid decoded frame in {path}")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"source video has no frames: {path}")
    return np.ascontiguousarray(np.stack(frames), dtype=np.uint8), fps


def probe_video(path: Path) -> VideoProbe:
    frames, fps = read_video(path)
    if frames.shape != (
        SOURCE_EXPECTED_FRAMES,
        SOURCE_HEIGHT,
        SOURCE_WIDTH,
        3,
    ):
        raise ValueError(f"unexpected decoded shape for {path}: {frames.shape}")
    pixels = frames.astype(np.uint64)
    channel_sum = tuple(int(value) for value in pixels.sum(axis=(0, 1, 2)))
    channel_square_sum = tuple(
        int(value) for value in np.square(pixels, dtype=np.uint64).sum(axis=(0, 1, 2))
    )
    return VideoProbe(
        width=int(frames.shape[2]),
        height=int(frames.shape[1]),
        fps=fps,
        num_frames=int(frames.shape[0]),
        bytes=path.stat().st_size,
        sha256=sha256_file(path),
        channel_sum=channel_sum,
        channel_square_sum=channel_square_sum,
        pixel_count=int(np.prod(frames.shape[:3])),
    )


def candidate_record(candidate: Candidate) -> dict[str, object]:
    return asdict(candidate) | {"sample_id": candidate.sample_id}


def feasibility_failure_category(error: str) -> str:
    prefixes = {
        "segmentation confidence too low": "segmentation-confidence-too-low",
        "LV mask area outside safe range": "lv-mask-area-outside-safe-range",
        "LV mask temporal range too small": "lv-mask-temporal-range-too-small",
        "insufficient cardiac extrema": "insufficient-cardiac-extrema",
        "normalized LV volume proxy is degenerate": "normalized-volume-degenerate",
    }
    for prefix, category in prefixes.items():
        if error.startswith(prefix):
            return category
    return "other-frozen-qc-failure"


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None = None,
    ordinals: Iterable[int] | None = None,
) -> list[Candidate]:
    if num_samples is not None and ordinals is not None:
        raise ValueError("choose either num_samples or ordinals")
    if num_samples is not None:
        if num_samples <= 0 or num_samples > len(candidates):
            raise ValueError("num_samples is outside the accepted generation census")
        return candidates[:num_samples]
    if ordinals is None:
        return candidates
    indexes = list(ordinals)
    if indexes != sorted(set(indexes)):
        raise ValueError("ordinals must be unique and ascending")
    by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
    if not indexes or any(index not in by_ordinal for index in indexes):
        raise ValueError("ordinal is outside the accepted generation census")
    return [by_ordinal[index] for index in indexes]


def load_feasibility_census(
    path: Path,
    *,
    source_census_sha256: str,
    segmentation_model_sha256: str,
    candidates: list[Candidate],
) -> dict[str, object]:
    """Load and validate the complete model/QC acceptance census.

    The decoded source census remains the immutable 10,030-video inventory.
    This second, fail-closed census records every source ordinal rejected by
    the frozen annotation model and cycle QC.  Accepted Full is the exact set
    difference; source ordinals and canonical sample IDs are never renumbered.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("feasibility census must be one JSON object")
    unsigned = dict(value)
    claimed = unsigned.pop("feasibility_census_sha256", None)
    rejected = value.get("rejected")
    if (
        value.get("schema_version")
        != "task616-generation-feasibility-census/1"
        or value.get("status") != "PASS"
        or value.get("resolution") != "exclude-all-failed-from-accepted-full"
        or value.get("source_census_sha256") != source_census_sha256
        or value.get("segmentation_model_sha256") != segmentation_model_sha256
        or value.get("scanned_source_units") != len(candidates)
        or not isinstance(rejected, list)
        or value.get("rejected_units") != len(rejected)
        or value.get("accepted_full_units") != len(candidates) - len(rejected)
        or claimed != canonical_json_sha256(unsigned)
    ):
        raise ValueError("generation feasibility census identity differs")
    by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
    rejected_ordinals: list[int] = []
    for record in rejected:
        if not isinstance(record, dict):
            raise TypeError("feasibility rejection must be one JSON object")
        ordinal = record.get("ordinal")
        candidate = by_ordinal.get(ordinal)
        if candidate is None:
            raise ValueError("feasibility rejection has an unknown source ordinal")
        expected = {
            "sample_id": candidate.sample_id,
            "source_file": candidate.file_name,
            "split": candidate.split,
            "ef": candidate.ef,
        }
        if any(record.get(key) != expected_value for key, expected_value in expected.items()):
            raise ValueError("feasibility rejection differs from the source census")
        error = str(record.get("error") or "")
        if (
            record.get("status") != "FAIL"
            or not error
            or record.get("failure_category")
            != feasibility_failure_category(error)
        ):
            raise ValueError("feasibility rejection has no fail-closed QC reason")
        rejected_ordinals.append(ordinal)
    if rejected_ordinals != sorted(set(rejected_ordinals)):
        raise ValueError("feasibility rejected ordinals must be unique and ascending")
    source_split_counts = dict(sorted(Counter(item.split for item in candidates).items()))
    rejected_split_counts = dict(
        sorted(Counter(str(item["split"]) for item in rejected).items())
    )
    accepted_split_counts = {
        split: count - rejected_split_counts.get(split, 0)
        for split, count in source_split_counts.items()
    }
    failure_category_counts = dict(
        sorted(Counter(str(item["failure_category"]) for item in rejected).items())
    )
    if (
        value.get("source_split_counts") != source_split_counts
        or value.get("rejected_split_counts") != rejected_split_counts
        or value.get("accepted_split_counts") != accepted_split_counts
        or value.get("failure_category_counts") != failure_category_counts
    ):
        raise ValueError("feasibility census aggregate counts differ")
    audit = value.get("audit")
    if (
        not isinstance(audit, dict)
        or audit.get("evaluated_count") != len(candidates)
        or audit.get("passed_count") != value["accepted_full_units"]
        or audit.get("failed_count") != value["rejected_units"]
        or audit.get("readback") != "PASS"
        or not audit.get("version_id")
        or not str(audit.get("s3_uri") or "").startswith("s3://__OMNI_RV2V_BUCKET__/evidence/")
    ):
        raise ValueError("feasibility audit binding differs")
    return value


def accepted_candidates(
    candidates: list[Candidate], feasibility_census: dict[str, object]
) -> list[Candidate]:
    rejected = {int(record["ordinal"]) for record in feasibility_census["rejected"]}
    accepted = [candidate for candidate in candidates if candidate.ordinal not in rejected]
    if len(accepted) != feasibility_census["accepted_full_units"]:
        raise ValueError("accepted candidate count differs from feasibility census")
    return accepted
