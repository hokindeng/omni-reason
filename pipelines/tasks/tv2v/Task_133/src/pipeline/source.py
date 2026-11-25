from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .config import (
    DHF1K_DATASET,
    DHF1K_VIDEO_URI,
    EXPECTED_DHF1K_CANDIDATES,
    EXPECTED_HOLLYWOOD2_CANDIDATES,
    EXPECTED_TOTAL_CANDIDATES,
    HOLLYWOOD2_DATASET,
    HOLLYWOOD2_VIDEO_URI,
    OUTPUT_FRAMES,
    WINDOW_STRIDE,
)

HOLLYWOOD2_ZIP_BYTES = {
    "subject0.zip": 135_084_735,
    "subject1.zip": 143_488_810,
    "subject2.zip": 146_358_265,
    "subject3.zip": 134_646_771,
    "subject4.zip": 127_502_009,
}
HOLLYWOOD2_ZIP_SHA256 = {
    "subject0.zip": (
        "85c83c44ade352c610cd8473b520623e7de228d3f2817996107c2bf2496866e1"
    ),
    "subject1.zip": (
        "672c1002970b1fe3fee01c4203a21b2b8988d1ad066a10e26bd5a4cb40744e5d"
    ),
    "subject2.zip": (
        "e7704d5a89c25dc2b73b86b86775893c8f2442d02dc8bcfd9f01efec41f6153f"
    ),
    "subject3.zip": (
        "94cd8280c3c8dfd09825f888ceeba0d48841a33ce4e5ed92b390cfc6fbab915e"
    ),
    "subject4.zip": (
        "f3b5ff02194ad5b6ecff09fd592a566fe6ba3d243c1aa33fdd098931a8b69776"
    ),
}
HOLLYWOOD2_README_BYTES = 2_807
HOLLYWOOD2_README_SHA256 = (
    "4ba25be623f9dab1675db389d49fc95bca8fe1c79ae984b40799e88c88d96831"
)
DHF1K_INVENTORY_SHA256 = (
    "2a83101e6b3cd3c94ffe1e12f884cc246a3d5839752827c1e6f7f95ba6a82be6"
)
HOLLYWOOD2_AVI_INVENTORY_SHA256 = (
    "4e2e3b79e8ea7213222f07657ab1181dadd8c00705940357a43d1bf17319c3c5"
)
HOLLYWOOD2_PTS_AUDIT_SHA256 = (
    "cd75ed3ea063fd945f8f28209f696e78236e5d965b46f709ef3f9d399ccc7f06"
)
HOLLYWOOD2_SOURCE_ARCHIVE = {
    "filename": "Hollywood2-actions.tar.gz",
    "bytes": 16_257_179_185,
    "sha256": (
        "6fb4abb8b3d4f38e2481607ae24fbf4628126274ccd36832ed90ef579555c64d"
    ),
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _embedded_digest(
    value: dict,
    field: str,
) -> str:
    payload = dict(value)
    observed = str(payload.pop(field))
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != observed:
        raise ValueError(f"inventory embedded {field} differs")
    return observed


@dataclass(frozen=True)
class Candidate:
    index: int
    dataset: str
    split: str
    source_id: str
    video_path: Path
    window_start: int
    native_frame_indices: tuple[int, ...]
    native_time_base: Fraction
    native_frame_count: int
    expected_video_bytes: int
    expected_width: int
    expected_height: int
    fixation_root: Path | None = None
    gaze_root: Path | None = None
    available_archive_ids: tuple[str, ...] = ()

    @property
    def sample_id(self) -> str:
        from .config import TASK_ID, TASK_NAME

        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_window_id(self) -> str:
        return f"{self.source_id}/window-{self.window_start:06d}"

    @property
    def source_uri(self) -> str:
        if self.dataset == DHF1K_DATASET:
            return f"{DHF1K_VIDEO_URI}#video/{self.source_id}.AVI"
        return (
            f"{HOLLYWOOD2_VIDEO_URI}"
            f"#Hollywood2/AVIClips/{self.source_id}.avi"
        )

    @property
    def selected_pts(self) -> tuple[Fraction, ...]:
        return tuple(
            index * self.native_time_base
            for index in self.native_frame_indices
        )

    def frame_cell_bounds(
        self,
        native_frame_index: int,
    ) -> tuple[Fraction, Fraction]:
        pts = native_frame_index * self.native_time_base
        left = (
            Fraction(0)
            if native_frame_index == 0
            else pts - self.native_time_base / 2
        )
        right = (
            pts + self.native_time_base
            if native_frame_index == self.native_frame_count - 1
            else pts + self.native_time_base / 2
        )
        return left, right


def _windows(frame_count_10hz: int) -> int:
    return (
        0
        if frame_count_10hz < OUTPUT_FRAMES
        else 1 + (frame_count_10hz - OUTPUT_FRAMES) // WINDOW_STRIDE
    )


def discover_dhf1k(root: Path, inventory_path: Path) -> list[Candidate]:
    video_root = root / "video"
    annotation_root = root / "annotation"
    if not video_root.is_dir() or not annotation_root.is_dir():
        raise ValueError(
            "DHF1K root must contain video/ and annotation/ directories"
        )
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if (
        _embedded_digest(inventory, "inventory_sha256")
        != DHF1K_INVENTORY_SHA256
    ):
        raise ValueError("DHF1K source inventory identity differs")
    if (
        inventory.get("schema_version")
        != "task133-dhf1k-source-inventory/1"
        or inventory.get("video_count") != 700
        or inventory.get("candidate_count") != EXPECTED_DHF1K_CANDIDATES
        or not isinstance(inventory.get("records"), list)
        or len(inventory["records"]) != 700
    ):
        raise ValueError("DHF1K source inventory does not satisfy Task 133")
    candidates: list[Candidate] = []
    for record in inventory["records"]:
        source_id = record["source_id"]
        number = int(source_id)
        video_path = video_root / f"{source_id}.AVI"
        fixation_root = annotation_root / f"{number:04d}" / "fixation"
        if not video_path.is_file() or not fixation_root.is_dir():
            raise ValueError(f"DHF1K source pair missing: {source_id}")
        native_frame_count = int(record["native_frame_count"])
        paired_10hz_frames = int(record["paired_10hz_frame_count"])
        if (
            paired_10hz_frames != math.ceil(native_frame_count / 3)
            or record["windows_60_stride_30"]
            != _windows(paired_10hz_frames)
            or record["width"] != 640
            or record["height"] != 360
        ):
            raise ValueError(f"DHF1K inventory record differs: {source_id}")
        split = record["split"]
        for window_start in range(
            0,
            max(0, paired_10hz_frames - OUTPUT_FRAMES + 1),
            WINDOW_STRIDE,
        ):
            selected = tuple(
                3 * (window_start + offset)
                for offset in range(OUTPUT_FRAMES)
            )
            if selected[-1] >= native_frame_count:
                raise ValueError(
                    f"DHF1K selected frame exceeds source: {source_id}"
                )
            candidates.append(
                Candidate(
                    index=len(candidates),
                    dataset=DHF1K_DATASET,
                    split=split,
                    source_id=source_id,
                    video_path=video_path,
                    window_start=window_start,
                    native_frame_indices=selected,
                    native_time_base=Fraction(1, 30),
                    native_frame_count=native_frame_count,
                    expected_video_bytes=int(record["video_bytes"]),
                    expected_width=640,
                    expected_height=360,
                    fixation_root=fixation_root,
                )
            )
    if len(candidates) != EXPECTED_DHF1K_CANDIDATES:
        raise ValueError(
            "DHF1K candidate count differs: "
            f"{len(candidates)} != {EXPECTED_DHF1K_CANDIDATES}"
        )
    return candidates


def _nearest_native_index(
    output_index: int,
    time_base: Fraction,
) -> int:
    exact = Fraction(output_index, 10) / time_base
    earlier = exact.numerator // exact.denominator
    remainder = exact - earlier
    return earlier if remainder <= Fraction(1, 2) else earlier + 1


def _gaze_member_index(gaze_root: Path) -> dict[str, tuple[str, ...]]:
    readme = gaze_root / "readme.txt"
    if (
        not readme.is_file()
        or readme.stat().st_size != HOLLYWOOD2_README_BYTES
        or _file_sha256(readme) != HOLLYWOOD2_README_SHA256
    ):
        raise ValueError("Hollywood2 embedded readme identity differs")
    by_source: dict[str, list[str]] = {}
    for subject_index in range(5):
        filename = f"subject{subject_index}.zip"
        archive_path = gaze_root / filename
        if not archive_path.is_file():
            raise ValueError(f"Hollywood2 gaze archive missing: {filename}")
        if archive_path.stat().st_size != HOLLYWOOD2_ZIP_BYTES[filename]:
            raise ValueError(f"Hollywood2 gaze archive size differs: {filename}")
        if _file_sha256(archive_path) != HOLLYWOOD2_ZIP_SHA256[filename]:
            raise ValueError(
                f"Hollywood2 gaze archive SHA-256 differs: {filename}"
            )
        archive_id = f"s{subject_index}"
        with zipfile.ZipFile(archive_path, "r") as archive:
            names = set(archive.namelist())
        prefix = f"{archive_id}_actionclip"
        coord_sources = {
            name.removeprefix(f"{archive_id}_").removesuffix(".coord")
            for name in names
            if name.startswith(prefix)
            and name.endswith(".coord")
            and "/" not in name
        }
        sacc_sources = {
            name.removeprefix(f"{archive_id}_").removesuffix(".sacc")
            for name in names
            if name.startswith(prefix)
            and name.endswith(".sacc")
            and "/" not in name
        }
        if coord_sources != sacc_sources:
            raise ValueError(
                f"Hollywood2 coord/sacc member sets differ: {archive_id}"
            )
        for source_id in coord_sources:
            by_source.setdefault(source_id, []).append(archive_id)
    return {
        source_id: tuple(sorted(archive_ids))
        for source_id, archive_ids in by_source.items()
    }


def discover_hollywood2(
    video_root: Path,
    gaze_root: Path,
    avi_inventory_path: Path,
    pts_audit_path: Path,
) -> list[Candidate]:
    audit = json.loads(pts_audit_path.read_text(encoding="utf-8"))
    if (
        _embedded_digest(audit, "audit_sha256")
        != HOLLYWOOD2_PTS_AUDIT_SHA256
    ):
        raise ValueError("Hollywood2 exact-PTS audit identity differs")
    if (
        audit.get("schema_version")
        != "task133-hollywood2-exact-pts-audit/1"
        or audit.get("result") != "PASS"
        or audit.get("counts", {}).get("all", {}).get("windows")
        != EXPECTED_HOLLYWOOD2_CANDIDATES
        or audit.get("frame_count_mismatch_count") != 0
        or audit.get("nonmonotonic_packet_pts_count") != 0
        or audit.get("noncontiguous_packet_pts_count") != 0
        or audit.get("insufficient_tail_coverage_count") != 0
        or audit.get("error_count") != 0
        or audit.get("source_archive") != HOLLYWOOD2_SOURCE_ARCHIVE
    ):
        raise ValueError("Hollywood2 exact-PTS audit does not satisfy Task 133")
    records = audit.get("records")
    if not isinstance(records, list) or len(records) != 1_707:
        raise ValueError("Hollywood2 exact-PTS audit record count differs")
    avi_inventory = json.loads(
        avi_inventory_path.read_text(encoding="utf-8")
    )
    if (
        _embedded_digest(avi_inventory, "inventory_sha256")
        != HOLLYWOOD2_AVI_INVENTORY_SHA256
        or avi_inventory.get("schema_version")
        != "task133-hollywood2-avi-header-inventory/1"
        or avi_inventory.get("video_count") != 1_707
        or avi_inventory.get("split_counts")
        != {"train": 823, "test": 884}
        or avi_inventory.get("source_archive") != HOLLYWOOD2_SOURCE_ARCHIVE
        or not isinstance(avi_inventory.get("records"), list)
        or len(avi_inventory["records"]) != 1_707
    ):
        raise ValueError(
            "Hollywood2 AVI header inventory does not satisfy Task 133"
        )
    avi_records = {
        record["source_id"]: record for record in avi_inventory["records"]
    }
    if len(avi_records) != 1_707:
        raise ValueError("Hollywood2 AVI inventory source IDs are not unique")
    gaze_members = _gaze_member_index(gaze_root)
    expected_source_ids = {record["source_id"] for record in records}
    if set(avi_records) != expected_source_ids:
        raise ValueError("Hollywood2 AVI/PTS source identities differ")
    if set(gaze_members) != expected_source_ids:
        raise ValueError("Hollywood2 gaze/archive source identities differ")
    split_order = {"train": 0, "test": 1}
    records.sort(
        key=lambda record: (
            split_order[record["split"]],
            record["source_id"].encode("utf-8"),
        )
    )
    candidates: list[Candidate] = []
    for record in records:
        source_id = record["source_id"]
        avi_record = avi_records[source_id]
        video_path = video_root / f"{source_id}.avi"
        if not video_path.is_file():
            raise ValueError(f"Hollywood2 source video missing: {source_id}")
        numerator, denominator = (
            int(item) for item in record["stream_time_base"].split("/")
        )
        time_base = Fraction(numerator, denominator)
        paired_frames = int(record["exact_paired_10hz_frame_count"])
        native_frame_count = int(record["packet_count"])
        provided = gaze_members[source_id]
        if (
            len(provided) != int(record["provided_gaze_record_count"])
            or avi_record["filename"] != f"{source_id}.avi"
            or avi_record["split"] != record["split"]
            or int(avi_record["width"]) != int(record["width"])
            or int(avi_record["height"]) != int(record["height"])
            or int(avi_record["total_frames"]) != native_frame_count
            or int(record["header_total_frames"]) != native_frame_count
        ):
            raise ValueError(
                f"Hollywood2 paired inventory record differs: {source_id}"
            )
        for window_start in range(
            0,
            max(0, paired_frames - OUTPUT_FRAMES + 1),
            WINDOW_STRIDE,
        ):
            selected = tuple(
                _nearest_native_index(window_start + offset, time_base)
                for offset in range(OUTPUT_FRAMES)
            )
            if (
                len(set(selected)) != OUTPUT_FRAMES
                or selected[-1] >= native_frame_count
            ):
                raise ValueError(
                    f"Hollywood2 native-frame selection invalid: {source_id}"
                )
            candidates.append(
                Candidate(
                    index=EXPECTED_DHF1K_CANDIDATES + len(candidates),
                    dataset=HOLLYWOOD2_DATASET,
                    split=record["split"],
                    source_id=source_id,
                    video_path=video_path,
                    window_start=window_start,
                    native_frame_indices=selected,
                    native_time_base=time_base,
                    native_frame_count=native_frame_count,
                    expected_video_bytes=int(avi_record["bytes"]),
                    expected_width=int(avi_record["width"]),
                    expected_height=int(avi_record["height"]),
                    gaze_root=gaze_root,
                    available_archive_ids=provided,
                )
            )
    if len(candidates) != EXPECTED_HOLLYWOOD2_CANDIDATES:
        raise ValueError(
            "Hollywood2 candidate count differs: "
            f"{len(candidates)} != {EXPECTED_HOLLYWOOD2_CANDIDATES}"
        )
    return candidates


def discover_candidates(
    *,
    dhf1k_root: Path | None,
    dhf1k_inventory: Path | None,
    hollywood2_video_root: Path | None,
    hollywood2_gaze_root: Path | None,
    hollywood2_avi_inventory: Path | None,
    hollywood2_pts_audit: Path | None,
    source_filter: str,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    if source_filter in {"all", "dhf1k"}:
        assert dhf1k_root is not None
        assert dhf1k_inventory is not None
        candidates.extend(discover_dhf1k(dhf1k_root, dhf1k_inventory))
    if source_filter in {"all", "hollywood2"}:
        assert hollywood2_video_root is not None
        assert hollywood2_gaze_root is not None
        assert hollywood2_avi_inventory is not None
        assert hollywood2_pts_audit is not None
        candidates.extend(
            discover_hollywood2(
                hollywood2_video_root,
                hollywood2_gaze_root,
                hollywood2_avi_inventory,
                hollywood2_pts_audit,
            )
        )
    if source_filter == "all" and len(candidates) != EXPECTED_TOTAL_CANDIDATES:
        raise ValueError("Task 133 total candidate count differs")
    return candidates
