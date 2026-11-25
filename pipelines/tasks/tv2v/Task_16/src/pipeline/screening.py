"""Fail-closed whole-interval quality, privacy, and human-review screening."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import EXCLUSION_CODES, PrivacyThresholds, QualityThresholds
from .mapping import CandidateRejected
from .source import SourceCandidate

SCREENING_SCHEMA = "task16-screening/1"
SENSITIVE_CONTENT_ENFORCED = "enforced"
SENSITIVE_CONTENT_IGNORED = "ignored_by_leader_override"
SENSITIVE_CONTENT_POLICIES = frozenset(
    {SENSITIVE_CONTENT_ENFORCED, SENSITIVE_CONTENT_IGNORED}
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ScreeningResult:
    reason_codes: tuple[str, ...]
    detector_binding: dict[str, Any]


class IntervalScreener:
    """Conservative detectors plus an exhaustive human ledger for residual privacy classes."""

    def __init__(
        self,
        quality: QualityThresholds = QualityThresholds(),
        privacy: PrivacyThresholds = PrivacyThresholds(),
        *,
        sensitive_content_policy: str = SENSITIVE_CONTENT_ENFORCED,
    ) -> None:
        if sensitive_content_policy not in SENSITIVE_CONTENT_POLICIES:
            raise ValueError(
                f"unsupported sensitive-content policy: {sensitive_content_policy}"
            )
        self.quality = quality
        self.privacy = privacy
        self.sensitive_content_policy = sensitive_content_policy
        self._face_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        self._plate_path = (
            Path(cv2.data.haarcascades) / "haarcascade_russian_plate_number.xml"
        )
        self._face = None
        self._plate = None
        self._hog = None
        self._ocr = None

    @property
    def sensitive_content_ignored(self) -> bool:
        return self.sensitive_content_policy == SENSITIVE_CONTENT_IGNORED

    def _privacy_detectors(self):
        if self._face is None or self._plate is None or self._hog is None:
            self._face = cv2.CascadeClassifier(str(self._face_path))
            self._plate = cv2.CascadeClassifier(str(self._plate_path))
            if self._face.empty() or self._plate.empty():
                raise RuntimeError(
                    "required OpenCV privacy cascade could not be loaded"
                )
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        return self._hog, self._face, self._plate

    def _ocr_reader(self):
        if self._ocr is None:
            try:
                import easyocr
            except ImportError as exc:
                raise RuntimeError("easyocr is required for privacy screening") from exc
            self._ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._ocr

    def detector_binding(self) -> dict[str, Any]:
        if self.sensitive_content_ignored:
            return {
                "opencv_version": cv2.__version__,
                "quality": {
                    "name": "task16-opencv-quality",
                    "version": "1.0.0",
                    **asdict(self.quality),
                },
                "sensitive_content": {
                    "policy": self.sensitive_content_policy,
                    "human_screening_performed": False,
                },
            }
        self._privacy_detectors()
        reader = self._ocr_reader()
        model_directory = Path(reader.model_storage_directory)
        easyocr_weights = {
            path.name: _file_sha256(path)
            for path in sorted(model_directory.glob("*"))
            if path.is_file()
        }
        hog_weights_sha256 = hashlib.sha256(
            np.asarray(
                cv2.HOGDescriptor_getDefaultPeopleDetector(), dtype=np.float32
            ).tobytes()
        ).hexdigest()
        return {
            "opencv_version": cv2.__version__,
            "quality": {
                "name": "task16-opencv-quality",
                "version": "1.0.0",
                **asdict(self.quality),
            },
            "person": {
                "name": "opencv-default-people-hog-svm",
                "weights_sha256": hog_weights_sha256,
                "hit_threshold": self.privacy.person_hog_hit_threshold,
            },
            "face": {
                "name": self._face_path.name,
                "weights_sha256": _file_sha256(self._face_path),
                "scale_factor": self.privacy.face_scale_factor,
                "min_neighbors": self.privacy.face_min_neighbors,
            },
            "plate": {
                "name": self._plate_path.name,
                "weights_sha256": _file_sha256(self._plate_path),
                "scale_factor": self.privacy.plate_scale_factor,
                "min_neighbors": self.privacy.plate_min_neighbors,
            },
            "text": {
                "name": "easyocr-en",
                "version": importlib.metadata.version("easyocr"),
                "weights_sha256": easyocr_weights,
                "confidence_min": self.privacy.ocr_confidence_min,
            },
            "residual_privacy": {
                "method": "exhaustive-human-frame-review",
                "classes": [
                    "person_or_face",
                    "license_plate",
                    "address_or_house_number",
                    "private_text_or_screen",
                    "intimate_personal_material",
                    "other_direct_identifier",
                ],
            },
        }

    def screen(self, frame_paths: list[Path]) -> ScreeningResult:
        if not frame_paths:
            raise CandidateRejected("decode_failed")
        reasons: set[str] = set()
        previous_gray: np.ndarray | None = None
        previous_hist: np.ndarray | None = None
        frozen_pairs = 0
        for path in frame_paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                reasons.add("decode_failed")
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if (
                float(gray.mean()) <= self.quality.blank_luma_mean_max
                and float(gray.std()) <= self.quality.blank_luma_std_max
            ):
                reasons.add("blank_frame")
            histogram = cv2.calcHist([gray], [0], None, [64], [0, 256])
            cv2.normalize(histogram, histogram)
            if previous_hist is not None:
                correlation = float(
                    cv2.compareHist(previous_hist, histogram, cv2.HISTCMP_CORREL)
                )
                if correlation <= self.quality.hard_cut_histogram_correlation_max:
                    reasons.add("hard_cut")
            if previous_gray is not None:
                mean_abs_diff = float(cv2.absdiff(previous_gray, gray).mean())
                if mean_abs_diff <= self.quality.frozen_mean_abs_diff_max:
                    frozen_pairs += 1
            previous_gray = gray
            previous_hist = histogram
            if not self.sensitive_content_ignored:
                hog, face_detector, plate_detector = self._privacy_detectors()
                people, _ = hog.detectMultiScale(
                    frame,
                    hitThreshold=self.privacy.person_hog_hit_threshold,
                    winStride=(8, 8),
                )
                faces = face_detector.detectMultiScale(
                    gray,
                    scaleFactor=self.privacy.face_scale_factor,
                    minNeighbors=self.privacy.face_min_neighbors,
                )
                plates = plate_detector.detectMultiScale(
                    gray,
                    scaleFactor=self.privacy.plate_scale_factor,
                    minNeighbors=self.privacy.plate_min_neighbors,
                )
                if len(people) or len(faces):
                    reasons.add("person_or_face")
                if len(plates):
                    reasons.add("license_plate")
                ocr_results = self._ocr_reader().readtext(
                    frame, detail=1, paragraph=False
                )
                if any(
                    float(result[2]) >= self.privacy.ocr_confidence_min
                    for result in ocr_results
                ):
                    # Fail closed: any reliably detected text can be an address,
                    # house number, or private screen.
                    reasons.update(
                        {"address_or_house_number", "private_text_or_screen"}
                    )
        pair_count = max(0, len(frame_paths) - 1)
        if pair_count and frozen_pairs / pair_count >= self.quality.frozen_fraction_min:
            reasons.add("frozen_interval")
        return ScreeningResult(tuple(sorted(reasons)), self.detector_binding())


def load_human_screening(
    ledger_path: Path,
    candidate: SourceCandidate,
    *,
    first_index: int,
    last_index: int,
) -> dict[str, Any]:
    """Require a PASS record proving every frame in this exact interval was inspected."""
    try:
        payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid human screening ledger: {ledger_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"human screening ledger must use {SCREENING_SCHEMA}")
    records = payload.get("records")
    if payload.get("schema") != SCREENING_SCHEMA or not isinstance(records, list):
        raise ValueError(f"human screening ledger must use {SCREENING_SCHEMA}")
    matches = [
        record
        for record in records
        if record.get("clip_id") == candidate.clip_id
        and record.get("video_id") == candidate.video_id
    ]
    if len(matches) != 1:
        raise CandidateRejected("other_direct_identifier")
    record = matches[0]
    expected_count = last_index - first_index + 1
    if (
        record.get("interval_first_decoded_index") != first_index
        or record.get("interval_last_decoded_index") != last_index
        or record.get("reviewed_frame_count") != expected_count
        or not record.get("reviewer")
    ):
        raise CandidateRejected("other_direct_identifier")
    reason_codes = record.get("reason_codes", [])
    if not isinstance(reason_codes, list) or any(
        code not in EXCLUSION_CODES for code in reason_codes
    ):
        raise ValueError("human screening ledger contains an unknown reason code")
    if record.get("decision") != "PASS" or reason_codes:
        raise CandidateRejected(*(reason_codes or ["other_direct_identifier"]))
    return record


def write_human_screening_template(
    path: Path,
    candidate: SourceCandidate,
    *,
    first_index: int,
    last_index: int,
) -> None:
    record = {
        "clip_id": candidate.clip_id,
        "video_id": candidate.video_id,
        "interval_first_decoded_index": first_index,
        "interval_last_decoded_index": last_index,
        "reviewed_frame_count": last_index - first_index + 1,
        "reviewer": "",
        "decision": "PENDING",
        "reason_codes": [],
    }
    path.write_text(
        json.dumps({"schema": SCREENING_SCHEMA, "records": [record]}, indent=2) + "\n",
        encoding="utf-8",
    )
