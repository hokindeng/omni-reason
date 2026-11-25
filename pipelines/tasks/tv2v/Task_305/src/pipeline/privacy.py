"""Deterministic technical privacy screening for selected TartanAir frames."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCREEN_SCHEMA = "task305-tartanair-privacy-technical-screen/1"
DETECTOR_SCHEMA = "task305-tartanair-privacy-detector/1"
CASCADE_FILES = (
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_profileface.xml",
    "haarcascade_russian_plate_number.xml",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PrivacyTechnicalScanner:
    """Exhaustively flag face- and plate-like regions without making a PASS decision."""

    def __init__(self) -> None:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        root = Path(cv2.data.haarcascades)
        self._paths = {name: root / name for name in CASCADE_FILES}
        if any(not path.is_file() for path in self._paths.values()):
            raise RuntimeError("OpenCV privacy cascade file is absent")
        self._frontal = cv2.CascadeClassifier(str(self._paths[CASCADE_FILES[0]]))
        self._profile = cv2.CascadeClassifier(str(self._paths[CASCADE_FILES[1]]))
        self._plate = cv2.CascadeClassifier(str(self._paths[CASCADE_FILES[2]]))
        if any(
            detector.empty()
            for detector in (self._frontal, self._profile, self._plate)
        ):
            raise RuntimeError("OpenCV privacy cascade could not be loaded")

    def detector_record(self) -> dict[str, Any]:
        return {
            "schema_version": DETECTOR_SCHEMA,
            "opencv_version": cv2.__version__,
            "cascade_sha256": {
                name: _sha256(path) for name, path in self._paths.items()
            },
            "policy": {
                "frames": "all 60 selected frames",
                "frontal_face": {
                    "scale_factor": 1.1,
                    "min_neighbors": 6,
                    "min_size": [24, 24],
                },
                "profile_face": {
                    "scale_factor": 1.1,
                    "min_neighbors": 6,
                    "min_size": [24, 24],
                    "horizontal_flip": True,
                },
                "license_plate": {
                    "scale_factor": 1.1,
                    "min_neighbors": 5,
                    "min_size": [30, 10],
                },
            },
            "interpretation": (
                "Candidate detections are escalated into risk-stratified human review; "
                "zero detections are not treated as a privacy waiver."
            ),
        }

    def screen_frame(self, payload: bytes) -> tuple[int, int]:
        encoded = np.frombuffer(payload, dtype=np.uint8)
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.ndim != 2:
            raise ValueError("privacy scanner could not decode selected PNG")
        equalized = cv2.equalizeHist(gray)
        frontal = self._frontal.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(24, 24),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        profile = self._profile.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(24, 24),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        flipped_profile = self._profile.detectMultiScale(
            cv2.flip(equalized, 1),
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(24, 24),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        plates = self._plate.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 10),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return len(frontal) + len(profile) + len(flipped_profile), len(plates)


def screen_record(
    frame_results: list[tuple[str, int, int]],
) -> dict[str, Any]:
    if len(frame_results) != 60:
        raise ValueError("privacy technical screen requires exactly 60 selected frames")
    paths = [path for path, _, _ in frame_results]
    if len(set(paths)) != len(paths):
        raise ValueError("privacy technical screen frame paths must be unique")
    return {
        "schema_version": SCREEN_SCHEMA,
        "frames_screened": len(frame_results),
        "face_candidate_box_count": sum(faces for _, faces, _ in frame_results),
        "plate_candidate_box_count": sum(plates for _, _, plates in frame_results),
        "face_candidate_frame_paths": [
            path for path, faces, _ in frame_results if faces
        ],
        "plate_candidate_frame_paths": [
            path for path, _, plates in frame_results if plates
        ],
        "status": "screen-complete",
    }
