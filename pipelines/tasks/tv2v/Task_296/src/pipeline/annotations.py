"""Read pinned AIST++ keypoints2d members without extracting the archive."""

from __future__ import annotations

import pickle
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sources import Candidate


class AnnotationStore:
    def __init__(self, archive_path: Path):
        self.archive_path = Path(archive_path)
        self._archive = zipfile.ZipFile(self.archive_path)

    def __enter__(self) -> "AnnotationStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        self._load_member.cache_clear()
        self._archive.close()

    @lru_cache(maxsize=2)
    def _load_member(self, member: str) -> np.ndarray:
        try:
            body = self._archive.read(member)
        except KeyError as error:
            raise ValueError(f"annotation member is absent: {member}") from error
        payload = pickle.loads(body)
        if not isinstance(payload, dict) or "keypoints2d" not in payload:
            raise ValueError(f"annotation member has the wrong structure: {member}")
        keypoints = np.asarray(payload["keypoints2d"])
        timestamps = np.asarray(payload.get("timestamps"))
        if keypoints.ndim != 4 or keypoints.shape[0] != 9 or keypoints.shape[2:] != (17, 3):
            raise ValueError(f"annotation member has the wrong keypoints2d shape: {member}")
        if timestamps.shape != (keypoints.shape[1],):
            raise ValueError(f"annotation member has the wrong timestamp axis: {member}")
        if not np.issubdtype(keypoints.dtype, np.floating):
            raise ValueError(f"annotation keypoints are not floating point: {member}")
        return keypoints

    def window(self, candidate: Candidate) -> np.ndarray:
        keypoints = self._load_member(candidate.annotation_member)
        if keypoints.shape[1] != candidate.annotation_frames:
            raise ValueError("annotation frame count disagrees with the pinned pairing audit")
        start = candidate.window_start_frame
        end = candidate.window_end_frame_exclusive
        if end > candidate.common_frames or end > keypoints.shape[1]:
            raise ValueError("candidate window exceeds the shared video/annotation axis")
        result = keypoints[candidate.view_index, start:end]
        if result.shape != (candidate.window_frames, 17, 3):
            raise ValueError("candidate annotation window is incomplete")
        return result
