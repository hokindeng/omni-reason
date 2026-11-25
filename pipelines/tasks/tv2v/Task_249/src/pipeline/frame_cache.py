"""Build the deterministic four-second STA observation cache from canonical clips."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import os
from pathlib import Path
import tempfile
from typing import Iterable

import av
import cv2
import numpy as np

from .config import FRAME_CACHE_PNG_COMPRESSION, OUTPUT_HEIGHT, PRESENTATION_FPS
from .models import Candidate


def scaled_width(source_width: int, source_height: int) -> int:
    width = max(2, int(round(source_width * OUTPUT_HEIGHT / source_height)))
    return width if width % 2 == 0 else width + 1


def cache_frame_path(frame_cache: Path, clip_uid: str, frame_number: int) -> Path:
    return frame_cache / clip_uid / f"{frame_number:010d}.png"


def _validate_cached(path: Path, width: int) -> None:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if (
        frame is None
        or frame.dtype != np.uint8
        or frame.shape != (OUTPUT_HEIGHT, width, 3)
    ):
        raise ValueError(f"invalid cached observation frame: {path}")


def _atomic_write_png(path: Path, frame: np.ndarray) -> None:
    encoded_ok, encoded = cv2.imencode(
        ".png",
        frame,
        [
            cv2.IMWRITE_PNG_COMPRESSION,
            FRAME_CACHE_PNG_COMPRESSION,
        ],
    )
    if not encoded_ok:
        raise RuntimeError(f"failed to encode cache PNG: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(memoryview(encoded).cast("B"))
            output.flush()
            os.fsync(output.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite cache frame: {path}")
        os.rename(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_frame_cache(
    candidates: Iterable[Candidate],
    *,
    clip_root: str | Path,
    frame_cache: str | Path,
) -> dict[str, int]:
    """Decode each needed canonical clip once and cache exact observation frames."""
    clips = Path(clip_root)
    cache = Path(frame_cache)
    needed: dict[str, set[int]] = defaultdict(set)
    geometry: dict[str, tuple[int, int]] = {}
    for candidate in candidates:
        previous = geometry.setdefault(
            candidate.clip_uid,
            (candidate.frame_width, candidate.frame_height),
        )
        if previous != (candidate.frame_width, candidate.frame_height):
            raise ValueError(
                f"annotation geometry changes within clip {candidate.clip_uid}"
            )
        needed[candidate.clip_uid].update(
            range(candidate.observation_start_clip_frame, candidate.clip_frame + 1)
        )

    written = 0
    skipped = 0
    decoded = 0
    for clip_uid in sorted(needed):
        source = clips / f"{clip_uid}.mp4"
        if not source.is_file():
            raise FileNotFoundError(f"missing canonical clip: {source}")
        source_width, source_height = geometry[clip_uid]
        width = scaled_width(source_width, source_height)
        pending: set[int] = set()
        for frame_number in sorted(needed[clip_uid]):
            path = cache_frame_path(cache, clip_uid, frame_number)
            if path.is_file():
                _validate_cached(path, width)
                skipped += 1
            else:
                pending.add(frame_number)
        if not pending:
            continue

        maximum = max(pending)
        observed_geometry: tuple[int, int] | None = None
        with av.open(str(source), mode="r") as container:
            if len(container.streams.video) != 1:
                raise ValueError(f"canonical clip must have one video stream: {source}")
            stream = container.streams.video[0]
            if stream.average_rate is None or Fraction(stream.average_rate) != Fraction(
                PRESENTATION_FPS, 1
            ):
                raise ValueError(f"canonical clip is not 30 FPS: {source}")
            for index, video_frame in enumerate(container.decode(video=0)):
                if index > maximum:
                    break
                decoded += 1
                if index not in pending:
                    continue
                frame = np.ascontiguousarray(video_frame.to_ndarray(format="bgr24"))
                observed_geometry = observed_geometry or (
                    frame.shape[1],
                    frame.shape[0],
                )
                if observed_geometry != (source_width, source_height):
                    raise ValueError(
                        f"clip geometry differs from STA annotation: {clip_uid}: "
                        f"{observed_geometry} != {(source_width, source_height)}"
                    )
                resized = cv2.resize(
                    frame,
                    (width, OUTPUT_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                target = cache_frame_path(cache, clip_uid, index)
                _atomic_write_png(target, resized)
                _validate_cached(target, width)
                pending.remove(index)
                written += 1
                if not pending:
                    break
        if pending:
            preview = ", ".join(str(item) for item in sorted(pending)[:5])
            raise ValueError(
                f"canonical clip ended before {len(pending)} needed frames: {clip_uid}: {preview}"
            )
    return {
        "clip_count": len(needed),
        "required_frame_count": sum(len(items) for items in needed.values()),
        "written_frame_count": written,
        "skipped_frame_count": skipped,
        "decoded_source_frame_count": decoded,
    }
