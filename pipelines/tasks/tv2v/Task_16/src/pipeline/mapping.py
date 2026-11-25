"""Pure deterministic mapping helpers for the approved Gate A contract."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

from .config import MAX_ALIGNMENT_ERROR_US


class CandidateRejected(ValueError):
    """A stable, reason-coded candidate rejection."""

    def __init__(self, *reason_codes: str) -> None:
        self.reason_codes = tuple(dict.fromkeys(reason_codes))
        super().__init__(", ".join(self.reason_codes))


@dataclass(frozen=True)
class FrameMapping:
    target_raw_indices: tuple[int, ...]
    sparse_target_indices: tuple[int, ...]
    target_decoded_indices: tuple[int, ...]
    target_pts_us: tuple[int, ...]
    interval_first_decoded_index: int
    interval_last_decoded_index: int


def round_half_up(numerator: int, denominator: int) -> int:
    if numerator < 0 or denominator <= 0:
        raise ValueError(
            "round_half_up requires a nonnegative numerator and positive denominator"
        )
    return (2 * numerator + denominator) // (2 * denominator)


def signed_round_half_away_from_zero(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    sign = -1 if numerator < 0 else 1 if numerator > 0 else 0
    return sign * ((2 * abs(numerator) + denominator) // (2 * denominator))


def sparse_view_count(clip_id: str) -> int:
    digest = hashlib.sha256(f"Task_16:{clip_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest, "big") % 100
    if bucket < 25:
        return 2
    if bucket < 65:
        return 3
    if bucket < 85:
        return 4
    return 5


def video_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "m.youtube.com"} and parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    else:
        raise CandidateRejected("invalid_url")
    if not video_id or any(
        char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
        for char in video_id
    ):
        raise CandidateRejected("invalid_url")
    return video_id


def selected_indices(
    row_count: int, duration_us: int, n_sparse: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    reasons: list[str] = []
    if row_count < 20:
        reasons.append("rows_below_20")
    if duration_us < 2_000_000:
        reasons.append("duration_below_2000000us")
    if reasons:
        raise CandidateRejected(*reasons)
    target_count = min(row_count, round_half_up(10 * duration_us, 1_000_000))
    if target_count <= n_sparse:
        raise CandidateRejected("f_not_greater_than_n")
    target = tuple(
        round_half_up(k * (row_count - 1), target_count - 1)
        for k in range(target_count)
    )
    if any(right <= left for left, right in zip(target, target[1:])):
        raise CandidateRejected("target_index_collision")
    sparse = tuple(
        round_half_up(m * (target_count - 1), n_sparse - 1) for m in range(n_sparse)
    )
    if any(right <= left for left, right in zip(sparse, sparse[1:])):
        raise CandidateRejected("sparse_index_collision")
    return target, sparse


def nearest_frame_index(timestamp_us: int, decoded_pts_us: tuple[int, ...]) -> int:
    # The tuple comparison implements distance, earlier PTS, then lower presentation index.
    return min(
        range(len(decoded_pts_us)),
        key=lambda index: (
            abs(decoded_pts_us[index] - timestamp_us),
            decoded_pts_us[index],
            index,
        ),
    )


def map_frames(
    raw_timestamps_us: tuple[int, ...],
    decoded_pts_us: tuple[int, ...],
    n_sparse: int,
) -> FrameMapping:
    if not decoded_pts_us:
        raise CandidateRejected("decode_failed")
    if any(right <= left for left, right in zip(decoded_pts_us, decoded_pts_us[1:])):
        raise CandidateRejected("non_increasing_frame_pts")
    target_raw, sparse_target = selected_indices(
        len(raw_timestamps_us), raw_timestamps_us[-1] - raw_timestamps_us[0], n_sparse
    )
    interval_first = nearest_frame_index(raw_timestamps_us[0], decoded_pts_us)
    interval_last = nearest_frame_index(raw_timestamps_us[-1], decoded_pts_us)
    if (
        raw_timestamps_us[0] < decoded_pts_us[0]
        or raw_timestamps_us[-1] > decoded_pts_us[-1]
    ):
        raise CandidateRejected("timestamp_out_of_decoded_range")
    mapped = tuple(
        nearest_frame_index(raw_timestamps_us[index], decoded_pts_us)
        for index in target_raw
    )
    errors = tuple(
        abs(decoded_pts_us[decoded_index] - raw_timestamps_us[raw_index])
        for raw_index, decoded_index in zip(target_raw, mapped)
    )
    if any(error > MAX_ALIGNMENT_ERROR_US for error in errors):
        raise CandidateRejected("timestamp_alignment_over_50000us")
    if any(right <= left for left, right in zip(mapped, mapped[1:])):
        raise CandidateRejected("target_frame_collision")
    return FrameMapping(
        target_raw_indices=target_raw,
        sparse_target_indices=sparse_target,
        target_decoded_indices=mapped,
        target_pts_us=tuple(decoded_pts_us[index] for index in mapped),
        interval_first_decoded_index=interval_first,
        interval_last_decoded_index=interval_last,
    )
