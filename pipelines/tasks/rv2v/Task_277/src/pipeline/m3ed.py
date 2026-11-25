from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import fsspec
import h5py
import numpy as np
from aiohttp import ClientTimeout

from .adapters import RenderedWindow
from .config import (
    M3ED_ADAPTER_CONTRACT_SHA256,
    M3ED_ADAPTER_VERSION,
    M3ED_INVENTORY_SHA256,
    M3ED_RAW_PREFIX,
    M3ED_SOURCE_ID,
)
from .inventory import Candidate, canonical_json_digest, sha256_file

REQUIRED_H5_PATHS = (
    "/ovc/ts",
    "/ovc/ts_map_prophesee_left_t",
    "/ovc/rgb/data",
    "/ovc/rgb/calib",
    "/prophesee/left/t",
    "/prophesee/left/ms_map_idx",
    "/prophesee/left/x",
    "/prophesee/left/y",
    "/prophesee/left/p",
    "/prophesee/left/calib",
)


def _decode_scalar(dataset: Any) -> str:
    value = dataset[()]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8")
    return str(value)


def _calibration(group: Any) -> dict[str, Any]:
    value = {
        "camera_model": _decode_scalar(group["camera_model"]),
        "distortion_model": _decode_scalar(group["distortion_model"]),
        "intrinsics": np.asarray(group["intrinsics"][...], dtype=np.float64).tolist(),
        "distortion_coeffs": np.asarray(
            group["distortion_coeffs"][...], dtype=np.float64
        ).tolist(),
        "resolution": np.asarray(group["resolution"][...], dtype=np.int64).tolist(),
        "T_to_prophesee_left": np.asarray(
            group["T_to_prophesee_left"][...], dtype=np.float64
        ).tolist(),
    }
    value["identity_sha256"] = canonical_json_digest(value)
    return value


def _camera_matrix(intrinsics: list[float]) -> np.ndarray:
    fx, fy, cx, cy = intrinsics
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _undistort_maps(calibration: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    width, height = calibration["resolution"]
    matrix = _camera_matrix(calibration["intrinsics"])
    distortion = np.asarray(calibration["distortion_coeffs"], dtype=np.float64)
    model = calibration["distortion_model"].lower()
    if model in {"radtan", "plumb_bob"}:
        return cv2.initUndistortRectifyMap(
            matrix,
            distortion,
            np.eye(3),
            matrix,
            (int(width), int(height)),
            cv2.CV_32FC1,
        )
    if model in {"equidistant", "fisheye"}:
        return cv2.fisheye.initUndistortRectifyMap(
            matrix,
            distortion,
            np.eye(3),
            matrix,
            (int(width), int(height)),
            cv2.CV_32FC1,
        )
    raise ValueError(f"unsupported M3ED distortion model: {model}")


def _event_forward_map(
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = (int(value) for value in calibration["resolution"])
    x, y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    points = np.stack((x, y), axis=-1).reshape(-1, 1, 2)
    matrix = _camera_matrix(calibration["intrinsics"])
    distortion = np.asarray(calibration["distortion_coeffs"], dtype=np.float64)
    model = calibration["distortion_model"].lower()
    if model in {"radtan", "plumb_bob"}:
        projected = cv2.undistortPoints(points, matrix, distortion, P=matrix)
    elif model in {"equidistant", "fisheye"}:
        projected = cv2.fisheye.undistortPoints(points, matrix, distortion, P=matrix)
    else:
        raise ValueError(f"unsupported M3ED distortion model: {model}")
    projected = projected.reshape(height, width, 2)
    rx = np.rint(projected[..., 0]).astype(np.int32)
    ry = np.rint(projected[..., 1]).astype(np.int32)
    valid = (rx >= 0) & (rx < width) & (ry >= 0) & (ry < height)
    return rx, ry, valid


def _letterbox_rgb(
    image_rgb: np.ndarray, maps: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    undistorted = cv2.remap(
        image_rgb,
        maps[0],
        maps[1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    bgr = cv2.cvtColor(undistorted, cv2.COLOR_RGB2BGR)
    resized = cv2.resize(bgr, (640, 400), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(
        resized, 40, 40, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def _render_event_frame(
    x: np.ndarray,
    y: np.ndarray,
    polarity: np.ndarray,
    forward: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    rx_map, ry_map, valid_map = forward
    valid = valid_map[y, x]
    rx = rx_map[y[valid], x[valid]]
    ry = ry_map[y[valid], x[valid]]
    polarity = polarity[valid].astype(bool)
    canonical_x = np.clip(
        np.rint(rx * (639.0 / (rx_map.shape[1] - 1))).astype(np.int32), 0, 639
    )
    canonical_y = (
        np.clip(
            np.rint(ry * (359.0 / (ry_map.shape[0] - 1))).astype(np.int32),
            0,
            359,
        )
        + 60
    )
    positive = np.zeros((480, 640), dtype=np.uint16)
    negative = np.zeros((480, 640), dtype=np.uint16)
    np.add.at(positive, (canonical_y[polarity], canonical_x[polarity]), 1)
    np.add.at(negative, (canonical_y[~polarity], canonical_x[~polarity]), 1)
    pos = np.clip(positive, 0, 4).astype(np.float32) / 4.0
    neg = np.clip(negative, 0, 4).astype(np.float32) / 4.0
    frame = np.full((480, 640, 3), 127, dtype=np.float32)
    frame[..., 2] += 128 * pos
    frame[..., 1] -= 96 * np.maximum(pos, neg)
    frame[..., 0] += 128 * neg
    return np.clip(frame, 0, 255).astype(np.uint8)


def _event_slice_bounds(
    timestamps: Any, millisecond_index: Any, start_us: int, end_us: int
) -> tuple[int, int]:
    if start_us < 0 or end_us <= start_us:
        raise ValueError("invalid M3ED Event window")
    event_count = int(timestamps.shape[0])
    start_ms = start_us // 1000
    end_ms = (end_us + 999) // 1000
    coarse_start = (
        int(millisecond_index[start_ms])
        if start_ms < len(millisecond_index)
        else event_count
    )
    coarse_end = (
        int(millisecond_index[end_ms])
        if end_ms < len(millisecond_index)
        else event_count
    )
    coarse_end = max(coarse_start, coarse_end)
    local = timestamps[coarse_start:coarse_end]
    return (
        coarse_start + int(np.searchsorted(local, start_us, side="left")),
        coarse_start + int(np.searchsorted(local, end_us, side="left")),
    )


def _remote_head(identity: dict[str, Any]) -> None:
    request = urllib.request.Request(
        identity["url"], method="HEAD", headers={"User-Agent": "Task277-RV2V/2"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        observed = {
            "status": response.status,
            "url": response.geturl(),
            "content_length": int(response.headers["Content-Length"]),
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        }
    expected = {
        "status": 200,
        "url": identity["url"],
        "content_length": identity["content_length"],
        "etag": identity["etag"],
        "last_modified": identity["last_modified"],
    }
    if observed != expected:
        raise ValueError("M3ED official H5 HTTP identity drift")


def _local_h5_path(raw_root: Path, sequence: str) -> Path | None:
    candidates = (
        raw_root / M3ED_SOURCE_ID / sequence / f"{sequence}_data.h5",
        raw_root / M3ED_SOURCE_ID / f"{sequence}_data.h5",
    )
    return next((path for path in candidates if path.is_file()), None)


def _validate_local_h5(path: Path, record: dict[str, Any]) -> tuple[str, str]:
    identity = record["official_identity"]
    if path.stat().st_size != identity["content_length"]:
        raise ValueError("M3ED staged H5 Content-Length mismatch")
    expected_sha = record.get("previous_full_download_sha256")
    if expected_sha:
        if sha256_file(path) != expected_sha:
            raise ValueError("M3ED staged H5 SHA-256 mismatch")
        return expected_sha, "inventory-pinned-full-download-sha256"
    receipt_path = path.with_suffix(path.suffix + ".source-identity.json")
    if not receipt_path.is_file():
        raise ValueError("M3ED staged H5 requires a verified source-identity receipt")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = {
        "source_inventory_sha256": M3ED_INVENTORY_SHA256,
        "url": identity["url"],
        "content_length": identity["content_length"],
        "etag": identity["etag"],
        "last_modified": identity["last_modified"],
        "checksum_crc64nvme": identity["full_object_checksum"]["value_base64"],
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("M3ED source-identity receipt differs from inventory")
    observed_sha = sha256_file(path)
    if receipt.get("sha256") != observed_sha:
        raise ValueError("M3ED source-identity receipt SHA-256 mismatch")
    return observed_sha, "verified-local-source-identity-receipt"


@dataclass
class M3EDSequence:
    record: dict[str, Any]
    handle: h5py.File
    source_sha256: str
    verification_method: str


class M3EDAdapter:
    source_id = M3ED_SOURCE_ID
    adapter_version = M3ED_ADAPTER_VERSION

    def __init__(self, allow_remote: bool = False) -> None:
        self.allow_remote = allow_remote

    @contextmanager
    def open_sequence(
        self,
        records: dict[str, dict[str, Any]],
        raw_root: Path,
        work_root: Path,
    ) -> Iterator[M3EDSequence]:
        del work_root
        if set(records) != {"data.h5"}:
            raise ValueError("M3ED source must contain exactly one official H5")
        record = records["data.h5"]
        sequence = record["sequence"]
        local_path = _local_h5_path(raw_root, sequence)
        stream = None
        if local_path is not None:
            source_sha, method = _validate_local_h5(local_path, record)
            handle = h5py.File(local_path, "r")
        else:
            if not self.allow_remote:
                raise ValueError(f"missing staged M3ED H5: {sequence}")
            source_sha = record.get("previous_full_download_sha256")
            if not source_sha:
                raise ValueError(
                    "remote M3ED engineering replay requires a previously full-download-pinned SHA-256"
                )
            _remote_head(record["official_identity"])
            stream = fsspec.open(
                record["official_identity"]["url"],
                "rb",
                block_size=8 * 1024 * 1024,
                cache_type="blockcache",
                client_kwargs={
                    # Respect the team's standard outbound proxy when present;
                    # aiohttp otherwise ignores HTTP(S)_PROXY by default.
                    "trust_env": True,
                    "timeout": ClientTimeout(
                        total=None,
                        connect=60,
                        sock_connect=60,
                        sock_read=300,
                    ),
                },
            ).open()
            handle = h5py.File(stream, "r")
            method = "version-pinned-HTTPS-range-plus-prior-full-download-sha256"
        try:
            missing = [path for path in REQUIRED_H5_PATHS if path not in handle]
            if missing:
                raise ValueError(f"M3ED H5 schema missing: {missing}")
            yield M3EDSequence(record, handle, source_sha, method)
        finally:
            handle.close()
            if stream is not None:
                stream.close()

    def render(self, candidate: Candidate, source: M3EDSequence) -> RenderedWindow:
        row = candidate.record
        reference_indices = np.asarray(row["reference_source_indices"], dtype=np.int64)
        target_indices = np.asarray(row["target_source_indices"], dtype=np.int64)
        if (
            len(reference_indices) != 20
            or len(target_indices) != 81
            or len(np.unique(reference_indices)) != 20
            or len(np.unique(target_indices)) != 81
            or set(reference_indices.tolist()).intersection(target_indices.tolist())
        ):
            raise ValueError(
                "M3ED census frame selection violates zero-overlap contract"
            )
        handle = source.handle
        timestamps = handle["/ovc/ts"][...].astype(np.int64)
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("M3ED OVC timestamps are not strictly increasing")
        reference_ts = timestamps[reference_indices]
        target_ts = timestamps[target_indices]
        if (
            int(reference_ts[-1]) >= int(target_ts[0])
            or int(reference_ts[-1]) != row["reference_last_timestamp_us"]
            or int(target_ts[0]) != row["target_first_timestamp_us"]
            or int(target_ts[-1]) != row["target_last_timestamp_us"]
        ):
            raise ValueError("M3ED frozen timestamp identity mismatch")
        rgb_calibration = _calibration(handle["/ovc/rgb/calib"])
        event_calibration = _calibration(handle["/prophesee/left/calib"])
        inventory_calibration = source.record["rgb_calibration"]
        if (
            rgb_calibration["identity_sha256"]
            != inventory_calibration["identity_sha256"]
        ):
            raise ValueError("M3ED RGB calibration identity drift")
        if (
            event_calibration["identity_sha256"]
            != source.record["event_calibration"]["identity_sha256"]
        ):
            raise ValueError("M3ED Event calibration identity drift")
        rgb_maps = _undistort_maps(rgb_calibration)
        event_map = _event_forward_map(event_calibration)
        rgb_data = handle["/ovc/rgb/data"]
        reference_frames = [
            _letterbox_rgb(rgb_data[int(index)], rgb_maps)
            for index in reference_indices
        ]
        target_frames = [
            _letterbox_rgb(rgb_data[int(index)], rgb_maps) for index in target_indices
        ]
        event_t = handle["/prophesee/left/t"]
        event_ms = handle["/prophesee/left/ms_map_idx"]
        event_x = handle["/prophesee/left/x"]
        event_y = handle["/prophesee/left/y"]
        event_p = handle["/prophesee/left/p"]
        mapping = handle["/ovc/ts_map_prophesee_left_t"]
        input_frames: list[np.ndarray] = []
        event_counts: list[int] = []
        mapping_deltas: list[int] = []
        for source_index, start_us in zip(target_indices, target_ts):
            start = int(start_us)
            end = start + 50_000
            left, right = _event_slice_bounds(event_t, event_ms, start, end)
            if left >= len(event_t) or right <= left or end > int(event_t[-1]):
                raise ValueError(f"M3ED exact Event coverage failure: [{start},{end})")
            mapping_deltas.append(abs(int(mapping[int(source_index)]) - left))
            x = event_x[left:right].astype(np.intp)
            y = event_y[left:right].astype(np.intp)
            p = event_p[left:right]
            input_frames.append(_render_event_frame(x, y, p, event_map))
            event_counts.append(right - left)
        if max(mapping_deltas) != 0:
            raise ValueError("M3ED RGB-to-Event timestamp mapping drift")
        transform = np.asarray(rgb_calibration["T_to_prophesee_left"], dtype=np.float64)
        baseline_m = float(np.linalg.norm(transform[:3, 3]))
        if abs(baseline_m - float(source.record["measured_baseline_m"])) > 1e-12:
            raise ValueError("M3ED baseline provenance drift")
        identity = source.record["official_identity"]
        return RenderedWindow(
            reference_frames=reference_frames,
            input_frames=input_frames,
            target_frames=target_frames,
            source={
                "dataset": candidate.source_dataset,
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": (
                    M3ED_RAW_PREFIX
                    + candidate.sequence
                    + "/"
                    + candidate.sequence
                    + "_data.h5"
                ),
            },
            optional={
                "source_dataset": candidate.source_dataset,
                "source_namespace": candidate.source_id,
                "sequence": candidate.sequence,
                "source_family": candidate.source_family,
                "source_local_ordinal": candidate.source_local_ordinal,
                "combined_ordinal": candidate.ordinal,
                "adapter_version": self.adapter_version,
                "adapter_semantic_contract_sha256": M3ED_ADAPTER_CONTRACT_SHA256,
                "camera_pair": "OVC RGB + Prophesee-left Event",
                "calibration_identity": canonical_json_digest(
                    {
                        "event": event_calibration["identity_sha256"],
                        "rgb": rgb_calibration["identity_sha256"],
                    }
                ),
                "baseline_provenance": {
                    "description": "M3ED embedded OVC-to-Prophesee-left transform",
                    "measured_baseline_m": baseline_m,
                },
                "native_fps": {"rgb": 25.0, "event": "asynchronous"},
                "native_resolution": {
                    "rgb": rgb_calibration["resolution"],
                    "event": event_calibration["resolution"],
                },
                "resampling_policy": {
                    "description": "nearest unique native OVC RGB frame on exact 20 FPS grid",
                    "max_alignment_error_us": row["max_resampling_alignment_error_us"],
                    "duplicate_source_frames": 0,
                },
                "reference_range": {
                    "source_indices": reference_indices.tolist(),
                    "first_timestamp_us": int(reference_ts[0]),
                    "last_timestamp_us": int(reference_ts[-1]),
                },
                "target_range": {
                    "source_indices": target_indices.tolist(),
                    "first_timestamp_us": int(target_ts[0]),
                    "last_timestamp_us": int(target_ts[-1]),
                },
                "event_temporal_identity": {
                    "policy": "81 x [selected OVC RGB timestamp, +50000us)",
                    "window_us": 50_000,
                    "window_count": 81,
                    "first_window_start_us": int(target_ts[0]),
                    "last_window_start_us": int(target_ts[-1]),
                    "required_end_us": int(target_ts[-1]) + 50_000,
                    "event_first_global_us": int(event_t[0]),
                    "event_last_global_us": int(event_t[-1]),
                    "event_count_min": min(event_counts),
                    "event_count_max": max(event_counts),
                    "event_count_total": sum(event_counts),
                    "rgb_event_mapping_max_index_delta": 0,
                    "coverage": "PASS",
                },
                "reference_target_overlap_frames": 0,
                "spatial_policy": {
                    "rgb": "calibration-undistorted full 1280x800 FOV; 640x400 plus 40px top/bottom letterbox",
                    "event": "calibration-undistorted full 1280x720 FOV; 640x360 plus 60px top/bottom letterbox",
                    "cross_camera_warp": False,
                    "parallax_expected": True,
                    "pixel_aligned": False,
                },
                "source_inventory_sha256": M3ED_INVENTORY_SHA256,
                "raw_objects": {
                    "data.h5": {
                        "url": identity["url"],
                        "bytes": identity["content_length"],
                        "etag": identity["etag"],
                        "last_modified": identity["last_modified"],
                        "checksum_crc64nvme": identity["full_object_checksum"][
                            "value_base64"
                        ],
                        "sha256": source.source_sha256,
                        "verification_method": source.verification_method,
                    }
                },
            },
        )
