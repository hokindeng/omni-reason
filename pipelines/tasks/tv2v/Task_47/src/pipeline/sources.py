"""Raw readers and Gate-A-approved pairing for the four Task 47 v1 sources."""
from __future__ import annotations

import gzip
import io
import itertools
import json
import re
import statistics
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import urlparse

import boto3
import cv2
import numpy as np

from .catalog import Candidate
from .config import MAX_DEPTH_MM, NYU_MAX_PAIR_DELTA_SECONDS


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth_m: np.ndarray
    valid: np.ndarray
    frame_id: str
    timestamp_s: float | None = None


def valid_uint24_depth_mask(depth_m: np.ndarray) -> np.ndarray:
    """Return source values that round to the canonical positive uint24-mm range."""
    depth = np.asarray(depth_m)
    rounded_mm = np.rint(depth.astype(np.float64) * 1000.0)
    return (
        np.isfinite(depth)
        & (rounded_mm >= 1)
        & (rounded_mm <= MAX_DEPTH_MM)
    )


@dataclass(frozen=True)
class Sequence:
    frames: Iterator[Frame]
    fps: float
    split: str
    source_uri: str
    optional: dict[str, object]


class S3RangeFile(io.RawIOBase):
    """Seekable S3 object view used only for ZIP indexes and selected members."""

    def __init__(self, client, bucket: str, key: str) -> None:
        self.client = client
        self.bucket = bucket
        self.key = key
        self.size = client.head_object(Bucket=bucket, Key=key)["ContentLength"]
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            destination = offset
        elif whence == io.SEEK_CUR:
            destination = self.position + offset
        elif whence == io.SEEK_END:
            destination = self.size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if destination < 0:
            raise ValueError("negative seek")
        self.position = destination
        return destination

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        end = min(self.size - 1, self.position + len(buffer) - 1)
        payload = self.client.get_object(
            Bucket=self.bucket,
            Key=self.key,
            Range=f"bytes={self.position}-{end}",
        )["Body"].read()
        buffer[: len(payload)] = payload
        self.position += len(payload)
        return len(payload)


class RawStore:
    def __init__(self, root: str) -> None:
        parsed = urlparse(root)
        self.s3 = parsed.scheme == "s3"
        if self.s3:
            self.bucket = parsed.netloc
            self.prefix = parsed.path.strip("/")
            self.client = boto3.client("s3")
            self.local_root = None
        else:
            self.bucket = ""
            self.prefix = ""
            self.client = None
            self.local_root = Path(root)

    def _key(self, relative: str) -> str:
        return f"{self.prefix}/{relative}".strip("/")

    def read(self, relative: str) -> bytes:
        if self.s3:
            return self.client.get_object(
                Bucket=self.bucket, Key=self._key(relative)
            )["Body"].read()
        return (self.local_root / relative).read_bytes()

    def zip(self, relative: str) -> zipfile.ZipFile:
        if self.s3:
            stream = io.BufferedReader(
                S3RangeFile(self.client, self.bucket, self._key(relative))
            )
            return zipfile.ZipFile(stream)
        return zipfile.ZipFile(self.local_root / relative)

    def list(self, relative_prefix: str) -> list[str]:
        if self.s3:
            prefix = self._key(relative_prefix).rstrip("/") + "/"
            paginator = self.client.get_paginator("list_objects_v2")
            return [
                item["Key"][len(self.prefix) + 1 :]
                for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix)
                for item in page.get("Contents", [])
                if not item["Key"].endswith("_$folder$")
            ]
        root = self.local_root / relative_prefix
        return [
            str(path.relative_to(self.local_root)).replace("\\", "/")
            for path in root.rglob("*")
            if path.is_file()
        ]

    def uri(self, relative: str) -> str:
        if self.s3:
            return f"s3://{self.bucket}/{self._key(relative)}"
        return str((self.local_root / relative).resolve())


def _decode_color(payload: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode RGB image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_unchanged(payload: bytes) -> np.ndarray:
    value = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    if value is None:
        raise ValueError("cannot decode source image")
    return value


def _leading_id(path: str) -> int:
    match = re.match(r"(\d+)", PurePosixPath(path).name)
    if not match:
        raise ValueError(f"missing frame ID: {path}")
    return int(match.group(1))


def _zip_members(archive: zipfile.ZipFile, marker: str, suffix: str) -> dict[int, str]:
    return {
        _leading_id(name): name
        for name in archive.namelist()
        if marker in f"/{name}" and name.lower().endswith(suffix)
    }


def _tartanair(store: RawStore, candidate: Candidate) -> Sequence:
    environment, level, trajectory = candidate.source_id.split("/")
    image_relative = f"TartanAir_V2/{environment}/{level}/image_lcam_front.zip"
    depth_relative = f"TartanAir_V2/{environment}/{level}/depth_lcam_front.zip"
    image_archive = store.zip(image_relative)
    depth_archive = store.zip(depth_relative)
    marker = f"/{trajectory}/"
    images = _zip_members(image_archive, marker + "image_lcam_front/", ".png")
    depths = _zip_members(depth_archive, marker + "depth_lcam_front/", ".png")
    if images.keys() != depths.keys() or len(images) != candidate.source_paired_frames:
        raise ValueError(f"TartanAir identity mismatch for {candidate.source_id}")

    def frames() -> Iterator[Frame]:
        try:
            for frame_index in sorted(images):
                rgb = _decode_color(image_archive.read(images[frame_index]))
                packed = _decode_unchanged(depth_archive.read(depths[frame_index]))
                if packed.ndim != 3 or packed.shape[2] != 4 or packed.dtype != np.uint8:
                    raise ValueError("unexpected TartanAir packed depth format")
                depth = np.ascontiguousarray(packed).view("<f4").reshape(packed.shape[:2])
                valid = valid_uint24_depth_mask(depth)
                yield Frame(rgb, depth, valid, f"{frame_index:06d}")
        finally:
            image_archive.close()
            depth_archive.close()

    return Sequence(
        frames=frames(),
        fps=10.0,
        split=level.removeprefix("Data_"),
        source_uri=(
            f"{store.uri(f'TartanAir_V2/{environment}/{level}/')}"
            f"#trajectory={trajectory}&rgb=image_lcam_front.zip"
            f"&depth=depth_lcam_front.zip"
        ),
        optional={
            "environment": environment,
            "level": level,
            "trajectory": trajectory,
            "camera_view": "lcam_front",
            "paired_frame_count": len(images),
        },
    )


def _sintel(store: RawStore, candidate: Candidate) -> Sequence:
    rgb_relative = "MPI_Sintel/MPI-Sintel-training_images.zip"
    depth_relative = "MPI_Sintel/MPI-Sintel-depth-training-20150305.zip"
    rgb_archive = store.zip(rgb_relative)
    depth_archive = store.zip(depth_relative)
    rgb_pattern = re.compile(
        rf"(?:^|/)training/final/{re.escape(candidate.source_id)}/frame_(\d+)\.png$"
    )
    depth_pattern = re.compile(
        rf"(?:^|/)training/depth/{re.escape(candidate.source_id)}/frame_(\d+)\.dpt$"
    )
    images = {
        int(match.group(1)): name
        for name in rgb_archive.namelist()
        if (match := rgb_pattern.search(name))
    }
    depths = {
        int(match.group(1)): name
        for name in depth_archive.namelist()
        if (match := depth_pattern.search(name))
    }
    if images.keys() != depths.keys() or len(images) != candidate.source_paired_frames:
        raise ValueError(f"Sintel identity mismatch for {candidate.source_id}")

    def decode_dpt(payload: bytes) -> np.ndarray:
        stream: BinaryIO = io.BytesIO(payload)
        tag = np.frombuffer(stream.read(4), dtype="<f4")[0]
        if not np.isclose(tag, 202021.25):
            raise ValueError("invalid Sintel DPT tag")
        width, height = np.frombuffer(stream.read(8), dtype="<i4")
        depth = np.frombuffer(stream.read(), dtype="<f4")
        if depth.size != int(width) * int(height):
            raise ValueError("invalid Sintel DPT payload size")
        return depth.reshape(int(height), int(width))

    def frames() -> Iterator[Frame]:
        try:
            for frame_index in sorted(images):
                rgb = _decode_color(rgb_archive.read(images[frame_index]))
                depth = decode_dpt(depth_archive.read(depths[frame_index]))
                valid = valid_uint24_depth_mask(depth)
                yield Frame(rgb, depth, valid, f"{frame_index:04d}")
        finally:
            rgb_archive.close()
            depth_archive.close()

    return Sequence(
        frames=frames(),
        fps=24.0,
        split="training",
        source_uri=(
            f"{store.uri('MPI_Sintel/')}"
            f"#sequence={candidate.source_id}&rgb=MPI-Sintel-training_images.zip"
            f"&depth=MPI-Sintel-depth-training-20150305.zip"
        ),
        optional={
            "sequence": candidate.source_id,
            "camera_view": candidate.camera_view,
            "paired_frame_count": len(images),
        },
    )


def _sanpo(store: RawStore, candidate: Candidate) -> Sequence:
    camera, side = candidate.camera_view.split("/")
    base = f"SANPO_Synthetic/{candidate.source_id}/{camera}/{side}"
    keys = store.list(base)
    images = {
        _leading_id(path): path
        for path in keys
        if "/video_frames/" in f"/{path}" and path.lower().endswith(".png")
    }
    depths = {
        _leading_id(path): path
        for path in keys
        if "/depth_maps/" in f"/{path}" and path.endswith(".float16.gz")
    }
    if images.keys() != depths.keys() or len(images) != candidate.source_paired_frames:
        raise ValueError(f"SANPO identity mismatch for {candidate.source_id}")
    description = json.loads(
        store.read(f"SANPO_Synthetic/{candidate.source_id}/description.json")
    )
    details = description.get("session_camera_details") or []
    fps_value = (
        description.get("frame_rate")
        or description.get("fps")
        or (details[0].get("fps") if details else None)
    )
    fps = float(fps_value)
    if fps <= 0:
        raise ValueError("SANPO description has no positive frame rate")

    def frames() -> Iterator[Frame]:
        for frame_index in sorted(images):
            rgb = _decode_color(store.read(images[frame_index]))
            depth_values = np.frombuffer(
                gzip.decompress(store.read(depths[frame_index])), dtype="<f2"
            )
            height, width = rgb.shape[:2]
            if (
                depth_values.size == height * width + 2
                and int(depth_values[0]) == height
                and int(depth_values[1]) == width
            ):
                depth_values = depth_values[2:]
            if depth_values.size != height * width:
                raise ValueError("SANPO depth shape does not match RGB")
            depth = depth_values.astype(np.float32).reshape(height, width)
            valid = valid_uint24_depth_mask(depth)
            yield Frame(rgb, depth, valid, f"{frame_index:06d}")

    return Sequence(
        frames=frames(),
        fps=fps,
        split=str(description.get("split", "synthetic")),
        source_uri=store.uri(f"SANPO_Synthetic/{candidate.source_id}/"),
        optional={
            "session": candidate.source_id,
            "camera_view": candidate.camera_view,
            "paired_frame_count": len(images),
        },
    )


_NYU_K_RGB = np.array(
    [[518.8579011745019, 0, 325.58244941119034],
     [0, 519.4696111212749, 253.73616633400465],
     [0, 0, 1]],
    dtype=np.float64,
)
_NYU_D_RGB = np.array(
    [0.20796615318809061, -0.5861382516391178, 0.00072231363135888329,
     0.0010479627195765181, 0.49856986684705107],
    dtype=np.float64,
)
_NYU_K_DEPTH = np.array(
    [[582.6244816773796, 0, 313.04475870804731],
     [0, 582.6910327098864, 238.44389626620386],
     [0, 0, 1]],
    dtype=np.float64,
)
_NYU_D_DEPTH = np.array(
    [-0.099897236553084481, 0.39065324602765344, 0.0019290592870229277,
     -0.0019422022475975055, -0.51031725053400578],
    dtype=np.float64,
)
_NYU_R = np.linalg.inv(
    -np.array(
        [
            [0.99997798940829263, 0.0050518419386157446, 0.0043011152014118693],
            [-0.0050359919480810989, 0.99998051861143992, -0.0036879781309514218],
            [-0.0043196624923060242, 0.0036662365748481978, 0.99998394948385538],
        ]
    ).T
)
_NYU_T = np.array([0.025031875059141302, -0.00029342312935846411, 0.00066238747008330102])


def _nyu_project(raw_depth: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if raw_depth.shape != (480, 640) or rgb.shape[:2] != (480, 640):
        raise ValueError("NYU raw frames must be 640x480")
    rgb_undistorted = cv2.undistort(rgb, _NYU_K_RGB, _NYU_D_RGB)
    map_x, map_y = cv2.initUndistortRectifyMap(
        _NYU_K_DEPTH,
        _NYU_D_DEPTH,
        None,
        _NYU_K_DEPTH,
        (640, 480),
        cv2.CV_32FC1,
    )
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    inside = (x0 >= 0) & (x0 < 639) & (y0 >= 0) & (y0 < 479)
    x = np.clip(x0, 0, 638)
    y = np.clip(y0, 0, 478)
    ax = map_x - x0
    ay = map_y - y0
    weights = np.stack(
        (
            (1 - ay) * (1 - ax),
            (1 - ay) * ax,
            ay * (1 - ax),
            ay * ax,
        ),
        axis=-1,
    )
    neighbours = np.stack(
        (
            raw_depth[y, x],
            raw_depth[y, x + 1],
            raw_depth[y + 1, x],
            raw_depth[y + 1, x + 1],
        ),
        axis=-1,
    ).astype(np.float64)
    source_noise = raw_depth == raw_depth.max()
    noise_neighbours = np.stack(
        (
            source_noise[y, x],
            source_noise[y, x + 1],
            source_noise[y + 1, x],
            source_noise[y + 1, x + 1],
        ),
        axis=-1,
    )
    noise_mask = np.any(noise_neighbours & (weights > 0), axis=-1)
    usable_weights = np.where(noise_neighbours, 0.0, weights)
    weight_sum = usable_weights.sum(axis=-1)
    depth_code = np.zeros(raw_depth.shape, dtype=np.float64)
    usable = inside & (weight_sum > 0)
    depth_code[usable] = (
        (usable_weights * neighbours).sum(axis=-1)[usable] / weight_sum[usable]
    )
    invalid = (~usable) | noise_mask | (depth_code < 600) | (depth_code >= 2047)
    depth = 351.3 / (1092.5 - depth_code)
    invalid |= ~np.isfinite(depth) | (depth <= 0) | (depth > 10)
    depth[invalid] = 0
    yy, xx = np.indices(depth.shape, dtype=np.float64)
    points = np.stack(
        (
            (xx + 1 - _NYU_K_DEPTH[0, 2]) * depth / _NYU_K_DEPTH[0, 0],
            (yy + 1 - _NYU_K_DEPTH[1, 2]) * depth / _NYU_K_DEPTH[1, 1],
            depth,
        ),
        axis=-1,
    ).reshape(-1, 3)
    points_rgb = (_NYU_R @ points.T).T + _NYU_T
    z = points_rgb[:, 2]
    projected_x = np.rint(points_rgb[:, 0] * _NYU_K_RGB[0, 0] / z + _NYU_K_RGB[0, 2])
    projected_y = np.rint(points_rgb[:, 1] * _NYU_K_RGB[1, 1] / z + _NYU_K_RGB[1, 2])
    source_depth = depth.reshape(-1)
    good = (
        (source_depth > 0)
        & np.isfinite(projected_x)
        & np.isfinite(projected_y)
        & (projected_x > 0)
        & (projected_x < 640)
        & (projected_y > 0)
        & (projected_y < 480)
    )
    order = np.argsort(-source_depth[good])
    x = projected_x[good].astype(np.int64)[order] - 1
    y = projected_y[good].astype(np.int64)[order] - 1
    values = source_depth[good][order]
    registered = np.zeros((480, 640), dtype=np.float32)
    registered[y, x] = values.astype(np.float32)
    return rgb_undistorted, registered


def _nyu(store: RawStore, candidate: Candidate) -> Sequence:
    archive_name, scene = candidate.source_id.split(":", 1)
    relative = f"NYU_Depth_V2_raw/{archive_name}"
    archive = store.zip(relative)
    pattern = re.compile(r"([rd])-([0-9]+\.[0-9]+)-.*\.(ppm|pgm)$")
    rgb_entries: list[tuple[float, str]] = []
    depth_entries: list[tuple[float, str]] = []
    for name in archive.namelist():
        if str(PurePosixPath(name).parent) != scene:
            continue
        match = pattern.fullmatch(PurePosixPath(name).name)
        if not match:
            continue
        target = rgb_entries if match.group(1) == "r" else depth_entries
        target.append((float(match.group(2)), name))
    rgb_entries.sort()
    depth_entries.sort()
    pairs: list[tuple[float, str, float, str]] = []
    depth_index = 0
    for rgb_time, rgb_name in rgb_entries:
        while (
            depth_index + 1 < len(depth_entries)
            and abs(depth_entries[depth_index + 1][0] - rgb_time)
            <= abs(depth_entries[depth_index][0] - rgb_time)
        ):
            depth_index += 1
        depth_time, depth_name = depth_entries[depth_index]
        if abs(depth_time - rgb_time) <= NYU_MAX_PAIR_DELTA_SECONDS:
            pairs.append((rgb_time, rgb_name, depth_time, depth_name))
    if len(pairs) != candidate.source_paired_frames:
        raise ValueError(f"NYU identity mismatch for {candidate.source_id}")
    deltas = [
        later[0] - earlier[0]
        for earlier, later in itertools.pairwise(pairs)
        if later[0] > earlier[0]
    ]
    fps = 1.0 / statistics.median(deltas)

    def frames() -> Iterator[Frame]:
        try:
            for rgb_time, rgb_name, depth_time, depth_name in pairs:
                rgb = _decode_color(archive.read(rgb_name))
                raw = _decode_unchanged(archive.read(depth_name))
                if raw.dtype != np.uint16:
                    raise ValueError("NYU depth PGM is not uint16")
                rgb_registered, depth = _nyu_project(raw.byteswap(), rgb)
                valid = depth > 0
                yield Frame(
                    rgb_registered,
                    depth,
                    valid,
                    f"{rgb_time:.6f}:{depth_time:.6f}",
                    rgb_time,
                )
        finally:
            archive.close()

    return Sequence(
        frames=frames(),
        fps=fps,
        split=archive_name.removesuffix(".zip"),
        source_uri=f"{store.uri(relative)}#{scene}",
        optional={
            "archive": archive_name,
            "scene": scene,
            "camera_view": candidate.camera_view,
            "paired_frame_count": len(pairs),
        },
    )


def load_sequence(store: RawStore, candidate: Candidate) -> Sequence:
    if candidate.dataset == "TartanAir_V2":
        return _tartanair(store, candidate)
    if candidate.dataset == "NYU_Depth_V2_raw":
        return _nyu(store, candidate)
    if candidate.dataset == "MPI_Sintel":
        return _sintel(store, candidate)
    if candidate.dataset == "SANPO_Synthetic":
        return _sanpo(store, candidate)
    raise ValueError(f"unsupported v1 dataset: {candidate.dataset}")
