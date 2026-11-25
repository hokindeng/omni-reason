"""Read aligned Hypersim RGB, diffuse-reflectance, and validity layers."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import h5py
import numpy as np
import requests

from .config import (
    OFFICIAL_SCENE_BASE_URL,
    RAW_SCENES_S3_URI,
    SHARED_RAW_CATALOG_S3_URI,
    SHARED_RAW_SCENES_S3_URI,
)


@dataclass(frozen=True)
class RawFrame:
    color: np.ndarray
    diffuse_reflectance: np.ndarray
    render_entity_id: np.ndarray


def member_names(scene: str, camera: str, frame: int) -> dict[str, str]:
    stem = f"frame.{frame:04d}"
    return {
        "color": f"{scene}/images/scene_{camera}_final_hdf5/{stem}.color.hdf5",
        "diffuse_reflectance": (
            f"{scene}/images/scene_{camera}_final_hdf5/"
            f"{stem}.diffuse_reflectance.hdf5"
        ),
        "render_entity_id": (
            f"{scene}/images/scene_{camera}_geometry_hdf5/"
            f"{stem}.render_entity_id.hdf5"
        ),
    }


def _load_hdf5(payload: bytes, label: str) -> np.ndarray:
    try:
        with h5py.File(io.BytesIO(payload), "r") as handle:
            if "dataset" not in handle:
                raise ValueError(f"HDF5 member has no dataset key: {label}")
            return np.asarray(handle["dataset"])
    except OSError as error:
        raise ValueError(f"cannot decode HDF5 member: {label}") from error


class HTTPRangeReader(io.RawIOBase):
    """Minimal seekable HTTP reader used by Python's ZipFile."""

    def __init__(self, session: requests.Session, url: str, timeout: float = 120.0):
        super().__init__()
        self._session = session
        self.url = url
        self.timeout = timeout
        self._position = 0
        response = session.head(url, allow_redirects=True, timeout=timeout)
        response.raise_for_status()
        self.etag = response.headers.get("ETag")
        self.last_modified = response.headers.get("Last-Modified")
        length = response.headers.get("Content-Length")
        if not length:
            probe = session.get(
                url, headers={"Range": "bytes=0-0"}, timeout=timeout
            )
            probe.raise_for_status()
            content_range = probe.headers.get("Content-Range", "")
            if "/" not in content_range:
                raise ValueError(f"remote ZIP has no byte length: {url}")
            length = content_range.rsplit("/", 1)[1]
        self._length = int(length)

    @property
    def length(self) -> int:
        return self._length

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._length + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self._position = min(position, self._length)
        return self._position

    def read(self, size: int = -1) -> bytes:
        if self._position >= self._length:
            return b""
        end = (
            self._length - 1
            if size is None or size < 0
            else min(self._length - 1, self._position + size - 1)
        )
        start = self._position
        response = self._session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.content
        expected = end - start + 1
        if response.status_code == 200 and len(payload) == self._length:
            payload = payload[start : end + 1]
        if len(payload) != expected:
            raise OSError(
                f"short HTTP range response for {self.url}: "
                f"expected {expected}, got {len(payload)}"
            )
        self._position = end + 1
        return payload


class HypersimSource:
    """Scene-local accessor that keeps at most one ZIP archive open."""

    def __init__(self, source_root: str):
        self.source_root = source_root.rstrip("/")
        self._session = requests.Session()
        self._session.headers["User-Agent"] = "tv2v-task327/0.3.0"
        self._scene: str | None = None
        self._archive: zipfile.ZipFile | None = None
        self._archive_reader: HTTPRangeReader | None = None
        self._s3 = None

    def close(self) -> None:
        if self._archive is not None:
            self._archive.close()
        if self._archive_reader is not None:
            self._archive_reader.close()
        self._session.close()
        self._archive = None
        self._archive_reader = None

    def _switch_archive(self, scene: str) -> zipfile.ZipFile | None:
        if self._scene == scene:
            return self._archive
        if self._archive is not None:
            self._archive.close()
        if self._archive_reader is not None:
            self._archive_reader.close()
        self._scene = scene
        self._archive = None
        self._archive_reader = None
        if self.source_root.startswith(("http://", "https://")):
            url = f"{self.source_root}/{scene}.zip"
            self._archive_reader = HTTPRangeReader(self._session, url)
            self._archive = zipfile.ZipFile(self._archive_reader)
            return self._archive
        if self.source_root.startswith("s3://"):
            return None
        root = Path(self.source_root).expanduser().resolve()
        archive_path = next(
            (
                path
                for path in (root / f"{scene}.zip", root / "scenes" / f"{scene}.zip")
                if path.is_file()
            ),
            None,
        )
        if archive_path is not None:
            self._archive = zipfile.ZipFile(archive_path)
        return self._archive

    def _read_s3(self, member: str) -> bytes:
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3")
        source_root = self.source_root
        if source_root == RAW_SCENES_S3_URI.rstrip("/"):
            modality = member.rsplit(".", 2)[-2]
            if modality in {"color", "render_entity_id"}:
                source_root = SHARED_RAW_SCENES_S3_URI
        parsed = urlparse(source_root)
        key = "/".join(
            part.strip("/") for part in (parsed.path, member) if part.strip("/")
        )
        response = self._s3.get_object(Bucket=parsed.netloc, Key=key)
        return response["Body"].read()

    def _read_member(self, scene: str, member: str) -> bytes:
        archive = self._switch_archive(scene)
        if archive is not None:
            try:
                return archive.read(member)
            except KeyError as error:
                raise FileNotFoundError(f"missing ZIP member: {member}") from error
        if self.source_root.startswith("s3://"):
            return self._read_s3(member)
        root = Path(self.source_root).expanduser().resolve()
        path = root / member
        if not path.is_file():
            path = root / "scenes" / member
        if not path.is_file():
            raise FileNotFoundError(f"missing extracted Raw member: {member}")
        return path.read_bytes()

    def read_frame(self, scene: str, camera: str, frame: int) -> RawFrame:
        names = member_names(scene, camera, frame)
        values = {
            name: _load_hdf5(
                self._read_member(scene, member), f"{scene}.zip#{member}"
            )
            for name, member in names.items()
        }
        return RawFrame(
            color=values["color"],
            diffuse_reflectance=values["diffuse_reflectance"],
            render_entity_id=values["render_entity_id"],
        )


def default_official_source() -> str:
    return OFFICIAL_SCENE_BASE_URL


def default_raw_source() -> str:
    return RAW_SCENES_S3_URI


def download_raw_catalog(destination: Path) -> Path:
    """Materialize the shared, pinned Hypersim catalog from Raw S3."""
    import boto3

    parsed = urlparse(SHARED_RAW_CATALOG_S3_URI)
    key = parsed.path.lstrip("/")
    destination.parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3").download_file(parsed.netloc, key, str(destination))
    return destination
