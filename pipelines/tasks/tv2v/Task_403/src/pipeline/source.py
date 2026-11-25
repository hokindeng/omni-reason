"""Version-bound local/S3 source staging with safe selective extraction."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

from botocore.config import Config

from .config import (
    BUCKET,
    DATASET,
    EXPECTED_SOURCE_FRAMES,
    OWNER_TAG_VALUE,
    RAW_PREFIX,
    REQUIRED_ARCHIVES,
    SOURCE_DATASET_REVISION,
)
from .inventory import PublisherScene, StagedScene


FRAME_RE = re.compile(r"_(\d{4})_0\.(?:png|npy|npz)$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_s3_client(*, profile: str | None, region: str):
    import boto3

    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client(
        "s3",
        config=Config(
            retries={"max_attempts": 8, "mode": "standard"},
            connect_timeout=30,
            read_timeout=120,
        ),
    )


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def indexed_paths(root: Path, suffix: str) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in sorted(root.rglob(f"*{suffix}")):
        match = FRAME_RE.search(path.name)
        if match is None:
            continue
        frame_id = int(match.group(1))
        if frame_id in result:
            raise ValueError(f"duplicate frame ID {frame_id:04d} under {root}")
        result[frame_id] = path
    return result


def _safe_member_path(destination: Path, member: tarfile.TarInfo) -> Path:
    root = destination.resolve()
    resolved = (destination / member.name).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"unsafe archive member: {member.name}")
    if member.issym() or member.islnk() or member.isdev():
        raise ValueError(f"unsupported archive member type: {member.name}")
    return resolved


def extract_selected(
    archive: Path,
    destination: Path,
    *,
    suffix: str,
    frame_ids: set[int],
) -> dict[int, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    selected: dict[int, tarfile.TarInfo] = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            _safe_member_path(destination, member)
            if not member.isfile() or not member.name.lower().endswith(suffix.lower()):
                continue
            match = FRAME_RE.search(Path(member.name).name)
            if match is None:
                continue
            frame_id = int(match.group(1))
            if frame_id not in frame_ids:
                continue
            if frame_id in selected:
                raise ValueError(f"duplicate archive frame ID {frame_id:04d}: {archive}")
            selected[frame_id] = member
        if set(selected) != frame_ids:
            missing = sorted(frame_ids - set(selected))
            raise ValueError(f"archive frame inventory differs for {archive}: {missing[:8]}")
        for frame_id in sorted(selected):
            bundle.extract(selected[frame_id], destination)
    result = indexed_paths(destination, suffix)
    if set(result) != frame_ids:
        raise ValueError(f"extracted frame inventory differs for {archive}")
    return result


@dataclass(frozen=True)
class MaterializedWindow:
    frame_ids: tuple[int, ...]
    images: dict[int, Path]
    depths: dict[int, Path]
    cameras: dict[int, Path]


class SceneWorkspace:
    def __init__(
        self,
        *,
        publisher_scene: PublisherScene,
        staged_scene: StagedScene | None,
        local_source_root: Path | None,
        s3_client,
        raw_s3_scene: bool = False,
    ) -> None:
        self.publisher_scene = publisher_scene
        self.staged_scene = staged_scene
        self.local_source_root = local_source_root
        self.s3 = s3_client
        self.raw_s3_scene = raw_s3_scene
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self.root: Path | None = None
        self.archives: dict[str, Path] = {}
        self.cameras: dict[int, Path] = {}

    def __enter__(self) -> "SceneWorkspace":
        self._temporary = tempfile.TemporaryDirectory(
            prefix=f"task403-{self.publisher_scene.scene_id}-"
        )
        self.root = Path(self._temporary.name)
        self._obtain_archive("camview.tar.gz")
        camera_dir = self.root / "camera"
        self.cameras = extract_selected(
            self.archives["camview.tar.gz"],
            camera_dir,
            suffix=".npz",
            frame_ids=set(range(1, EXPECTED_SOURCE_FRAMES + 1)),
        )
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._temporary is not None:
            self._temporary.cleanup()

    def _verify_archive(self, path: Path, name: str) -> None:
        expected = self.publisher_scene.archive(name)
        if path.stat().st_size != expected.bytes or sha256_file(path) != expected.sha256:
            raise ValueError(
                f"publisher archive identity differs: "
                f"{self.publisher_scene.partition}/{self.publisher_scene.scene_id}/{name}"
            )

    def _obtain_archive(self, name: str) -> Path:
        if name in self.archives:
            return self.archives[name]
        if name not in REQUIRED_ARCHIVES or self.root is None:
            raise ValueError(f"unsupported or uninitialized archive: {name}")
        destination = self.root / name
        if self.local_source_root is not None:
            source = (
                self.local_source_root
                / self.publisher_scene.partition
                / self.publisher_scene.scene_id
                / name
            )
            if not source.is_file():
                raise FileNotFoundError(f"local publisher archive absent: {source}")
            # The task-local temporary workspace prevents upstream archives from being mutated.
            try:
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
        else:
            if self.s3 is None:
                raise ValueError("formal source staging requires a staged scene and S3 client")
            expected = self.publisher_scene.archive(name)
            if self.staged_scene is not None:
                staged = self.staged_scene.archive(name)
                bucket, key = parse_s3_uri(staged.s3_uri)
                version_id = staged.version_id
                etag = staged.etag.strip('"')
            elif self.raw_s3_scene:
                bucket = BUCKET
                key = (
                    f"{RAW_PREFIX}{self.publisher_scene.partition}/"
                    f"{self.publisher_scene.scene_id}/{name}"
                )
                head = self.s3.head_object(Bucket=bucket, Key=key)
                version_id = head.get("VersionId")
                if not isinstance(version_id, str) or not version_id:
                    raise ValueError(
                        f"canonical Raw object is not version-bound: s3://{bucket}/{key}"
                    )
                tags = {
                    item["Key"]: item["Value"]
                    for item in self.s3.get_object_tagging(
                        Bucket=bucket,
                        Key=key,
                        VersionId=version_id,
                    )["TagSet"]
                }
                if (
                    int(head.get("ContentLength", -1)) != expected.bytes
                    or head.get("ServerSideEncryption") != "AES256"
                    or head.get("Metadata", {})
                    != {
                        "sha256": expected.sha256,
                        "publisher-revision": SOURCE_DATASET_REVISION,
                        "publisher-dataset": DATASET,
                    }
                    or tags.get("Owner") != OWNER_TAG_VALUE
                ):
                    raise ValueError(
                        f"canonical Raw identity/policy differs: s3://{bucket}/{key}"
                    )
                etag = str(head.get("ETag", "")).strip('"')
            else:
                raise ValueError("formal source staging requires a staged scene and S3 client")
            response = self.s3.get_object(
                Bucket=bucket,
                Key=key,
                VersionId=version_id,
            )
            if (
                int(response.get("ContentLength", -1)) != expected.bytes
                or response.get("VersionId") != version_id
                or str(response.get("ETag", "")).strip('"') != etag
            ):
                raise ValueError(f"S3 source identity differs: s3://{bucket}/{key}")
            body = response["Body"]
            try:
                with destination.open("xb") as handle:
                    shutil.copyfileobj(body, handle, length=1024 * 1024)
            finally:
                body.close()
        self._verify_archive(destination, name)
        self.archives[name] = destination
        return destination

    def materialize_window(self, frame_ids: tuple[int, ...]) -> MaterializedWindow:
        if self.root is None or not self.cameras:
            raise ValueError("scene workspace is not open")
        requested = set(frame_ids)
        if (
            len(frame_ids) != len(requested)
            or tuple(frame_ids) != tuple(range(frame_ids[0], frame_ids[-1] + 1))
        ):
            raise ValueError("Task 403 frame IDs must be unique and strictly consecutive")
        image_archive = self._obtain_archive("Image.tar.gz")
        depth_archive = self._obtain_archive("Depth.tar.gz")
        images = extract_selected(
            image_archive,
            self.root / "image",
            suffix=".png",
            frame_ids=requested,
        )
        depths = extract_selected(
            depth_archive,
            self.root / "depth",
            suffix=".npy",
            frame_ids=requested,
        )
        cameras = {frame_id: self.cameras[frame_id] for frame_id in frame_ids}
        return MaterializedWindow(frame_ids, images, depths, cameras)


@contextlib.contextmanager
def open_scene_workspace(
    *,
    publisher_scene: PublisherScene,
    staged_scene: StagedScene | None,
    local_source_root: Path | None,
    s3_client,
    raw_s3_scene: bool = False,
) -> Iterator[SceneWorkspace]:
    with SceneWorkspace(
        publisher_scene=publisher_scene,
        staged_scene=staged_scene,
        local_source_root=local_source_root,
        s3_client=s3_client,
        raw_s3_scene=raw_s3_scene,
    ) as workspace:
        yield workspace
