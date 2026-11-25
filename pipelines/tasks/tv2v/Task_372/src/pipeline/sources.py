"""Version-bound local/S3 source archive materialization."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .catalog import Candidate


def sha256_file(path: Path, *, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


class SourceArchiveCache:
    """Validate each source pair once and reuse it across sibling segments."""

    def __init__(self, raw_root: str | Path, *, work_root: str | Path | None = None):
        self.raw_root = str(raw_root)
        root = Path(work_root) if work_root is not None else None
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(prefix="task372-source-", dir=root)
        self._cache: dict[str, tuple[Path, Path]] = {}

    def close(self) -> None:
        self._temporary.cleanup()

    def __enter__(self) -> "SourceArchiveCache":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _validate(self, path: Path, archive: dict[str, object]) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(archive["bytes"]):
            raise ValueError(f"source archive byte mismatch: {path}")
        if sha256_file(path) != archive["sha256"]:
            raise ValueError(f"source archive SHA-256 mismatch: {path}")

    def _download_s3(
        self,
        archive: dict[str, object],
        destination: Path,
    ) -> Path:
        raw = archive.get("raw_s3")
        if not isinstance(raw, dict):
            raise ValueError("S3 source mode requires versioned raw_s3 identity")
        bucket, key = parse_s3_uri(str(raw["uri"]))
        try:
            import boto3
        except ImportError as error:
            raise RuntimeError("boto3 is required for S3 source mode") from error
        client = boto3.client("s3")
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=str(raw["version_id"]),
        )
        with destination.open("xb") as target:
            shutil.copyfileobj(response["Body"], target, length=8 << 20)
        observed_etag = str(response.get("ETag", "")).strip('"')
        if observed_etag != str(raw["etag"]).strip('"'):
            raise ValueError(f"Raw ETag readback mismatch for {raw['uri']}")
        self._validate(destination, archive)
        return destination

    def pair(self, candidate: Candidate) -> tuple[Path, Path]:
        if candidate.source_id in self._cache:
            return self._cache[candidate.source_id]
        paths: list[Path] = []
        s3_mode = self.raw_root.startswith("s3://")
        for modality in ("image", "depth"):
            archive = candidate.source_row["archives"][modality]
            if s3_mode:
                destination = (
                    Path(self._temporary.name)
                    / f"{candidate.source_id.replace('/', '__')}__{modality}.zip"
                )
                path = self._download_s3(archive, destination)
            else:
                path = candidate.local_archive_path(self.raw_root, modality)
                self._validate(path, archive)
            paths.append(path)
        result = (paths[0], paths[1])
        self._cache[candidate.source_id] = result
        return result
