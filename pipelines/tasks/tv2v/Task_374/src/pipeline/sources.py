"""Local or version-bound S3 materialization of Task 374 source archives."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .catalog import Candidate


MODALITIES = ("rgb", "depth", "metadata")


class InvalidSourceError(RuntimeError):
    """A frozen source cannot produce the contracted sample."""


def sha256_file(path: Path, *, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def load_raw_manifest(path: str | Path | None) -> dict[str, dict[str, object]]:
    if path is None:
        return {}
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != "task374-raw-manifest/1":
        raise ValueError("unsupported Task 374 Raw manifest schema")
    rows = document.get("objects")
    if not isinstance(rows, list):
        raise ValueError("Raw manifest objects must be a list")
    lookup: dict[str, dict[str, object]] = {}
    for row in rows:
        key = f"{row.get('source_identity')}::{row.get('modality')}"
        if key in lookup or row.get("modality") not in MODALITIES:
            raise ValueError("duplicate or invalid Raw object identity")
        if not all(row.get(name) for name in ("uri", "version_id", "etag", "sha256", "bytes")):
            raise ValueError("Raw object lacks immutable identity")
        lookup[key] = row
    return lookup


@dataclass(frozen=True)
class SourceBundle:
    rgb: Path
    depth: Path
    metadata: Path
    bindings: dict[str, dict[str, object]]


class SourceArchiveCache:
    """Materialize and validate each three-archive trajectory bundle once."""

    def __init__(
        self,
        raw_root: str | Path,
        *,
        raw_manifest: str | Path | None = None,
        formal: bool = False,
    ) -> None:
        self.raw_root = str(raw_root)
        self.formal = formal
        self.manifest = load_raw_manifest(raw_manifest)
        self._temporary = tempfile.TemporaryDirectory(prefix="task374-source-")
        self._cache: dict[str, SourceBundle] = {}
        if formal and self.raw_root.startswith("s3://") and not self.manifest:
            raise ValueError("formal S3 generation requires the sealed Raw manifest")

    def __enter__(self) -> "SourceArchiveCache":
        return self

    def __exit__(self, *_args: object) -> None:
        self._temporary.cleanup()

    def _binding(self, candidate: Candidate, modality: str) -> dict[str, object] | None:
        return self.manifest.get(f"{candidate.source_identity}::{modality}")

    def _validate(self, path: Path, binding: dict[str, object] | None) -> None:
        if not path.is_file() or path.stat().st_size <= 0:
            raise InvalidSourceError(f"missing/empty source archive: {path}")
        if binding is None:
            if self.formal:
                raise InvalidSourceError(f"formal source lacks immutable Raw identity: {path}")
            return
        if path.stat().st_size != int(binding["bytes"]):
            raise InvalidSourceError(f"Raw byte count mismatch: {path}")
        if sha256_file(path) != binding["sha256"]:
            raise InvalidSourceError(f"Raw SHA-256 mismatch: {path}")

    def _download_s3(self, binding: dict[str, object], destination: Path) -> Path:
        bucket, key = parse_s3_uri(str(binding["uri"]))
        try:
            import boto3
        except ImportError as error:
            raise RuntimeError("boto3 is required for S3 source mode") from error
        response = boto3.client("s3").get_object(
            Bucket=bucket,
            Key=key,
            VersionId=str(binding["version_id"]),
        )
        with destination.open("xb") as output:
            shutil.copyfileobj(response["Body"], output, length=8 << 20)
        observed_etag = str(response.get("ETag", "")).strip('"')
        if observed_etag != str(binding["etag"]).strip('"'):
            raise InvalidSourceError(f"Raw ETag mismatch: {binding['uri']}")
        self._validate(destination, binding)
        return destination

    def bundle(self, candidate: Candidate) -> SourceBundle:
        if candidate.source_identity in self._cache:
            return self._cache[candidate.source_identity]
        paths: dict[str, Path] = {}
        bindings: dict[str, dict[str, object]] = {}
        s3_mode = self.raw_root.startswith("s3://")
        for modality in MODALITIES:
            binding = self._binding(candidate, modality)
            if binding is not None:
                bindings[modality] = binding
            if s3_mode:
                if binding is None:
                    raise InvalidSourceError(
                        f"S3 mode lacks {modality} binding for {candidate.source_identity}"
                    )
                destination = (
                    Path(self._temporary.name)
                    / f"{candidate.source_identity.replace('/', '__')}__{modality}.zip"
                )
                paths[modality] = self._download_s3(binding, destination)
            else:
                path = candidate.local_archive_path(self.raw_root, modality)
                self._validate(path, binding)
                paths[modality] = path
        bundle = SourceBundle(
            rgb=paths["rgb"],
            depth=paths["depth"],
            metadata=paths["metadata"],
            bindings=bindings,
        )
        self._cache[candidate.source_identity] = bundle
        return bundle
