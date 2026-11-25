"""Materialize only explicitly declared assets; agents never receive remote credentials."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import urlsplit

from .models import Sample


def stage(sample: Sample, base: Path, destination: Path, max_bytes: int) -> tuple[dict, list]:
    destination.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    total = 0

    def asset(uri: str, role: str) -> str:
        nonlocal total
        suffix = Path(urlsplit(uri).path).suffix.lower()
        if not suffix.isascii() or len(suffix) > 12:
            suffix = ".bin"
        name = f"asset_{len(manifest):04d}{suffix}"
        target = destination / name
        sha = hashlib.sha256()
        size = 0
        if uri.startswith("s3://"):
            import boto3

            parsed = urlsplit(uri)
            if parsed.query or parsed.fragment or not parsed.netloc or not parsed.path[1:]:
                raise ValueError("Use s3://bucket/key without query or fragment")
            response = boto3.client("s3").get_object(Bucket=parsed.netloc, Key=parsed.path[1:])
            stream = response["Body"]
        elif "://" in uri:
            raise ValueError("Only local assets and explicit s3:// objects are supported")
        else:
            source = (base / uri).resolve()
            if not source.is_file():
                raise ValueError(f"Media file does not exist: {uri}")
            stream = source.open("rb")
        with stream, target.open("wb") as output:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Sample media exceeds max_media_mb")
                sha.update(chunk)
                output.write(chunk)
        manifest.append(
            {"path": f"/input/{name}", "role": role, "bytes": size, "sha256": sha.hexdigest()}
        )
        return f"/input/{name}"

    def walk(value, role: str, string_is_asset=False):
        if isinstance(value, dict):
            if "uri" in value:
                return {
                    **{k: v for k, v in value.items() if k != "uri"},
                    "path": asset(value["uri"], role),
                }
            return {k: walk(v, role) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v, role, string_is_asset) for v in value]
        if string_is_asset and isinstance(value, str):
            return {"path": asset(value, role)}
        return value

    # Only the declared schema reaches a judge. Extra dataset fields (e.g. labels) remain outside.
    payload = {
        "task_id": sample.task_id,
        "task_name": sample.task_name or sample.task_id,
        "prompt": sample.prompt,
        "criteria": sample.criteria,
        "sample_id": sample.sample_id,
    }
    for field in ("input", "reference", "target", "output"):
        payload[field] = walk(getattr(sample, field), field, string_is_asset=True)
    if not manifest:
        raise ValueError('No media declared; use a path or {"uri": "path-or-s3-uri"}')
    payload["files"] = manifest
    return payload, manifest
