"""Local and guarded S3 stores with strict validation and no-overwrite resume."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

from core.base import PUBLISH_FILES

from .config import FINAL_URI, TASK_ID, TASK_NAME
from .validate import validate_task16_sample

VALIDATION_PATTERN = re.compile(
    r"^validation/Task_16_scene_novel_view_generation/pr-121/([0-9a-f]{40})/gate-b$"
)


class OutputStore:
    def materialize_existing(self, sample_id: str, destination: Path) -> bool:
        raise NotImplementedError

    def publish(self, sample_directory: Path) -> str:
        raise NotImplementedError

    def location(self, sample_id: str) -> str:
        raise NotImplementedError


class LocalStore(OutputStore):
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def materialize_existing(self, sample_id: str, destination: Path) -> bool:
        existing = self.root / sample_id
        if not existing.exists():
            return False
        validate_task16_sample(existing)
        shutil.copytree(existing, destination)
        return True

    def publish(self, sample_directory: Path) -> str:
        validate_task16_sample(sample_directory)
        destination = self.root / sample_directory.name
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        shutil.move(str(sample_directory), destination)
        return str(destination)

    def location(self, sample_id: str) -> str:
        return str(self.root / sample_id)


class S3Store(OutputStore):
    def __init__(
        self,
        uri: str,
        *,
        expected_head: str | None,
        allow_final: bool,
    ) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__":
            raise ValueError("S3 output must use s3://__OMNI_TV2V_BUCKET__")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        validation_match = VALIDATION_PATTERN.fullmatch(self.prefix)
        if validation_match:
            if expected_head is None or validation_match.group(1) != expected_head:
                raise ValueError(
                    "validation output must match the explicit exact PR head"
                )
        elif f"s3://{self.bucket}/{self.prefix}" == FINAL_URI:
            if (
                not allow_final
                or os.environ.get("TV2V_FINAL_WRITE_AUTHORIZED")
                != f"{TASK_ID}_{TASK_NAME}"
            ):
                raise PermissionError(
                    "Final output requires --allow-final and exact authorization environment"
                )
        else:
            raise ValueError(
                "output URI is neither exact Task 16 PR 121 Gate B validation nor Final"
            )
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("boto3 is required for S3 output") from exc
        self.client = boto3.client("s3", region_name="us-east-2")

    def _objects(self, sample_id: str) -> dict[str, int]:
        prefix = f"{self.prefix}/{sample_id}/"
        response = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        return {
            item["Key"].removeprefix(prefix): int(item["Size"])
            for item in response.get("Contents", [])
        }

    def materialize_existing(self, sample_id: str, destination: Path) -> bool:
        objects = self._objects(sample_id)
        if not objects:
            return False
        if set(objects) != set(PUBLISH_FILES) or any(
            size <= 0 for size in objects.values()
        ):
            raise ValueError(f"partial remote sample blocks overwrite: {sample_id}")
        destination.mkdir(parents=True)
        for filename in PUBLISH_FILES:
            self.client.download_file(
                self.bucket,
                f"{self.prefix}/{sample_id}/{filename}",
                str(destination / filename),
            )
        validate_task16_sample(destination)
        return True

    def publish(self, sample_directory: Path) -> str:
        validate_task16_sample(sample_directory)
        if self._objects(sample_directory.name):
            raise FileExistsError(
                f"refusing to overwrite remote sample: {sample_directory.name}"
            )
        for filename in PUBLISH_FILES:
            self.client.upload_file(
                str(sample_directory / filename),
                self.bucket,
                f"{self.prefix}/{sample_directory.name}/{filename}",
            )
        objects = self._objects(sample_directory.name)
        if set(objects) != set(PUBLISH_FILES) or any(
            size <= 0 for size in objects.values()
        ):
            raise RuntimeError(f"remote verification failed: {sample_directory.name}")
        return f"s3://{self.bucket}/{self.prefix}/{sample_directory.name}/"

    def location(self, sample_id: str) -> str:
        return f"s3://{self.bucket}/{self.prefix}/{sample_id}/"


def create_store(
    output_root: str,
    *,
    expected_head: str | None = None,
    allow_final: bool = False,
) -> OutputStore:
    if output_root.startswith("s3://"):
        return S3Store(
            output_root, expected_head=expected_head, allow_final=allow_final
        )
    return LocalStore(Path(output_root))
