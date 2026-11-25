"""Validation-only S3 publisher with strict no-overwrite resume semantics."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from core.base import EXPECTED_FILES

from .config import TASK_ID, TASK_NAME
from .pipeline import BallTrackingPipeline, DatasetArchive


VALIDATION_PATTERN = re.compile(
    r"^validation/Task_14_ball_tracking/pr-[1-9][0-9]*/[0-9a-f]{40}/gate-b/$"
)


class ValidationStore:
    def __init__(self, uri: str) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__":
            raise ValueError("Gate B output must use the approved __OMNI_TV2V_BUCKET__ validation bucket")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.lstrip("/").rstrip("/")
        if not VALIDATION_PATTERN.fullmatch(self.prefix + "/"):
            raise ValueError(
                "output URI must be an exact Task 14 PR/head Gate B validation prefix"
            )
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("boto3 is required for validation S3 output") from exc
        self.client = boto3.client("s3")

    def _keys(self, sample_id: str) -> dict[str, str]:
        prefix = f"{self.prefix}/{sample_id}/"
        response = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        return {item["Key"].removeprefix(prefix): item["Key"] for item in response.get("Contents", [])}

    def materialize_existing(self, sample_id: str, destination: Path) -> bool:
        keys = self._keys(sample_id)
        if not keys:
            return False
        if set(keys) != EXPECTED_FILES:
            raise ValueError(f"partial or non-canonical remote sample blocks overwrite: {sample_id}")
        destination.mkdir(parents=True)
        for name, key in keys.items():
            self.client.download_file(self.bucket, key, str(destination / name))
        return True

    def publish(self, sample: Path) -> None:
        if self._keys(sample.name):
            raise FileExistsError(f"refusing to overwrite remote sample: {sample.name}")
        for name in sorted(EXPECTED_FILES, key=lambda item: item == "metadata.json"):
            self.client.upload_file(str(sample / name), self.bucket, f"{self.prefix}/{sample.name}/{name}")

    def uri_for(self, sample_id: str) -> str:
        return f"s3://{self.bucket}/{self.prefix}/{sample_id}"


def generate_validation_samples(
    pipeline: BallTrackingPipeline,
    archive: DatasetArchive,
    output_uri: str,
    *,
    num_samples: int | None,
    sample_indices: set[int] | None = None,
) -> list[str]:
    store = ValidationStore(output_uri)
    _, eligible = pipeline.inventory(archive, enforce_expected=archive.root is None)
    selected_indices = sample_indices or set(range(1, (num_samples or len(eligible)) + 1))
    if selected_indices - set(range(1, len(eligible) + 1)):
        raise ValueError("requested sample index exceeds the eligible inventory")
    outputs: list[str] = []
    for index, candidate in enumerate(eligible, start=1):
        if index not in selected_indices:
            continue
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        with tempfile.TemporaryDirectory(prefix="task14-validation-") as temporary:
            local_sample = Path(temporary) / sample_id
            if store.materialize_existing(sample_id, local_sample):
                pipeline.validate_existing(local_sample, candidate)
            else:
                pipeline._render_candidate(archive, candidate, sample_id, local_sample)
                store.publish(local_sample)
            outputs.append(store.uri_for(sample_id))
    return outputs
