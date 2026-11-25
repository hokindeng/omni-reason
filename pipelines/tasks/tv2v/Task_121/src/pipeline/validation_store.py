"""Commit-bound Task 121 Gate B S3 publisher with strict no-overwrite resume."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from core import EXPECTED_FILES

from .config import TASK_ID, TASK_NAME
from .pipeline import TaskPipeline
from .sources import DatasetArchive

_PATTERN = re.compile(
    r"^validation/Task_121_indoor_video_dehazing/pr-113/"
    r"(?P<head>[0-9a-f]{40})/gate-b$"
)
_PUBLISH_ORDER = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def _repository_head() -> str:
    repository_root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


class ValidationStore:
    def __init__(self, uri: str) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__":
            raise ValueError("Gate B output must use the approved __OMNI_TV2V_BUCKET__ validation bucket")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.lstrip("/").rstrip("/")
        match = _PATTERN.fullmatch(self.prefix)
        if match is None:
            raise ValueError(
                "output URI must be the exact Task 121 PR 113 exact-head gate-b Validation prefix"
            )
        current_head = _repository_head()
        if match.group("head") != current_head:
            raise ValueError(
                f"Validation prefix head {match.group('head')} does not equal repository HEAD {current_head}"
            )
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("boto3 is required for Validation S3 output") from exc
        self.client = boto3.client("s3", region_name="us-east-2")

    def _keys(self, sample_id: str) -> dict[str, tuple[str, int]]:
        prefix = f"{self.prefix}/{sample_id}/"
        response = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        return {
            item["Key"].removeprefix(prefix): (item["Key"], int(item["Size"]))
            for item in response.get("Contents", [])
        }

    def materialize_existing(self, sample_id: str, destination: Path) -> bool:
        keys = self._keys(sample_id)
        if not keys:
            return False
        if set(keys) != EXPECTED_FILES or any(size <= 0 for _, size in keys.values()):
            raise ValueError(f"partial or non-canonical remote sample blocks overwrite: {sample_id}")
        destination.mkdir(parents=True)
        for filename in _PUBLISH_ORDER:
            key, _ = keys[filename]
            self.client.download_file(self.bucket, key, str(destination / filename))
        return True

    def publish(self, sample: Path) -> None:
        if self._keys(sample.name):
            raise FileExistsError(f"refusing to overwrite remote sample: {sample.name}")
        for filename in _PUBLISH_ORDER:
            self.client.upload_file(
                str(sample / filename),
                self.bucket,
                f"{self.prefix}/{sample.name}/{filename}",
            )
        observed = self._keys(sample.name)
        expected_sizes = {
            filename: (sample / filename).stat().st_size for filename in _PUBLISH_ORDER
        }
        observed_sizes = {filename: size for filename, (_, size) in observed.items()}
        if observed_sizes != expected_sizes:
            raise RuntimeError(f"remote payload size mismatch after publishing {sample.name}")

    def uri_for(self, sample_id: str) -> str:
        return f"s3://{self.bucket}/{self.prefix}/{sample_id}/"


def generate_validation_samples(
    pipeline: TaskPipeline,
    archive: DatasetArchive,
    output_uri: str,
) -> list[str]:
    selected = pipeline.selected(archive)
    if len(selected) > 8:
        raise ValueError("Gate B Validation publishing is limited to at most 8 representative samples")
    store = ValidationStore(output_uri)
    outputs: list[str] = []
    for candidate_index, sequence in selected:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"
        with tempfile.TemporaryDirectory(prefix="task121-validation-") as temporary:
            local_sample = Path(temporary) / sample_id
            if store.materialize_existing(sample_id, local_sample):
                pipeline.validate_existing(archive, sequence, sample_id, local_sample)
                print(f"skipped valid existing {sample_id} from {sequence.stable_key}")
            else:
                rendered = pipeline.render_candidate(
                    archive, candidate_index, sequence, Path(temporary)
                )
                store.publish(rendered)
                with tempfile.TemporaryDirectory(prefix="task121-remote-verify-") as verification:
                    verified = Path(verification) / sample_id
                    if not store.materialize_existing(sample_id, verified):
                        raise RuntimeError(f"published sample is unavailable: {sample_id}")
                    pipeline.validate_existing(archive, sequence, sample_id, verified)
                print(f"generated and verified {sample_id} from {sequence.stable_key}")
            outputs.append(store.uri_for(sample_id))
    if not outputs:
        raise RuntimeError("no Validation samples were selected")
    return outputs
