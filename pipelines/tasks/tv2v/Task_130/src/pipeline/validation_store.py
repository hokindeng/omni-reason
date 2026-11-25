"""Commit-bound Task 130 Gate B S3 publisher with strict no-overwrite resume."""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
from core import EXPECTED_FILES

from .config import MAX_GATE_B_SAMPLES, TASK_ID, TASK_NAME, VALIDATION_PR
from .pipeline import TaskPipeline
from .sources import DatasetArchives

_PATTERN = re.compile(
    rf"^validation/Task_130_video_motion_deblurring/pr-{VALIDATION_PR}/"
    r"(?P<head>[0-9a-f]{40})/gate-b$"
)
_PUBLISH_ORDER = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def _repository_head() -> str:
    repository_root = Path(__file__).resolve().parents[5]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ValidationStore:
    def __init__(self, uri: str, *, profile: str | None, region: str) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__":
            raise ValueError("Gate B output must use the approved __OMNI_TV2V_BUCKET__ validation bucket")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.lstrip("/").rstrip("/")
        match = _PATTERN.fullmatch(self.prefix)
        if match is None:
            raise ValueError(
                f"output URI must be the exact Task 130 PR {VALIDATION_PR} Gate B prefix"
            )
        current_head = _repository_head()
        if match.group("head") != current_head:
            raise ValueError(
                f"Validation prefix head {match.group('head')} "
                f"does not equal repository HEAD {current_head}"
            )
        self.client = boto3.Session(
            profile_name=profile,
            region_name=region,
        ).client("s3", region_name=region)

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
        expected = {
            filename: (
                (sample / filename).stat().st_size,
                _sha256(sample / filename),
            )
            for filename in _PUBLISH_ORDER
        }
        for filename in _PUBLISH_ORDER:
            self.client.upload_file(
                str(sample / filename),
                self.bucket,
                f"{self.prefix}/{sample.name}/{filename}",
            )
        observed = self._keys(sample.name)
        observed_sizes = {filename: size for filename, (_, size) in observed.items()}
        expected_sizes = {filename: facts[0] for filename, facts in expected.items()}
        if observed_sizes != expected_sizes:
            raise RuntimeError(f"remote payload size mismatch after publishing {sample.name}")
        with tempfile.TemporaryDirectory(prefix="task130-upload-byte-check-") as temporary:
            root = Path(temporary)
            for filename in _PUBLISH_ORDER:
                key, _ = observed[filename]
                downloaded = root / filename
                self.client.download_file(self.bucket, key, str(downloaded))
                if _sha256(downloaded) != expected[filename][1]:
                    raise RuntimeError(
                        f"remote byte mismatch after publishing {sample.name}/{filename}"
                    )

    def uri_for(self, sample_id: str) -> str:
        return f"s3://{self.bucket}/{self.prefix}/{sample_id}/"


def generate_validation_samples(
    pipeline: TaskPipeline,
    archives: DatasetArchives,
    output_uri: str,
) -> list[str]:
    selected = pipeline.selected(archives)
    if len(selected) > MAX_GATE_B_SAMPLES:
        raise ValueError(
            f"Gate B publishing is limited to {MAX_GATE_B_SAMPLES} representative samples"
        )
    store = ValidationStore(
        output_uri,
        profile=pipeline.config.profile,
        region=pipeline.config.region,
    )
    outputs: list[str] = []
    for candidate in selected:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        with tempfile.TemporaryDirectory(prefix="task130-validation-") as temporary:
            local_sample = Path(temporary) / sample_id
            if store.materialize_existing(sample_id, local_sample):
                pipeline.validate_existing(archives, candidate, local_sample)
                print(f"skipped valid existing {sample_id} from {candidate.stable_key}")
            else:
                rendered = pipeline.render_candidate(
                    archives, candidate, Path(temporary)
                )
                store.publish(rendered)
                with tempfile.TemporaryDirectory(prefix="task130-remote-verify-") as verification:
                    verified = Path(verification) / sample_id
                    if not store.materialize_existing(sample_id, verified):
                        raise RuntimeError(f"published sample is unavailable: {sample_id}")
                    pipeline.validate_existing(archives, candidate, verified)
                print(f"generated and verified {sample_id} from {candidate.stable_key}")
            outputs.append(store.uri_for(sample_id))
    if not outputs:
        raise RuntimeError("no Validation samples were selected")
    return outputs
