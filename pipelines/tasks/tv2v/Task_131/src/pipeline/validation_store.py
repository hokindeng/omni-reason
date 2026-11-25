from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from core.base import EXPECTED_FILES

from .validation import validate_task_sample
from .config import VALIDATION_PR_NUMBER


VALIDATION_PATTERN = re.compile(
    r"^validation/Task_131_robot_table_manipulation_prediction/"
    rf"pr-{VALIDATION_PR_NUMBER}/([0-9a-f]{{40}})/gate-b/$"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ValidationStore:
    def __init__(
        self,
        uri: str,
        *,
        expected_head_sha: str,
        region: str,
    ) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", expected_head_sha):
            raise ValueError("Expected head SHA must be 40 lowercase hex characters")
        parsed = urlparse(uri.rstrip("/") + "/")
        if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__":
            raise ValueError("Gate B output must use __OMNI_TV2V_BUCKET__")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.lstrip("/")
        match = VALIDATION_PATTERN.fullmatch(self.prefix)
        if match is None:
            raise ValueError(
                "Gate B output must use Task 131 PR "
                f"{VALIDATION_PR_NUMBER} exact-head validation prefix"
            )
        if match.group(1) != expected_head_sha:
            raise ValueError("Validation prefix head does not match expected code head")
        import boto3

        self.client = boto3.client("s3", region_name=region)

    def _remote_keys(self, sample_id: str) -> dict[str, dict]:
        prefix = f"{self.prefix}{sample_id}/"
        response = self.client.list_objects_v2(
            Bucket=self.bucket,
            Prefix=prefix,
        )
        return {
            item["Key"].removeprefix(prefix): item
            for item in response.get("Contents", [])
        }

    def _verify_remote(
        self,
        sample_dir: Path,
        keys: dict[str, dict],
    ) -> None:
        if set(keys) != EXPECTED_FILES:
            raise ValueError(
                f"Partial/noncanonical remote sample blocks overwrite: {sample_dir.name}"
            )
        with tempfile.TemporaryDirectory(
            prefix=f"task131-remote-{sample_dir.name}-"
        ) as temporary:
            remote = Path(temporary) / sample_dir.name
            remote.mkdir()
            for name, item in keys.items():
                if int(item["Size"]) != (sample_dir / name).stat().st_size:
                    raise FileExistsError(
                        f"Remote sample size differs: {sample_dir.name}/{name}"
                    )
                self.client.download_file(
                    self.bucket,
                    item["Key"],
                    str(remote / name),
                )
                if file_sha256(remote / name) != file_sha256(
                    sample_dir / name
                ):
                    raise FileExistsError(
                        f"Remote sample bytes differ: {sample_dir.name}/{name}"
                    )
            validate_task_sample(remote)

    def sync(self, sample_dir: Path) -> str:
        sample_dir = Path(sample_dir)
        validate_task_sample(sample_dir)
        keys = self._remote_keys(sample_dir.name)
        if keys:
            self._verify_remote(sample_dir, keys)
            return "verified-existing"

        upload_order = [
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        ]
        for name in upload_order:
            content_type = {
                ".mp4": "video/mp4",
                ".txt": "text/plain",
                ".json": "application/json",
            }[Path(name).suffix]
            self.client.upload_file(
                str(sample_dir / name),
                self.bucket,
                f"{self.prefix}{sample_dir.name}/{name}",
                ExtraArgs={"ContentType": content_type},
            )
        keys = self._remote_keys(sample_dir.name)
        self._verify_remote(sample_dir, keys)
        return "uploaded"

    def uri_for(self, sample_id: str) -> str:
        return f"s3://{self.bucket}/{self.prefix}{sample_id}/"
