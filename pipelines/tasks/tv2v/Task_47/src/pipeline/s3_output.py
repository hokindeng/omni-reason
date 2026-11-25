"""Run- or commit-bound S3 resume and conditional no-overwrite publication."""
from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

from .sample_io import EXPECTED_FILES, validate_sample


class S3Output:
    def __init__(self, uri: str, *, expected_commit: str, client=None) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
            raise ValueError("S3 output must be s3://<bucket>/<commit-bound-prefix>/")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        prefix_parts = self.prefix.split("/")
        commit_bound = expected_commit in prefix_parts
        run_id = os.environ.get("TV2V_GENERATION_RUN_ID", "")
        run_bound = (
            re.fullmatch(r"[0-9a-f]{64}", run_id) is not None
            and any(
                prefix_parts[index : index + 2] == ["runs", run_id]
                for index in range(len(prefix_parts) - 1)
            )
        )
        if not commit_bound and not run_bound:
            raise ValueError(
                "S3 output prefix must contain the exact generation commit or "
                "the TV2V_GENERATION_RUN_ID under /runs/"
            )
        self.expected_commit = expected_commit
        self.client = client or boto3.client("s3")

    def _key(self, sample_id: str, filename: str) -> str:
        return f"{self.prefix}/{sample_id}/{filename}"

    def _exists(self, key: str) -> bool:
        try:
            response = self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        if int(response.get("ContentLength", 0)) <= 0:
            raise ValueError(f"remote object is empty: s3://{self.bucket}/{key}")
        return True

    def download_existing(self, sample_id: str, local_root: Path) -> bool:
        presence = {
            filename: self._exists(self._key(sample_id, filename))
            for filename in EXPECTED_FILES
        }
        if not any(presence.values()):
            return False
        if not all(presence.values()):
            missing = sorted(name for name, exists in presence.items() if not exists)
            raise ValueError(
                f"remote sample is incomplete and will not be overwritten: "
                f"{sample_id}; missing {', '.join(missing)}"
            )
        destination = Path(local_root) / sample_id
        destination.mkdir(parents=True, exist_ok=False)
        for filename in sorted(EXPECTED_FILES):
            self.client.download_file(
                self.bucket,
                self._key(sample_id, filename),
                str(destination / filename),
            )
        validate_sample(destination, expected_commit=self.expected_commit)
        return True

    def publish_new(self, sample: Path) -> None:
        validate_sample(sample, expected_commit=self.expected_commit)
        for filename in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
            key = self._key(sample.name, filename)
            try:
                with (sample / filename).open("rb") as stream:
                    self.client.put_object(
                        Bucket=self.bucket,
                        Key=key,
                        Body=stream,
                        IfNoneMatch="*",
                    )
            except ClientError as error:
                code = str(error.response.get("Error", {}).get("Code", ""))
                status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code in {"PreconditionFailed", "412"} or status == 412:
                    raise ValueError(
                        f"remote no-overwrite guard rejected existing object: "
                        f"s3://{self.bucket}/{key}"
                    ) from error
                raise
