from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import pytest
from botocore.exceptions import ClientError

from scripts.publish_validation import validation_run_prefix
from src.pipeline.publication import (
    assert_prefix_empty,
    publish_file_create_only,
    reconcile_prefix,
)


class FakePaginator:
    def __init__(self, client: "FakeS3", operation: str):
        self.client = client
        self.operation = operation

    def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, Any]]:
        assert Bucket == "bucket"
        if self.operation == "list_multipart_uploads":
            return [{}]
        return [
            {
                "Versions": [
                    {
                        "Key": key,
                        "VersionId": item["VersionId"],
                        "IsLatest": True,
                        "Size": len(item["Body"]),
                    }
                    for key, item in sorted(self.client.objects.items())
                    if key.startswith(Prefix)
                ]
            }
        ]


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, dict[str, Any]] = {}

    def get_paginator(self, operation: str) -> FakePaginator:
        return FakePaginator(self, operation)

    def head_object(self, *, Bucket: str, Key: str, **kwargs: Any) -> dict[str, Any]:
        assert Bucket == "bucket"
        item = self.objects.get(Key)
        if item is None:
            raise ClientError(
                {
                    "Error": {"Code": "404"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                },
                "HeadObject",
            )
        if kwargs.get("VersionId") not in {None, item["VersionId"]}:
            raise AssertionError("wrong VersionId")
        return {
            "ContentLength": len(item["Body"]),
            "VersionId": item["VersionId"],
            "ServerSideEncryption": item["ServerSideEncryption"],
            "ChecksumSHA256": item["ChecksumSHA256"],
            "ContentType": item["ContentType"],
            "Metadata": item["Metadata"],
        }

    def put_object(self, **kwargs: Any) -> dict[str, str]:
        key = kwargs["Key"]
        if key in self.objects:
            raise ClientError(
                {
                    "Error": {"Code": "PreconditionFailed"},
                    "ResponseMetadata": {"HTTPStatusCode": 412},
                },
                "PutObject",
            )
        payload = kwargs["Body"].read()
        assert len(payload) == kwargs["ContentLength"]
        self.objects[key] = {
            "Body": payload,
            "VersionId": "version-1",
            "ServerSideEncryption": kwargs["ServerSideEncryption"],
            "ChecksumSHA256": kwargs["ChecksumSHA256"],
            "ContentType": kwargs["ContentType"],
            "Metadata": kwargs["Metadata"],
            "Tags": dict(parse_qsl(kwargs["Tagging"])),
        }
        return {"VersionId": "version-1"}

    def get_object_tagging(self, **kwargs: Any) -> dict[str, Any]:
        item = self.objects[kwargs["Key"]]
        assert kwargs["VersionId"] == item["VersionId"]
        return {
            "TagSet": [
                {"Key": key, "Value": value} for key, value in item["Tags"].items()
            ]
        }

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        item = self.objects[kwargs["Key"]]
        assert kwargs["VersionId"] == item["VersionId"]
        return {
            "Body": io.BytesIO(item["Body"]),
            "VersionId": item["VersionId"],
            "ChecksumSHA256": item["ChecksumSHA256"],
        }


def test_validation_prefix_is_exact_generation_run_namespace() -> None:
    run_id = "a" * 64
    assert validation_run_prefix(run_id) == (
        "s3://__OMNI_TV2V_BUCKET__/validation/"
        "Task_311_causal_video_question_answer_visualization/"
        f"runs/{run_id}/gate-b/"
    )
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        validation_run_prefix("not-a-digest")


def test_create_only_publication_exact_resume_and_reconciliation(
    tmp_path: Path,
) -> None:
    client = FakeS3()
    prefix = "s3://bucket/validation/run/gate-b/payload/"
    assert assert_prefix_empty(client, prefix)["status"] == "PASS_EMPTY"
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fixed prompt", encoding="utf-8")
    arguments = {
        "client": client,
        "path": prompt,
        "prefix": prefix,
        "sample_id": "Task_311_sample_000000000",
        "pipeline_commit": "a" * 40,
        "execution_id": "b" * 64,
        "stage": "Validation",
    }
    created = publish_file_create_only(**arguments)
    assert created["status"] == "CREATED"
    resumed = publish_file_create_only(**arguments)
    assert resumed["status"] == "SKIPPED_EXACT"
    record = {key: value for key, value in created.items() if key != "status"}
    reconciled = reconcile_prefix(
        client,
        prefix=prefix,
        records=[record],
        stage="Validation",
    )
    assert reconciled["object_count"] == 1
    assert reconciled["full_readback_count"] == 1
    prompt.write_text("different prompt", encoding="utf-8")
    with pytest.raises(ValueError, match="head differs"):
        publish_file_create_only(**arguments)
