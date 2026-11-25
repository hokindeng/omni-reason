"""Version-pinned create-only S3 sample transport with bounded scratch space."""

from __future__ import annotations
import hashlib
import re
import tempfile
import shutil
from contextlib import contextmanager
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from .pipeline import FILES, frames, generate, validate_sample

FINAL = "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_488_urban_traffic_flow_nowcasting/"
VALIDATION = re.compile(
    r"^s3://__OMNI_RV2V_BUCKET__/validation/Task_488_urban_traffic_flow_nowcasting/runs/[0-9a-f]{64}/gate-[bc]/$"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse_destination(uri):
    if uri != FINAL and not VALIDATION.fullmatch(uri):
        raise ValueError(
            "destination is not the canonical task Final or a versioned Gate Validation prefix"
        )
    return uri[5:].split("/", 1)


def read_exact(client, bucket, key, version, size, expected_sha):
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version)
    body = response["Body"]
    try:
        data = body.read()
    finally:
        body.close()
    if len(data) != size or sha(data) != expected_sha:
        raise ValueError("S3 full readback mismatch: " + key)
    return data


def object_head(client, bucket, key):
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def put_verified(client, bucket, key, path):
    data = path.read_bytes()
    expected = sha(data)
    head = object_head(client, bucket, key)
    if head:
        if (
            head["ContentLength"] != len(data)
            or head.get("Metadata", {}).get("sha256") != expected
        ):
            raise ValueError("existing S3 payload identity conflict: " + key)
        version = head["VersionId"]
        action = "verified-existing"
    else:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=data,
            IfNoneMatch="*",
            Metadata={"sha256": expected, "task": "Task_488"},
            Tagging="Owner=task-owner&Task=Task_488",
            ContentType={".mp4": "video/mp4", ".png": "image/png", ".json": "application/json"}.get(path.suffix, "text/plain; charset=utf-8"),
        )
        version = response["VersionId"]
        action = "created"
    read_exact(client, bucket, key, version, len(data), expected)
    if object_head(client, bucket, key)["VersionId"] != version:
        raise ValueError("S3 version changed during verification: " + key)
    return {
        "uri": "s3://" + bucket + "/" + key,
        "version_id": version,
        "sha256": expected,
        "bytes": len(data),
        "readback": "PASS",
        "action": action,
    }


@contextmanager
def owned_scratch_directory(scratch):
    directory = Path(tempfile.mkdtemp(prefix=".task488-s3-", dir=scratch))
    try:
        yield directory
    except BaseException:
        # Preserve failed media at this exact task-owned path for diagnosis.
        raise
    else:
        shutil.rmtree(directory)


def generate_to_s3(window, scratch, commit, uri):
    bucket, prefix = parse_destination(uri)
    client = boto3.client("s3", region_name="us-east-1")
    if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise ValueError("versioned S3 destination required")
    sample_prefix = prefix + window["sample_id"] + "/"
    listing = client.list_objects_v2(Bucket=bucket, Prefix=sample_prefix, MaxKeys=len(FILES) + 1)
    keys = {x["Key"] for x in listing.get("Contents", [])}
    expected = {sample_prefix + name for name in FILES}
    if listing.get("IsTruncated") or not keys.issubset(expected):
        raise ValueError("unexpected object in sample destination")
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    # Only this owned temporary sample is removed after complete readback/audit.
    with owned_scratch_directory(scratch) as temp:
        work = Path(temp)
        directory = work / window["sample_id"]
        if keys == expected:
            directory.mkdir()
            receipts = {}
            for name in sorted(FILES):
                key = sample_prefix + name
                head = object_head(client, bucket, key)
                if not head or not head.get("Metadata", {}).get("sha256"):
                    raise ValueError("missing existing payload digest")
                data = read_exact(
                    client,
                    bucket,
                    key,
                    head["VersionId"],
                    head["ContentLength"],
                    head["Metadata"]["sha256"],
                )
                (directory / name).parent.mkdir(parents=True, exist_ok=True)
                (directory / name).write_bytes(data)
                receipts[name] = {
                    "uri": "s3://" + bucket + "/" + key,
                    "version_id": head["VersionId"],
                    "bytes": len(data),
                    "sha256": sha(data),
                    "readback": "PASS",
                    "action": "verified-existing",
                }
            result = validate_sample(directory, window, commit, frames(window))
            for name, receipt in receipts.items():
                if (
                    object_head(client, bucket, sample_prefix + name)["VersionId"]
                    != receipt["version_id"]
                ):
                    raise ValueError("existing sample changed during full validation")
            result.update(action="verified-existing", s3=receipts)
            return result
        result = generate(window, work, commit)
        receipts = {}
        for name in FILES:
            head = object_head(client, bucket, sample_prefix + name)
            if head and (
                head["ContentLength"] != (directory / name).stat().st_size
                or head.get("Metadata", {}).get("sha256")
                != sha((directory / name).read_bytes())
            ):
                raise ValueError("partial sample conflicts before publication: " + name)
        # Metadata is written last. Partial resumes still compare exact bytes before any write.
        for name in [
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "reference/traffic_legend.png",
            "metadata.json",
        ]:
            receipts[name] = put_verified(
                client, bucket, sample_prefix + name, directory / name
            )
        if {
            x["Key"]
            for x in client.list_objects_v2(
                Bucket=bucket, Prefix=sample_prefix, MaxKeys=len(FILES) + 1
            ).get("Contents", [])
        } != expected:
            raise ValueError("post-publication RV2V payload inventory mismatch")
        result.update(action="created-or-completed", s3=receipts)
        return result
