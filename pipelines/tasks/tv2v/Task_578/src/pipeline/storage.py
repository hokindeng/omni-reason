"""Create-only S3 publication with full versioned readback and crash recovery."""

import json
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit


class StorageError(RuntimeError):
    pass


def aws(*arguments):
    result = subprocess.run(
        ["aws", *arguments, "--output", "json", "--no-cli-pager"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode:
        raise StorageError(result.stderr.strip())
    return json.loads(result.stdout or "{}")


def prefix_parts(prefix):
    uri = urlsplit(prefix)
    if uri.scheme != "s3" or uri.netloc != "__OMNI_TV2V_BUCKET__" or not uri.path.endswith("/"):
        raise ValueError("Expected a __OMNI_TV2V_BUCKET__ S3 prefix ending in slash")
    if any(x in {".", ".."} for x in uri.path.split("/")) or uri.query or uri.fragment:
        raise ValueError("Unsafe S3 prefix")
    return uri.netloc, uri.path.lstrip("/")


def inspect_key(bucket, key):
    try:
        return aws("s3api", "head-object", "--bucket", bucket, "--key", key)
    except StorageError as error:
        # AccessDenied or a transient read failure never means an empty key.
        if "(404)" in str(error) or "(NoSuchKey)" in str(error):
            return None
        raise


def publish_file(path, bucket, key, digest):
    from .pipeline import sha

    path = Path(path)
    before = inspect_key(bucket, key)
    if before is None:
        try:
            aws(
                "s3api",
                "put-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--body",
                str(path),
                "--if-none-match",
                "*",
                "--metadata",
                json.dumps({"sha256": digest}),
            )
        except StorageError as error:
            if "(PreconditionFailed)" not in str(error):
                raise
    head = inspect_key(bucket, key)
    if not head or head.get("ContentLength") != path.stat().st_size:
        raise StorageError("S3 size mismatch; existing objects are never overwritten")
    version = head.get("VersionId")
    if not version or version == "null":
        raise StorageError("A versioned S3 object is required")
    with tempfile.TemporaryDirectory(prefix="humanvid-readback-") as temporary:
        readback = Path(temporary) / "object"
        aws(
            "s3api",
            "get-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--version-id",
            version,
            str(readback),
        )
        if readback.stat().st_size != path.stat().st_size or sha(readback) != digest:
            raise StorageError("Full streamed S3 readback hash mismatch")
    # Detect a concurrent writer while checking this version.
    if inspect_key(bucket, key).get("VersionId") != version:
        raise StorageError("S3 current version changed during readback")
    return {
        "uri": f"s3://{bucket}/{key}",
        "version_id": version,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "etag": head["ETag"],
    }


def publish_sample(directory, prefix, commit):
    from .pipeline import FILES, sha, validate_sample

    record = validate_sample(directory, commit)
    bucket, key_prefix = prefix_parts(prefix)
    identity = f"{record['task']['id']}_{record['task']['name']}"
    if not key_prefix.startswith(
        f"validation/{identity}/runs/"
    ) or not key_prefix.endswith("/gate-b/"):
        raise ValueError("This entry point publishes only task-bound Gate B Validation")
    run_id = key_prefix.removeprefix(f"validation/{identity}/runs/").removesuffix(
        "/gate-b/"
    )
    import re

    if not re.fullmatch(r"[0-9a-f]{64}", run_id):
        raise ValueError("Gate B requires content-addressed generation run identity")
    versioning = aws("s3api", "get-bucket-versioning", "--bucket", bucket)
    if versioning.get("Status") != "Enabled":
        raise StorageError("Bucket versioning is not enabled")
    sample_prefix = key_prefix + directory.name + "/"
    listing = aws(
        "s3api", "list-objects-v2", "--bucket", bucket, "--prefix", sample_prefix
    )
    allowed = {sample_prefix + name for name in FILES}
    if any(item["Key"] not in allowed for item in listing.get("Contents", [])):
        raise StorageError("Unexpected pre-existing S3 sample objects")
    objects = [
        publish_file(
            directory / name, bucket, sample_prefix + name, sha(directory / name)
        )
        for name in sorted(FILES)
    ]
    after = aws(
        "s3api", "list-objects-v2", "--bucket", bucket, "--prefix", sample_prefix
    )
    if {item["Key"] for item in after.get("Contents", [])} != allowed:
        raise StorageError("S3 sample is not an exact four-object set")
    return objects
