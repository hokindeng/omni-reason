#!/usr/bin/env python3
"""Install the exact frozen Linux FFmpeg tools from immutable task Raw versions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from urllib.parse import urlparse

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.config import TASK_CONFIG
from src.pipeline.pipeline import file_digest, publish_no_replace, REPOSITORY


def install(output):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("runtime lock supports Linux x86_64 only")
    out = Path(output)
    if out.is_symlink():
        raise ValueError("runtime destination cannot be a symlink")
    out = out.resolve()
    if out.is_relative_to(REPOSITORY):
        raise ValueError("runtime must stay outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    records = TASK_CONFIG["runtime"]["files"]
    if any(not p.name.startswith(".") and p.name not in records for p in out.iterdir()):
        raise ValueError("unexpected runtime destination inventory")
    import boto3
    s3 = boto3.client("s3")
    results = []
    for name, record in records.items():
        destination = out / name
        if destination.is_symlink():
            raise ValueError("runtime file cannot be a symlink")
        if destination.exists():
            if (not destination.is_file() or destination.stat().st_size != record["bytes"]
                    or file_digest(destination) != record["sha256"]):
                raise ValueError("existing runtime mismatch; overwrite refused")
            if name != "LICENSE.txt" and not os.access(destination, os.X_OK):
                raise ValueError("existing runtime lacks executable permission")
            results.append({"name": name, "status": "SKIPPED_VERIFIED"})
            continue
        uri = urlparse(record["uri"])
        if (uri.scheme != "s3" or uri.netloc != "__OMNI_TV2V_BUCKET__"
                or not uri.path.startswith("/raw/taxonomy/Task_504_accident_driver_attention_prediction_data-pipeline/runtime/")):
            raise ValueError("runtime source outside approved namespace")
        response = s3.get_object(Bucket=uri.netloc, Key=uri.path.lstrip("/"),
                                 VersionId=record["version_id"])
        if (response.get("VersionId") != record["version_id"]
                or response["ContentLength"] != record["bytes"]):
            response["Body"].close()
            raise ValueError("runtime response identity mismatch")
        descriptor, temporary = tempfile.mkstemp(prefix="." + name + "-", dir=out)
        digest, count = hashlib.sha256(), 0
        with os.fdopen(descriptor, "wb") as stream, response["Body"] as body:
            for chunk in iter(lambda: body.read(1024 * 1024), b""):
                stream.write(chunk)
                digest.update(chunk)
                count += len(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        if count != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError("runtime payload identity mismatch; partial retained")
        os.chmod(temporary, 0o644 if name == "LICENSE.txt" else 0o755)
        publish_no_replace(Path(temporary), destination)
        results.append({"name": name, "status": "INSTALLED_VERIFIED"})
    return {"directory": str(out), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(TASK_ROOT.parents[3] / "runtime-task504-v1"))
    args = parser.parse_args()
    print(json.dumps(install(args.output), indent=2))


if __name__ == "__main__":
    main()
