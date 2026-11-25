#!/usr/bin/env python3
"""Fetch only hash-pinned runtime members; never install into the repository."""

import argparse
import hashlib
import io
import json
import pathlib
import tarfile
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    a = parser.parse_args()
    task = pathlib.Path(__file__).resolve().parents[1]
    out = a.output.resolve()
    if out.is_relative_to(task.parents[2]):
        raise ValueError("runtime must be outside the code repository")
    lock = json.loads((task / "config/2026-09-08_runtime-lock.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for archive in lock["archives"]:
        if all(
            (out / x["name"]).is_file()
            and hashlib.sha256((out / x["name"]).read_bytes()).hexdigest()
            == x["sha256"]
            for x in archive["files"]
        ):
            continue
        if any((out / x["name"]).exists() for x in archive["files"]):
            raise ValueError("refusing to replace an incomplete or mismatched runtime")
        with urllib.request.urlopen(archive["url"], timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != archive["archive_sha256"]:
            raise ValueError("runtime archive hash mismatch")
        with tarfile.open(fileobj=io.BytesIO(data)) as z:
            for item in archive["files"]:
                member = z.getmember(item["archive_member"])
                if not member.isfile():
                    raise ValueError("unexpected runtime archive entry")
                content = z.extractfile(member).read()
                if (
                    len(content) != item["bytes"]
                    or hashlib.sha256(content).hexdigest() != item["sha256"]
                ):
                    raise ValueError("runtime file integrity failure")
                p = out / item["name"]
                with p.open("xb") as f:
                    f.write(content)
                if p.name in ("ffmpeg", "ffprobe"):
                    p.chmod(0o755)
    print("Pinned runtime verified.")


if __name__ == "__main__":
    main()
