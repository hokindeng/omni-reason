#!/usr/bin/env python3
"""Hash a local file and reproduce an S3 multipart ETag."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--part-size-mib", type=int, required=True)
    args = parser.parse_args()

    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    part_digests: list[bytes] = []
    size = 0
    with args.path.open("rb") as stream:
        while chunk := stream.read(args.part_size_mib * 1024 * 1024):
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
            part_digests.append(hashlib.md5(chunk, usedforsecurity=False).digest())
    multipart = hashlib.md5(b"".join(part_digests), usedforsecurity=False).hexdigest()
    print(
        json.dumps(
            {
                "path": str(args.path),
                "size": size,
                "md5": md5.hexdigest(),
                "sha256": sha256.hexdigest(),
                "part_size_mib": args.part_size_mib,
                "part_count": len(part_digests),
                "multipart_etag": f"{multipart}-{len(part_digests)}",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
