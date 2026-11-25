#!/usr/bin/env python3
"""Stream-scan the legacy KAIST tar and emit a deterministic member index.

The historical S3 object has a ``.zip`` suffix but is an uncompressed GNU tar.
Its image members are not stored in temporal order, so the production reader
must bind frame paths to byte ranges before it can construct video sequences.
"""
from __future__ import annotations

import argparse
import csv
import sys
import tarfile


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write path, data offset, size, and type for every tar member"
    )
    parser.add_argument(
        "--input",
        default="-",
        help="Tar path, or '-' to consume the tar stream from stdin",
    )
    parser.add_argument(
        "--output",
        default="-",
        help="TSV path, or '-' to write the index to stdout",
    )
    return parser.parse_args()


def main() -> None:
    args = arguments()
    source = sys.stdin.buffer if args.input == "-" else open(args.input, "rb")
    destination = (
        sys.stdout
        if args.output == "-"
        else open(args.output, "w", encoding="utf-8", newline="")
    )
    try:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(("path", "offset_data", "size", "type"))
        with tarfile.open(fileobj=source, mode="r|") as archive:
            for member in archive:
                writer.writerow(
                    (
                        member.name,
                        member.offset_data,
                        member.size,
                        member.type.decode("ascii", errors="strict"),
                    )
                )
    finally:
        if source is not sys.stdin.buffer:
            source.close()
        if destination is not sys.stdout:
            destination.close()


if __name__ == "__main__":
    main()
