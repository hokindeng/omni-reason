#!/usr/bin/env python3
"""Create-only staging for exact Task_277 DSEC or M3ED source objects."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import M3ED_INVENTORY_SHA256
from src.pipeline.inventory import (
    dsec_record_version_id,
    dsec_s3_location,
    load_multisource_bundle,
    sha256_file,
)


def _atomic_destination(destination: Path) -> tuple[Path, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        # Keep the temporary component short enough for deep Windows worktrees.
        # Identity comes from content verification and the create-only destination,
        # not from repeating the destination basename in this transient filename.
        prefix=".raw-",
        suffix=".part",
        dir=destination.parent,
    )
    return Path(name), descriptor


def _native_extended_path(path: Path) -> str:
    """Return an absolute Win32 extended path without changing POSIX behavior."""
    absolute = str(path.resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return "\\\\?\\" + absolute
    return absolute


def _publish(temporary: Path, destination: Path) -> None:
    os.link(
        _native_extended_path(temporary),
        _native_extended_path(destination),
    )
    temporary.unlink()


def _stage_dsec(record: dict, destination: Path, args: argparse.Namespace) -> str:
    if destination.exists():
        if (
            destination.stat().st_size != record["exact_bytes"]
            or sha256_file(destination) != record["sha256"]
        ):
            raise ValueError(f"refusing to overwrite different DSEC Raw: {destination}")
        return "existing-identical"
    temporary, descriptor = _atomic_destination(destination)
    os.close(descriptor)
    try:
        if args.dsec_official_http:
            url = record.get("official_url") or record.get("official_source", {}).get(
                "url"
            )
            if not url:
                raise ValueError("DSEC official URL is missing")
            command = [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "8",
                "--retry-all-errors",
                "--output",
                str(temporary),
                url,
            ]
        else:
            bucket, key = dsec_s3_location(record)
            command = [
                "aws",
                "s3api",
                "get-object",
                "--bucket",
                bucket,
                "--key",
                key,
                "--version-id",
                dsec_record_version_id(record),
                "--region",
                args.region,
            ]
            if args.profile:
                command.extend(["--profile", args.profile])
            command.append(str(temporary))
        subprocess.run(command, check=True)
        if (
            temporary.stat().st_size != record["exact_bytes"]
            or sha256_file(temporary) != record["sha256"]
        ):
            raise ValueError(
                f"staged DSEC verification failed: {record['relative_path']}"
            )
        _publish(temporary, destination)
        return "downloaded-and-verified"
    finally:
        temporary.unlink(missing_ok=True)


def _stage_m3ed(record: dict, destination: Path) -> str:
    identity = record["official_identity"]
    receipt = destination.with_suffix(destination.suffix + ".source-identity.json")
    if destination.exists():
        if (
            destination.stat().st_size != identity["content_length"]
            or not receipt.is_file()
        ):
            raise ValueError(f"refusing incomplete existing M3ED Raw: {destination}")
        receipt_value = json.loads(receipt.read_text(encoding="utf-8"))
        if receipt_value.get("sha256") != sha256_file(destination):
            raise ValueError(f"existing M3ED Raw receipt mismatch: {destination}")
        return "existing-identical"
    temporary, descriptor = _atomic_destination(destination)
    os.close(descriptor)
    try:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "10",
                "--retry-all-errors",
                "--continue-at",
                "-",
                "--output",
                str(temporary),
                identity["url"],
            ],
            check=True,
        )
        if temporary.stat().st_size != identity["content_length"]:
            raise ValueError(
                f"M3ED staged Content-Length mismatch: {record['sequence']}"
            )
        observed_sha = sha256_file(temporary)
        previous_sha = record.get("previous_full_download_sha256")
        if previous_sha and observed_sha != previous_sha:
            raise ValueError(f"M3ED staged SHA-256 mismatch: {record['sequence']}")
        receipt_value = {
            "schema": "task277-m3ed-staged-source-identity/1",
            "source_inventory_sha256": M3ED_INVENTORY_SHA256,
            "url": identity["url"],
            "content_length": identity["content_length"],
            "etag": identity["etag"],
            "last_modified": identity["last_modified"],
            "checksum_crc64nvme": identity["full_object_checksum"]["value_base64"],
            "sha256": observed_sha,
            "status": "PASS",
        }
        receipt_payload = json.dumps(receipt_value, indent=2) + "\n"
        with receipt.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(receipt_payload)
        try:
            _publish(temporary, destination)
        except Exception:
            receipt.unlink(missing_ok=True)
            raise
        return "downloaded-and-verified"
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-a-root", type=Path)
    parser.add_argument("--source", choices=("dsec", "m3ed"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sequence", action="append", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--dsec-official-http", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    bundle = (
        load_multisource_bundle(args.gate_a_root)
        if args.gate_a_root
        else load_multisource_bundle()
    )
    source = bundle.sources[args.source]
    unknown = set(args.sequence) - set(source.raw_by_sequence)
    if unknown:
        raise ValueError(f"unknown {args.source} sequences: {sorted(unknown)}")
    events = []
    for sequence in args.sequence:
        for kind, record in sorted(source.raw_by_sequence[sequence].items()):
            if args.source == "dsec":
                destination = args.output_root / "dsec" / record["relative_path"]
                status = _stage_dsec(record, destination, args)
            else:
                destination = (
                    args.output_root / "m3ed" / sequence / f"{sequence}_data.h5"
                )
                status = _stage_m3ed(record, destination)
            events.append(
                {
                    "source": args.source,
                    "sequence": sequence,
                    "object": kind,
                    "destination": destination.as_posix(),
                    "status": status,
                }
            )
    result = {
        "schema": "task277-multi-source-raw-stage-report/1",
        "source": args.source,
        "sequence_count": len(args.sequence),
        "object_count": len(events),
        "events": events,
        "status": "PASS",
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.exists():
            if args.report.read_text(encoding="utf-8") != payload:
                raise ValueError(
                    f"refusing to overwrite different report: {args.report}"
                )
        else:
            with args.report.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
