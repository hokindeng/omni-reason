#!/usr/bin/env python3
"""Stream an official tar.gz and atomically retain only planned Task 316 members."""

import argparse
import hashlib
import json
import os
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath


PLAN_SCHEMA = "task316-gigahands-full-materialization-plan/2"
RECEIPT_SCHEMA = "task316-gigahands-selective-extraction-receipt/1"
CHUNK_SIZE = 8 * 1024 * 1024


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def safe_member(name):
    if not isinstance(name, str) or not name:
        raise ValueError("archive member must be a non-empty string")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError(f"unsafe or non-canonical archive member: {name!r}")
    return path


class HashingReader:
    """Hash and count the complete compressed HTTP response."""

    def __init__(self, response):
        self.response = response
        self.sha256 = hashlib.sha256()
        self.byte_count = 0

    def read(self, size=-1):
        chunk = self.response.read(size)
        if chunk:
            self.sha256.update(chunk)
            self.byte_count += len(chunk)
        return chunk


def validate_plan(plan):
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("materialization plan schema mismatch")
    stored_digest = plan.get("plan_digest")
    unsigned = {key: value for key, value in plan.items() if key != "plan_digest"}
    if stored_digest != digest(unsigned):
        raise ValueError("materialization plan digest mismatch")
    if plan.get("source_unit_count") != len(plan.get("source_units", [])):
        raise ValueError("materialization plan source-unit count mismatch")


def wanted_from_plan(path, archive_index):
    with path.open(encoding="utf-8") as handle:
        plan = json.load(handle)
    validate_plan(plan)
    wanted = {}
    for unit in plan["source_units"]:
        selected = unit["selected_rgb"]
        if selected["archive_index"] != archive_index:
            continue
        if selected["sidecar_archive_index"] != archive_index:
            raise ValueError("planned RGB video and sidecar archive indexes differ")
        for name_key, size_key, mtime_key in (
            ("member", "size", "mtime"),
            ("sidecar_member", "sidecar_size", "sidecar_mtime"),
        ):
            name = selected[name_key]
            safe_member(name)
            expected = {"size": selected[size_key], "mtime": selected[mtime_key]}
            if name in wanted:
                raise ValueError(f"duplicate planned archive member: {name}")
            wanted[name] = expected
    receipt = plan["member_list_receipts"][f"rgb_archive_{archive_index}.members.txt"]
    if receipt["count"] != len(wanted) or receipt["digest"] != digest(sorted(wanted)):
        raise ValueError("planned RGB member-list receipt mismatch")
    return wanted, {
        "kind": "materialization-plan",
        "path": str(path),
        "plan_digest": plan["plan_digest"],
        "archive_index": archive_index,
    }


def wanted_from_member_list(path):
    wanted = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            name = line.rstrip("\n")
            if not name:
                raise ValueError(f"blank member-list line {line_number}")
            safe_member(name)
            if name in wanted:
                raise ValueError(f"duplicate member-list entry: {name}")
            wanted[name] = {"size": None, "mtime": None}
    if not wanted:
        raise ValueError("member list is empty")
    return wanted, {
        "kind": "member-list",
        "path": str(path),
        "member_list_digest": digest(sorted(wanted)),
    }


def load_wanted(args):
    if args.materialization_plan is not None:
        return wanted_from_plan(args.materialization_plan, args.archive_index)
    return wanted_from_member_list(args.members_file)


def stream_copy(source, target, expected_size):
    hasher = hashlib.sha256()
    byte_count = 0
    with target.open("xb") as output:
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            output.write(chunk)
            hasher.update(chunk)
            byte_count += len(chunk)
    if byte_count != expected_size:
        raise ValueError(f"extracted byte count {byte_count} != tar size {expected_size}")
    return byte_count, hasher.hexdigest()


def extract(args):
    if args.expected_bytes <= 0:
        raise ValueError("expected compressed byte count must be positive")
    if len(args.expected_sha256) != 64:
        raise ValueError("expected compressed SHA-256 must contain 64 hex characters")
    try:
        int(args.expected_sha256, 16)
    except ValueError as exc:
        raise ValueError("expected compressed SHA-256 is not hexadecimal") from exc

    wanted, selection_receipt = load_wanted(args)
    output_dir = args.output_dir.resolve()
    staging = output_dir.with_name(f".{output_dir.name}.partial")
    if output_dir.exists() or staging.exists():
        raise FileExistsError(f"refusing to overwrite extraction output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(mode=0o700)

    request = urllib.request.Request(
        args.url, headers={"User-Agent": "Task316-selective-extraction/1"}
    )
    started = time.time()
    last_progress = started
    selected = {}
    selected_bytes = 0
    archive_member_count = 0
    with urllib.request.urlopen(request, timeout=args.timeout_seconds) as response:
        status = getattr(response, "status", None)
        if status not in (None, 200):
            raise RuntimeError(f"unexpected HTTP status {status}")
        header_length = response.headers.get("Content-Length")
        if header_length is not None and int(header_length) != args.expected_bytes:
            raise RuntimeError(
                f"Content-Length {header_length} != expected {args.expected_bytes}"
            )
        reader = HashingReader(response)
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                archive_member_count += 1
                name = member.name.removeprefix("./").rstrip("/")
                expected = wanted.get(name)
                if expected is not None:
                    if name in selected:
                        raise ValueError(f"selected member occurs twice in archive: {name}")
                    if not member.isfile():
                        raise ValueError(f"selected archive member is not a regular file: {name}")
                    if expected["size"] is not None and member.size != expected["size"]:
                        raise ValueError(f"selected archive member size mismatch: {name}")
                    if expected["mtime"] is not None and int(member.mtime) != expected["mtime"]:
                        raise ValueError(f"selected archive member mtime mismatch: {name}")
                    relative = safe_member(name)
                    target = staging.joinpath(*relative.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = archive.extractfile(member)
                    if source is None:
                        raise ValueError(f"cannot read selected archive member: {name}")
                    byte_count, sha256 = stream_copy(source, target, member.size)
                    selected[name] = {
                        "name": name,
                        "size": byte_count,
                        "mtime": int(member.mtime),
                        "sha256": sha256,
                    }
                    selected_bytes += byte_count
                now = time.time()
                if now - last_progress >= args.progress_interval_seconds:
                    print(
                        json.dumps(
                            {
                                "archive_members_seen": archive_member_count,
                                "compressed_bytes_seen": reader.byte_count,
                                "selected_members": len(selected),
                                "selected_bytes": selected_bytes,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    last_progress = now
        while reader.read(CHUNK_SIZE):
            pass

    missing = sorted(set(wanted) - set(selected))
    if missing:
        raise ValueError(
            f"archive is missing {len(missing)} selected members; first={missing[0]!r}"
        )
    observed_sha256 = reader.sha256.hexdigest()
    if reader.byte_count != args.expected_bytes:
        raise ValueError(
            f"compressed byte count {reader.byte_count} != expected {args.expected_bytes}"
        )
    if observed_sha256 != args.expected_sha256.lower():
        raise ValueError("compressed archive SHA-256 mismatch")

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "url": args.url,
        "selection": selection_receipt,
        "compressed_expected_bytes": args.expected_bytes,
        "compressed_observed_bytes": reader.byte_count,
        "compressed_expected_sha256": args.expected_sha256.lower(),
        "compressed_observed_sha256": observed_sha256,
        "archive_member_count": archive_member_count,
        "selected_member_count": len(selected),
        "selected_payload_bytes": selected_bytes,
        "selected_members": [selected[name] for name in sorted(selected)],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    receipt["receipt_digest"] = digest(receipt)
    partial_receipt = staging / ".extraction_receipt.json.partial"
    final_receipt = staging / "extraction_receipt.json"
    partial_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(partial_receipt, final_receipt)
    os.replace(staging, output_dir)
    print(
        json.dumps({key: value for key, value in receipt.items() if key != "selected_members"}),
        flush=True,
    )
    return receipt


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--materialization-plan", type=Path)
    selection.add_argument("--members-file", type=Path)
    parser.add_argument("--archive-index", type=int, choices=range(10))
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--progress-interval-seconds", type=int, default=60)
    args = parser.parse_args()
    if (args.materialization_plan is None) != (args.archive_index is None):
        parser.error("--archive-index is required exactly with --materialization-plan")
    if args.timeout_seconds <= 0 or args.progress_interval_seconds <= 0:
        parser.error("timeout and progress interval must be positive")
    return args


if __name__ == "__main__":
    extract(parse_args())
