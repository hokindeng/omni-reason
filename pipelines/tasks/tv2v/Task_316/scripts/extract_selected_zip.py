#!/usr/bin/env python3
"""Atomically extract one exact selected-member set from an official Task 316 ZIP."""

import argparse
import hashlib
import json
import os
import stat
import sys
import time
import zipfile
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.plan_object_materialization import SCHEMA as PLAN_SCHEMA  # noqa: E402
from scripts.stream_extract_selected import digest, safe_member  # noqa: E402


SCHEMA = "task316-gigahands-selected-zip-extraction-receipt/1"


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("object materialization plan schema mismatch")
    stored = plan.get("plan_digest")
    unsigned = {key: value for key, value in plan.items() if key != "plan_digest"}
    if stored != digest(unsigned):
        raise ValueError("object materialization plan digest mismatch")
    return plan


def load_member_list(path, archive_record):
    try:
        members = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError("cannot read object member list") from exc
    if not members or members != sorted(set(members)):
        raise ValueError("object member list must be non-empty, sorted, and unique")
    for member in members:
        safe_member(member)
    if (
        len(members) != archive_record["selected_member_count"]
        or digest(members) != archive_record["member_list_digest"]
    ):
        raise ValueError("object member list receipt mismatch")
    return members


def extract(plan, archive_key, output):
    matches = [record for record in plan["archives"] if record["key"] == archive_key]
    if len(matches) != 1:
        raise ValueError(f"expected one object archive record for {archive_key}")
    archive_record = matches[0]
    archive_path = Path(archive_record["path"])
    if (
        archive_path.stat().st_size != archive_record["bytes"]
        or file_sha256(archive_path) != archive_record["sha256"]
    ):
        raise ValueError("object archive identity mismatch during extraction")
    member_list_path = Path(plan["plan_path"]).parent / archive_record["member_list"]
    members = load_member_list(member_list_path, archive_record)

    output = Path(output).resolve()
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite object extraction: {output}")
    partial.mkdir(parents=True)
    started = time.time()
    extracted = []
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = {}
            for info in archive.infolist():
                name = info.filename
                safe_member(name.rstrip("/"))
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(f"object archive contains symlink: {name}")
                if info.is_dir():
                    continue
                if name in infos:
                    raise ValueError(f"duplicate object archive member: {name}")
                infos[name] = info
            if len(infos) != archive_record["zip_file_count"]:
                raise ValueError("object archive file count differs from plan")
            missing = sorted(set(members) - set(infos))
            if missing:
                raise ValueError(f"planned object members are missing: {missing[:5]}")
            for name in members:
                info = infos[name]
                target = partial.joinpath(*safe_member(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                hasher = hashlib.sha256()
                size = 0
                with archive.open(info) as source, target.open("xb") as destination:
                    while True:
                        chunk = source.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        destination.write(chunk)
                        hasher.update(chunk)
                        size += len(chunk)
                if size != info.file_size:
                    raise ValueError(f"extracted object member size mismatch: {name}")
                extracted.append(
                    {
                        "name": name,
                        "size": size,
                        "sha256": hasher.hexdigest(),
                        "crc32": f"{info.CRC:08x}",
                    }
                )
        records_for_plan = [
            {
                "name": item["name"],
                "size": item["size"],
                "compressed_size": infos[item["name"]].compress_size,
                "crc32": item["crc32"],
            }
            for item in extracted
        ]
        if digest(records_for_plan) != archive_record["selected_member_records_digest"]:
            raise ValueError("extracted object member metadata differs from plan")
        receipt = {
            "schema": SCHEMA,
            "object_materialization_plan_digest": plan["plan_digest"],
            "archive_key": archive_key,
            "archive": {
                key: archive_record[key]
                for key in ("filename", "url", "bytes", "sha256", "zip_file_count")
            },
            "member_list": {
                "path": str(member_list_path.resolve()),
                "count": len(members),
                "digest": digest(members),
            },
            "selected_member_count": len(extracted),
            "selected_payload_bytes": sum(item["size"] for item in extracted),
            "selected_members": extracted,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        receipt["receipt_digest"] = digest(receipt)
        (partial / "extraction_receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(partial, output)
        return receipt
    except Exception:
        # A partial directory is intentionally retained for fail-closed diagnosis.
        raise


def run(args):
    plan = load_plan(args.object_materialization_plan)
    plan["plan_path"] = str(args.object_materialization_plan.resolve())
    receipt = extract(plan, args.archive_key, args.output)
    print(json.dumps({key: value for key, value in receipt.items() if key != "selected_members"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--object-materialization-plan", type=Path, required=True)
    parser.add_argument("--archive-key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
