#!/usr/bin/env python3
"""Build the complete deterministic REASSEMBLE hama1/hand window inventory."""

import argparse
import bisect
import hashlib
import json
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import h5py

DATA_VERSION = "oh6iy41.yo8eKivF2W4S0eq8O0dTMt3s"


def nearest(values, target):
    index = bisect.bisect_left(values, target)
    if index == 0:
        return 0
    if index == len(values):
        return len(values) - 1
    return index - 1 if target - values[index - 1] <= values[index] - target else index


def extract_member(s3, row, destination):
    offset = row["local_header_offset"]
    header = s3.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=row["zip_key"],
                           VersionId=DATA_VERSION,
                           Range=f"bytes={offset}-{offset + 255}")["Body"].read()
    values = struct.unpack_from("<4s5H3L2H", header, 0)
    if values[0] != b"PK\x03\x04" or values[3] != 8:
        raise ValueError(f"unsupported ZIP member: {row['member']}")
    name_length, extra_length = values[9], values[10]
    if header[30:30 + name_length].decode() != row["member"]:
        raise ValueError(f"ZIP member name drift: {row['member']}")
    data_start = offset + 30 + name_length + extra_length
    data_end = data_start + row["compressed_bytes"] - 1
    body = s3.get_object(Bucket="__OMNI_TV2V_BUCKET__", Key=row["zip_key"],
                         VersionId=DATA_VERSION,
                         Range=f"bytes={data_start}-{data_end}")["Body"]
    inflater = zlib.decompressobj(-15)
    digest = hashlib.sha256()
    written = 0
    with destination.open("wb") as handle:
        while True:
            block = body.read(8 * 1024 * 1024)
            if not block:
                break
            output = inflater.decompress(block)
            handle.write(output); digest.update(output); written += len(output)
        output = inflater.flush(); handle.write(output); digest.update(output); written += len(output)
    if written != row["h5_bytes"]:
        raise ValueError(f"HDF5 size drift: {row['member']}")
    return digest.hexdigest()


def audit_one(row, split, scratch):
    s3 = boto3.client("s3", region_name="us-east-2")
    destination = scratch / f"{Path(row['member']).stem}.h5"
    h5_sha256 = extract_member(s3, row, destination)
    try:
        with h5py.File(destination, "r") as handle:
            for key in ("hama1", "hand", "timestamps/hama1", "timestamps/hand"):
                if key not in handle:
                    return {"member": row["member"], "excluded": "missing_required_view_or_timestamps"}
            input_ts = list(map(float, handle["timestamps/hama1"][()]))
            target_ts = list(map(float, handle["timestamps/hand"][()]))
            if not input_ts or not target_ts:
                return {"member": row["member"], "excluded": "empty_required_timestamps"}
            common_start, common_end = max(input_ts[0], target_ts[0]), min(input_ts[-1], target_ts[-1])
            windows = []
            index = 0
            while common_start + (index + 1) * 4.0 <= common_end + 1e-9:
                start = common_start + index * 4.0
                grid = [start + frame / 15.0 for frame in range(60)]
                input_indices = [nearest(input_ts, value) for value in grid]
                target_indices = [nearest(target_ts, value) for value in grid]
                input_error = max(abs(input_ts[i] - t) for i, t in zip(input_indices, grid))
                target_error = max(abs(target_ts[i] - t) for i, t in zip(target_indices, grid))
                candidate = {"member": row["member"], "h5_bytes": row["h5_bytes"],
                                "h5_sha256": h5_sha256, "split": split, "window_index": index,
                                "time_grid_start_unix": start, "time_grid_end_unix": start + 4.0,
                                "input_indices": input_indices, "target_indices": target_indices,
                                "input_max_alignment_error_seconds": input_error,
                                "target_max_alignment_error_seconds": target_error,
                                "raw_data_zip_version_id": DATA_VERSION}
                if max(input_error, target_error) <= 1.0 / 15.0 + 1e-9:
                    windows.append(candidate)
                index += 1
            return {"member": row["member"], "input_frames": len(input_ts),
                    "target_frames": len(target_ts), "common_seconds": max(0.0, common_end-common_start),
                    "window_count": len(windows), "windows": windows}
    finally:
        destination.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--member-index", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--test-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.member_index.read_text().splitlines() if line]
    train = set(args.train_split.read_text().split()); test = set(args.test_split.read_text().split())
    args.scratch.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for row in rows:
            stem = Path(row["member"]).stem
            split = "train" if stem in train else "test" if stem in test else "unassigned"
            jobs[pool.submit(audit_one, row, split, args.scratch)] = row["member"]
        for future in as_completed(jobs):
            result = future.result(); results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != "windows"}), flush=True)
    results.sort(key=lambda value: value["member"])
    windows = []
    for result in results:
        windows.extend(result.get("windows", []))
    for ordinal, row in enumerate(windows): row["ordinal"] = ordinal
    payload = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode() for row in windows)
    args.output.write_bytes(payload)
    raw_window_count = sum(int(r.get("common_seconds", 0.0) // 4.0) for r in results)
    audit = {"recording_count": len(results), "raw_window_count": raw_window_count,
             "excluded_alignment_window_count": raw_window_count - len(windows),
             "alignment_error_limit_seconds": 1.0 / 15.0,
             "candidate_count": len(windows),
             "excluded_recordings": [r for r in results if r.get("excluded")],
             "unassigned_recordings": [r["member"] for r in results if Path(r["member"]).stem not in train | test],
             "inventory_sha256": hashlib.sha256(payload).hexdigest(),
             "raw_data_zip_version_id": DATA_VERSION}
    args.audit_output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
