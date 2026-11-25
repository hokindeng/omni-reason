"""Materialize selected episode prefixes from immutable packed Raw shards, without bulk media."""

import argparse
import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stream_intake import HashReader, stream_records

from src.pipeline.config import digest, read_json
from src.pipeline.source import feature_bytes, feature_int, sha256_file


def write_or_verify(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("existing cache identity mismatch: " + str(path))
        return
    with path.open("xb") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--raw-publication", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sample-ids", nargs="+", required=True)
    args = p.parse_args()
    manifest = read_json(args.manifest)
    raw = json.loads(args.raw_publication.read_text())
    if (
        digest(manifest["rows"]) != manifest["candidate_digest"]
        or raw["candidate_digest"] != manifest["candidate_digest"]
    ):
        raise ValueError("population binding mismatch")
    if (
        raw["schema"] != "task486-raw-publication/2"
        or not raw["every_version_full_readback"]
    ):
        raise ValueError("expanded verified Raw required")
    lookup = {r["sample_id"]: r for r in manifest["rows"]}
    if len(set(args.sample_ids)) != len(args.sample_ids) or not set(
        args.sample_ids
    ) <= set(lookup):
        raise ValueError("invalid sample selection")
    episodes = {}
    for sample_id in args.sample_ids:
        row = lookup[sample_id]
        if (
            row["episode_id"] not in episodes
            or row["step_id"] > episodes[row["episode_id"]]["step_id"]
        ):
            episodes[row["episode_id"]] = row
    needs = collections.defaultdict(dict)
    for eid, row in episodes.items():
        for h in row["history_records"]:
            needs[h["source_shard"]][(eid, h["step_id"])] = h
    packs = {r["source_shard"]: r for r in raw["objects"] if r.get("source_shard")}
    if not set(needs) <= set(packs):
        raise ValueError("required source is absent from Raw")
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "selected-episodes"
    fragments = args.output / ".record-fragments"
    destination.mkdir(exist_ok=True)
    fragments.mkdir(exist_ok=True)
    plan = {
        "schema": "task486-source-cache-plan/2",
        "candidate_digest": manifest["candidate_digest"],
        "sample_ids": sorted(args.sample_ids),
        "sources": [packs[k] for k in sorted(needs)],
    }
    encoded = (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()
    write_or_verify(args.output / "cache-plan.json", encoded)
    s3 = boto3.client("s3", region_name="us-east-1")
    for name in sorted(needs):
        item = packs[name]
        response = s3.get_object(
            Bucket=item["bucket"], Key=item["key"], VersionId=item["version_id"]
        )
        if response.get("VersionId") != item["version_id"]:
            raise ValueError("Raw version drift")
        found = set()
        with response["Body"] as body:
            stream = HashReader(body)
            for features, wire in stream_records(stream, with_frame=True):
                eid = feature_bytes(features, "episode_id").decode()
                step = feature_int(features, "step_id")
                identity = (eid, step)
                if identity not in needs[name]:
                    continue
                if identity in found:
                    raise ValueError("duplicate packed history record")
                found.add(identity)
                if (
                    hashlib.sha256(feature_bytes(features, "image/encoded")).hexdigest()
                    != needs[name][identity]["image_sha256"]
                ):
                    raise ValueError("packed screenshot identity mismatch")
                if (
                    feature_bytes(features, "goal_info").decode()
                    != episodes[eid]["instruction"]
                ):
                    raise ValueError("packed instruction mismatch")
                encoded = gzip.compress(wire, compresslevel=6, mtime=0)
                write_or_verify(fragments / (eid + "-" + str(step) + ".gz"), encoded)
            if stream.read(1):
                raise ValueError("unconsumed packed source")
        if (
            stream.size != item["bytes"]
            or stream.sha.hexdigest() != item["sha256"]
            or found != set(needs[name])
        ):
            raise ValueError("Raw full readback or record inventory mismatch")
        print("MATERIALIZED_SOURCE", name, len(found), "records", flush=True)
    output_receipts = []
    for eid in sorted(episodes):
        row = episodes[eid]
        h = hashlib.sha256()
        size = 0
        parts = [
            fragments / (eid + "-" + str(step) + ".gz")
            for step in range(row["step_id"] + 1)
        ]
        for part in parts:
            data = part.read_bytes()
            h.update(data)
            size += len(data)
        path = destination / (eid + ".tfrecord.gz")
        if path.exists():
            if path.stat().st_size != size or sha256_file(path) != h.hexdigest():
                raise ValueError("existing episode cache differs")
        else:
            with path.open("xb") as f:
                for part in parts:
                    f.write(part.read_bytes())
        sources = [
            packs[k]
            for k in sorted({x["source_shard"] for x in row["history_records"]})
        ]
        receipt = {
            "schema": "task486-selected-episode-cache/2",
            "episode_id": eid,
            "candidate_digest": manifest["candidate_digest"],
            "record_count": row["step_id"] + 1,
            "bytes": size,
            "sha256": h.hexdigest(),
            "sources": sources,
        }
        write_or_verify(
            path.with_name(path.name + ".receipt.json"),
            (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode(),
        )
        output_receipts.append(receipt)
    report = {
        "schema": "task486-source-cache-audit/2",
        "status": "PASS",
        "candidate_digest": manifest["candidate_digest"],
        "episode_count": len(output_receipts),
        "sample_ids": sorted(args.sample_ids),
        "all_versions_full_readback": True,
        "episodes": output_receipts,
    }
    write_or_verify(
        args.output / "cache-audit.json",
        (json.dumps(report, sort_keys=True, indent=2) + "\n").encode(),
    )
    print(
        "SOURCE_CACHE_PASS",
        len(output_receipts),
        "episodes",
        len(args.sample_ids),
        "samples",
        flush=True,
    )


if __name__ == "__main__":
    main()
