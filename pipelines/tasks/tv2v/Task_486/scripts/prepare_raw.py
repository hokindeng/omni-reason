"""Retain exact original TFRecord frames for selected histories; exclude other episodes."""

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.config import audit_population, digest
from src.pipeline.source import feature_bytes, feature_int, records, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = manifest["rows"]
    if digest(rows) != manifest["candidate_digest"]:
        raise ValueError("manifest digest mismatch")
    audit_population(rows)
    by_shard = collections.defaultdict(dict)
    for row in rows:
        if not re.fullmatch(r"[0-9]+", row["episode_id"]):
            raise ValueError("unsafe episode ID")
        for h in row["history_records"]:
            by_shard[h["source_shard"]][h["record_index"]] = (
                row["episode_id"],
                h["step_id"],
            )
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / "selected-episodes"
    destination.mkdir()
    receipts = []
    for key, indices in sorted(by_shard.items()):
        parts = key.split("/")
        source = args.source_root / parts[1] / parts[2]
        source_receipt = json.loads(
            source.with_name(source.name + ".receipt.json").read_text()
        )
        if sha256_file(source) != source_receipt["sha256"]:
            raise ValueError("source changed")
        handles = {}
        episode_indices = collections.defaultdict(list)
        episode_steps = collections.defaultdict(list)
        try:
            for index, (features, original_frame) in enumerate(
                records(source, with_frame=True)
            ):
                if index not in indices:
                    continue
                eid, step = indices[index]
                if (
                    feature_bytes(features, "episode_id").decode() != eid
                    or feature_int(features, "step_id") != step
                ):
                    raise ValueError("source index mismatch")
                if eid not in handles:
                    file = (destination / (eid + ".tfrecord.gz.partial")).open("xb")
                    handles[eid] = (
                        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0),
                        file,
                    )
                handles[eid][0].write(original_frame)
                episode_indices[eid].append(index)
                episode_steps[eid].append(step)
        finally:
            for gz, file in handles.values():
                gz.close()
                file.close()
        for eid in sorted(handles):
            if episode_steps[eid] != list(range(max(episode_steps[eid]) + 1)):
                raise ValueError("retained history not contiguous")
            partial = destination / (eid + ".tfrecord.gz.partial")
            path = destination / (eid + ".tfrecord.gz")
            partial.rename(path)
            receipt = {
                "schema": "task486-retained-episode/1",
                "episode_id": eid,
                "source_shard": key,
                "source_generation": source_receipt["generation"],
                "source_sha256": source_receipt["sha256"],
                "original_record_indices": episode_indices[eid],
                "record_count": len(episode_indices[eid]),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "relative_path": "selected-episodes/" + path.name,
            }
            path.with_name(path.name + ".receipt.json").write_text(
                json.dumps(receipt, sort_keys=True, indent=2) + "\n"
            )
            receipts.append(receipt)
        print("PACKED", key, "episodes", len(receipts), flush=True)
    result = {
        "schema": "task486-retained-source-inventory/1",
        "candidate_digest": manifest["candidate_digest"],
        "objects": receipts,
        "raw_record_transform": "exact original TFRecord frame bytes; deterministic GZIP re-container",
        "excluded_source_episodes_not_retained": True,
    }
    (args.output / "retained-source-inventory.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )
    print("RAW_PREPARED", len(receipts), sum(r["bytes"] for r in receipts), flush=True)


if __name__ == "__main__":
    main()
