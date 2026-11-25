#!/usr/bin/env python3
"""Complete resumable readback audit for Task264 canonical Final."""

from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from core.base import validate_metadata  # noqa: E402
from package_validation import PROMPT, probe  # noqa: E402

NAMES = ("input_video.mp4", "metadata.json", "prompt.txt", "target_video.mp4")
TASK = "Task_264_robot_masked_action_visualization"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def s3parts(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(uri)
    return parsed.netloc, parsed.path.strip("/")


def aws_json(args: list[str]) -> dict[str, Any]:
    result = subprocess.run(
        ["aws", *args, "--region", "us-east-2", "--output", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout or "{}")


def metadata_media(file_name: str, observed: dict[str, Any]) -> dict[str, Any]:
    return {"file": file_name, **observed}


def inventory_record(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": item["Key"],
        "version_id": item["VersionId"],
        "etag": str(item["ETag"]).strip('"'),
        "bytes": int(item["Size"]),
    }


def validate_resumed_summary(
    summary: dict[str, Any],
    *,
    sample_id: str,
    expected_source_id: str,
    files: dict[str, dict[str, Any]],
) -> None:
    if (
        summary.get("sample_id") != sample_id
        or summary.get("source_sample_id") != expected_source_id
        or not summary.get("sample_fingerprint")
    ):
        raise RuntimeError(f"stale audit checkpoint identity: {sample_id}")
    expected = sorted(
        (inventory_record(files[name]) for name in NAMES), key=lambda item: item["key"]
    )
    observed = sorted(
        (
            {key: item[key] for key in ("key", "version_id", "etag", "bytes")}
            for item in summary.get("objects", [])
        ),
        key=lambda item: item["key"],
    )
    if observed != expected:
        raise RuntimeError(f"stale audit checkpoint inventory: {sample_id}")


def current_inventory(bucket: str, prefix: str) -> list[dict[str, Any]]:
    record = aws_json(
        [
            "s3api",
            "list-object-versions",
            "--bucket",
            bucket,
            "--prefix",
            prefix.rstrip("/") + "/",
        ]
    )
    latest_deletes = [
        item for item in record.get("DeleteMarkers", []) if item.get("IsLatest")
    ]
    if latest_deletes:
        raise RuntimeError(f"latest delete markers under Final: {len(latest_deletes)}")
    return sorted(
        (item for item in record.get("Versions", []) if item.get("IsLatest")),
        key=lambda item: item["Key"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--disposition-manifest", type=Path, required=True)
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--expected-count", type=int, default=3884)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"create-only output collision: {args.output}")
    selection = json.loads(args.selection.read_text())
    episodes = selection["episodes"]
    if len(episodes) != args.expected_count:
        raise RuntimeError("selection count drift")
    disposition = json.loads(args.disposition_manifest.read_text())
    entries = disposition.get("entries")
    if (
        disposition.get("schema_version")
        != "task264-full-disposition-manifest/1"
        or disposition.get("state") != "complete"
        or disposition.get("producing_commit") != args.expected_commit
        or disposition.get("selection_sha256") != sha256(args.selection)
        or disposition.get("candidate_count") != len(episodes)
        or not isinstance(entries, list)
        or len(entries) != len(episodes)
    ):
        raise RuntimeError("disposition manifest identity drift")
    if [entry.get("selection_index") for entry in entries] != list(
        range(len(episodes))
    ):
        raise RuntimeError("disposition manifest index drift")
    delivered_entries = [
        entry for entry in entries if entry.get("disposition") == "delivered"
    ]
    excluded_entries = [
        entry
        for entry in entries
        if entry.get("disposition") == "excluded_machine_quality"
    ]
    if (
        len(delivered_entries) != disposition.get("delivered_count")
        or len(excluded_entries) != disposition.get("excluded_count")
        or len(delivered_entries) + len(excluded_entries) != len(episodes)
    ):
        raise RuntimeError("disposition manifest count drift")
    for entry, episode in zip(entries, episodes):
        index = int(entry["selection_index"])
        if (
            entry.get("sample_id") != f"{TASK}_{index:09d}"
            or entry.get("source_episode_id") != episode["episode_id"]
            or not entry.get("receipt_sha256")
        ):
            raise RuntimeError(f"disposition binding drift: {index}")
    bucket, prefix = s3parts(args.prefix)
    versions = current_inventory(bucket, prefix)
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    unexpected = []
    stem = prefix.rstrip("/") + "/samples/"
    for item in versions:
        key = item["Key"]
        relative = key[len(stem) :] if key.startswith(stem) else ""
        parts = relative.split("/")
        if len(parts) != 2 or parts[1] not in NAMES:
            unexpected.append(key)
            continue
        by_sample.setdefault(parts[0], {})[parts[1]] = item
    expected_ids = [entry["sample_id"] for entry in delivered_entries]
    if unexpected or sorted(by_sample) != expected_ids:
        raise RuntimeError(
            f"Final inventory mismatch unexpected={len(unexpected)} samples={len(by_sample)}"
        )
    partial = {
        sample_id: sorted(files)
        for sample_id, files in by_sample.items()
        if set(files) != set(NAMES)
    }
    if partial:
        raise RuntimeError(f"partial canonical samples: {len(partial)}")

    fingerprints = set()
    source_ids = set()
    summaries = []
    total_bytes = 0
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task264-full-audit-") as temporary:
        scratch = Path(temporary)
        for entry in delivered_entries:
            index = int(entry["selection_index"])
            sample_id = entry["sample_id"]
            checkpoint = args.checkpoint_dir / f"{sample_id}.json"
            if checkpoint.exists():
                summary = json.loads(checkpoint.read_text())
                validate_resumed_summary(
                    summary,
                    sample_id=sample_id,
                    expected_source_id=episodes[index]["episode_id"],
                    files=by_sample[sample_id],
                )
                summaries.append(summary)
                fingerprints.add(summary["sample_fingerprint"])
                source_ids.add(summary["source_sample_id"])
                total_bytes += summary["bytes"]
                continue
            sample = scratch / sample_id
            sample.mkdir()
            object_records = []
            for filename in NAMES:
                item = by_sample[sample_id][filename]
                path = sample / filename
                aws_json(
                    [
                        "s3api",
                        "get-object",
                        "--bucket",
                        bucket,
                        "--key",
                        item["Key"],
                        "--version-id",
                        item["VersionId"],
                        str(path),
                    ]
                )
                object_records.append(
                    {
                        "key": item["Key"],
                        "version_id": item["VersionId"],
                        "etag": str(item["ETag"]).strip('"'),
                        "bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
            if (sample / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
                raise RuntimeError(f"prompt drift: {sample_id}")
            metadata = json.loads((sample / "metadata.json").read_text())
            validate_metadata(
                metadata,
                sample_id=sample_id,
                expected_commit=args.expected_commit,
                require_1_2=True,
            )
            if metadata["source"]["split"] != "full-eligible-droid-1.0.1":
                raise RuntimeError(f"source split drift: {sample_id}")
            if (
                int(metadata["optional"]["selection_index"]) != index
                or metadata["source"]["sample_id"] != episodes[index]["episode_id"]
            ):
                raise RuntimeError(f"selection binding drift: {sample_id}")
            input_media = probe(sample / "input_video.mp4")
            target_media = probe(sample / "target_video.mp4")
            if (
                input_media != target_media
                or metadata_media("input_video.mp4", input_media)
                != metadata["media"]["input"]
                or metadata_media("target_video.mp4", target_media)
                != metadata["media"]["target"]
            ):
                raise RuntimeError(f"media/metadata mismatch: {sample_id}")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(sample / "input_video.mp4"),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(sample / "target_video.mp4"),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            fingerprint = metadata["identity"]["sample_fingerprint"]
            source_id = metadata["source"]["sample_id"]
            if fingerprint in fingerprints or source_id in source_ids:
                raise RuntimeError(f"duplicate identity: {sample_id}")
            summary = {
                "sample_id": sample_id,
                "source_sample_id": source_id,
                "sample_fingerprint": fingerprint,
                "frames": input_media["num_frames"],
                "bytes": sum(item["bytes"] for item in object_records),
                "objects": object_records,
            }
            atomic_json(checkpoint, summary)
            summaries.append(summary)
            fingerprints.add(fingerprint)
            source_ids.add(source_id)
            total_bytes += summary["bytes"]
            shutil.rmtree(sample)
            print(
                json.dumps(
                    {"event": "sample_audited", "index": index, "sample_id": sample_id}
                ),
                flush=True,
            )
    report = {
        "schema_version": "task264-full-readback/1",
        "status": "PASS",
        "task": TASK,
        "producing_commit": args.expected_commit,
        "prefix": args.prefix.rstrip("/") + "/",
        "selection_sha256": sha256(args.selection),
        "disposition_manifest_sha256": sha256(args.disposition_manifest),
        "candidate_count": len(episodes),
        "sample_count": len(summaries),
        "excluded_count": len(excluded_entries),
        "payload_object_count": len(versions),
        "payload_bytes": total_bytes,
        "unique_source_count": len(source_ids),
        "unique_fingerprint_count": len(fingerprints),
        "complete_readback": True,
        "samples": summaries,
    }
    atomic_json(args.output, report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "producing_commit",
                    "candidate_count",
                    "sample_count",
                    "excluded_count",
                    "payload_object_count",
                    "payload_bytes",
                    "unique_source_count",
                    "unique_fingerprint_count",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
