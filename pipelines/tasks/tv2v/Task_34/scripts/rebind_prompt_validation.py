#!/usr/bin/env python3
"""Rebind validated Gate B samples after a semantics-preserving Prompt change."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
REQUIRED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value: dict[str, Any], digest_field: str) -> str:
    payload = {key: item for key, item in value.items() if key != digest_field}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sample_fingerprint(metadata: dict[str, Any]) -> str:
    identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    encoded = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clean_commit() -> str:
    status = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    if status.stdout:
        raise ValueError("Prompt rebind requires a clean producing checkout")
    commit = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("producing commit is not a full lowercase Git SHA")
    return commit


def load_config():
    path = TASK_ROOT / "src" / "pipeline" / "config.py"
    spec = importlib.util.spec_from_file_location("task34_prompt_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load Task 34 config")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_file(record: dict[str, Any], filename: str) -> dict[str, Any]:
    files = record.get("files")
    if not isinstance(files, dict) or filename not in files:
        raise ValueError(f"source evidence omits {filename}")
    value = files[filename]
    if not isinstance(value, dict):
        raise ValueError(f"source evidence {filename} record is invalid")
    return value


def verify_source_media(
    sample: dict[str, Any],
    source_dir: Path,
    filename: str,
) -> Path:
    source = source_dir / filename
    expected = expected_file(sample, filename)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.stat().st_size != expected["bytes"]:
        raise ValueError(f"{sample['sample_id']} {filename} byte count differs")
    if sha256_file(source) != expected["sha256"]:
        raise ValueError(f"{sample['sample_id']} {filename} SHA-256 differs")
    return source


def metadata_bytes(
    sample: dict[str, Any],
    *,
    producing_commit: str,
    pipeline_version: str,
) -> bytes:
    metadata = copy.deepcopy(sample.get("metadata"))
    if not isinstance(metadata, dict):
        raise ValueError(f"{sample['sample_id']} metadata is missing")
    source_text = sample.get("metadata_text")
    if not isinstance(source_text, str) or json.loads(source_text) != metadata:
        raise ValueError(f"{sample['sample_id']} metadata text/object differ")
    original_fingerprint = metadata.get("identity", {}).get("sample_fingerprint")
    metadata["pipeline"]["version"] = pipeline_version
    metadata["pipeline"]["commit"] = producing_commit
    rebound_fingerprint = sample_fingerprint(metadata)
    if original_fingerprint != rebound_fingerprint:
        raise ValueError(
            f"{sample['sample_id']} stable sample fingerprint changed during Prompt rebind"
        )
    metadata["identity"] = {"sample_fingerprint": rebound_fingerprint}
    return (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def file_record(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-evidence", type=Path, required=True)
    parser.add_argument("--source-media-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-inventory", type=Path, required=True)
    args = parser.parse_args()

    if args.output_root.exists():
        raise FileExistsError(f"output root already exists: {args.output_root}")
    if args.output_inventory.exists():
        raise FileExistsError(f"inventory already exists: {args.output_inventory}")

    evidence = json.loads(args.source_evidence.read_text(encoding="utf-8"))
    if evidence.get("task", {}).get("id") != "Task_34" or evidence.get("stage") != "gate-b":
        raise ValueError("source evidence is not Task 34 Gate B")
    if canonical_digest(evidence, "evidence_digest") != evidence.get("evidence_digest"):
        raise ValueError("source evidence digest is invalid")

    config = load_config()
    producing_commit = clean_commit()
    prompt_payload = (config.PROMPT.strip() + "\n").encode("utf-8")
    old_prompts = {sample.get("prompt") for sample in evidence.get("samples", [])}
    if len(old_prompts) != 1 or config.PROMPT in old_prompts:
        raise ValueError("source evidence does not contain one different prior Prompt")

    args.output_root.mkdir(parents=True, exist_ok=False)
    sample_records: list[dict[str, Any]] = []
    for sample in evidence.get("samples", []):
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str):
            raise ValueError("source evidence sample ID is invalid")
        source_dir = args.source_media_root / sample_id
        destination = args.output_root / sample_id
        destination.mkdir()

        media_unchanged = True
        for filename in ("input_video.mp4", "target_video.mp4"):
            source = verify_source_media(sample, source_dir, filename)
            destination_file = destination / filename
            shutil.copyfile(source, destination_file)
            if file_record(destination_file) != expected_file(sample, filename):
                media_unchanged = False
        if not media_unchanged:
            raise ValueError(f"{sample_id} media changed during Prompt rebind")

        (destination / "prompt.txt").write_bytes(prompt_payload)
        (destination / "metadata.json").write_bytes(
            metadata_bytes(
                sample,
                producing_commit=producing_commit,
                pipeline_version=config.PIPELINE_VERSION,
            )
        )
        actual = {path.name for path in destination.iterdir() if path.is_file()}
        if actual != set(REQUIRED_FILES):
            raise ValueError(f"{sample_id} does not contain exactly four files")
        sample_records.append(
            {
                "sample_id": sample_id,
                "source_sample_id": sample["metadata"]["source"]["sample_id"],
                "files": {
                    filename: file_record(destination / filename)
                    for filename in REQUIRED_FILES
                },
                "input_target_media_unchanged": True,
            }
        )

    payload_bytes = sum(
        record["bytes"]
        for sample in sample_records
        for record in sample["files"].values()
    )
    inventory = {
        "schema_version": "task34-prompt-delta-rebind/1",
        "task_id": "Task_34",
        "stage": "gate-b",
        "source_evidence_digest": evidence["evidence_digest"],
        "source_generation_run_id": evidence["generation_run"]["generation_run_id"],
        "producing_commit": producing_commit,
        "pipeline_version": config.PIPELINE_VERSION,
        "prompt_sha256": hashlib.sha256(prompt_payload).hexdigest(),
        "sample_count": len(sample_records),
        "payload_object_count": len(sample_records) * len(REQUIRED_FILES),
        "payload_bytes": payload_bytes,
        "input_target_media_unchanged": True,
        "samples": sample_records,
    }
    inventory["inventory_digest"] = canonical_digest(inventory, "inventory_digest")
    args.output_inventory.parent.mkdir(parents=True, exist_ok=True)
    args.output_inventory.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "PASS",
        "producing_commit": producing_commit,
        "prompt_sha256": inventory["prompt_sha256"],
        "sample_count": inventory["sample_count"],
        "payload_object_count": inventory["payload_object_count"],
        "payload_bytes": inventory["payload_bytes"],
        "inventory_digest": inventory["inventory_digest"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
