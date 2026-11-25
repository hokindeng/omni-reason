#!/usr/bin/env python3
"""Audit a complete bounded Task 298 generation and seal deterministic inventories."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import validate_metadata  # noqa: E402
from src.pipeline.annotations import load_annotations  # noqa: E402
from src.pipeline.config import TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.inventory import load_candidate_inventory  # noqa: E402
from src.pipeline.video import full_decode, probe_video, unique_frame_hashes  # noqa: E402


REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
SAMPLE_PATTERN = re.compile(rf"{TASK_ID}_{TASK_NAME}_(\d{{9}})")


def parse_ordinals(value: str) -> list[int]:
    path = Path(value)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
            result = [int(item["ordinal"]) for item in payload["samples"]]
        elif isinstance(payload, dict) and isinstance(
            payload.get("retained_record_bindings"), list
        ):
            result = [
                int(item["ordinal"])
                for item in payload["retained_record_bindings"]
            ]
        elif isinstance(payload, list):
            result = [int(item) for item in payload]
        else:
            raise argparse.ArgumentTypeError(
                "ordinal JSON must be a list, selection object, or retained-record audit"
            )
    else:
        try:
            result = [int(item.strip()) for item in value.split(",") if item.strip()]
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "ordinals must be comma-separated integers or a JSON path"
            ) from error
    if not result or len(result) != len(set(result)) or any(item < 0 for item in result):
        raise argparse.ArgumentTypeError("ordinals must be unique nonnegative integers")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def write_create_only(path: Path, value: Any) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite audit artifact: {path}")
    payload = canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def media_facts(path: Path) -> dict[str, Any]:
    full_decode(path)
    probe = probe_video(path)
    return {
        "width": probe.width,
        "height": probe.height,
        "fps": probe.fps,
        "num_frames": probe.num_frames,
        "unique_frame_hashes": unique_frame_hashes(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ordinals", required=True, type=parse_ordinals)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--annotation-manifest", required=True, type=Path)
    parser.add_argument("--candidate-inventory", required=True, type=Path)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--output-inventory", required=True, type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--machine-audit", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("pipeline_commit must be a full lowercase Git SHA")

    annotations = load_annotations(args.annotation_manifest)
    candidates = load_candidate_inventory(args.candidate_inventory)
    candidate_inventory_value = json.loads(
        args.candidate_inventory.read_text(encoding="utf-8")
    )
    if list(candidates) != args.ordinals:
        raise RuntimeError("candidate_inventory_order_differs_from_ordinals")
    expected_ids = [f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}" for ordinal in args.ordinals]
    actual_ids = sorted(path.name for path in args.output_root.iterdir() if path.is_dir())
    if sorted(expected_ids) != actual_ids:
        raise RuntimeError("output_sample_directory_inventory_mismatch")

    objects: list[dict[str, Any]] = []
    source_objects: dict[tuple[str, str], dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    for ordinal, sample_id in zip(args.ordinals, expected_ids):
        match = SAMPLE_PATTERN.fullmatch(sample_id)
        if not match or int(match.group(1)) != ordinal:
            raise RuntimeError(f"sample_id_ordinal_mismatch:{sample_id}")
        sample_root = args.output_root / sample_id
        files = {path.name for path in sample_root.iterdir() if path.is_file()}
        if files != REQUIRED_FILES:
            raise RuntimeError(f"four_file_contract_mismatch:{sample_id}:{sorted(files)}")
        metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=args.pipeline_commit,
            require_1_2=True,
        )
        camera_role = metadata["optional"]["camera_role"]
        source_uuid = metadata["optional"]["source_episode"]["uuid"]
        candidate = candidates[ordinal]
        if (
            source_uuid != candidate.source_uuid
            or camera_role != candidate.camera_role
            or metadata["source"]["sample_id"]
            != f"{candidate.source_uuid}:{candidate.camera_role}"
            or metadata["optional"]["raw_objects"] != candidate.raw_objects
        ):
            raise RuntimeError(f"candidate_inventory_binding_mismatch:{sample_id}")
        annotation = annotations.get((source_uuid, camera_role))
        if annotation is None:
            raise RuntimeError(f"annotation_missing:{sample_id}")
        observed_annotation = metadata["optional"]["video_annotation"]
        expected_annotation = {
            "record_digest": annotation["annotation_record_digest"],
            "action_steps": annotation["action_steps"],
            "quality": annotation["quality"],
            "video_frame_count": annotation["video_frame_count"],
            "frame_evidence": annotation["frame_evidence"],
        }
        if observed_annotation != expected_annotation:
            raise RuntimeError(f"annotation_binding_mismatch:{sample_id}")
        prompt = (sample_root / "prompt.txt").read_text(encoding="utf-8")
        if prompt != metadata["optional"]["prompt"] + "\n":
            raise RuntimeError(f"prompt_binding_mismatch:{sample_id}")

        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise RuntimeError(f"duplicate_sample_fingerprint:{sample_id}")
        fingerprints.add(fingerprint)

        media: dict[str, dict[str, Any]] = {}
        for role, filename in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
            facts = media_facts(sample_root / filename)
            declared = metadata["media"][role]
            if (
                facts["width"] != declared["width"]
                or facts["height"] != declared["height"]
                or facts["num_frames"] != declared["num_frames"]
                or abs(facts["fps"] - declared["fps"]) >= 0.02
            ):
                raise RuntimeError(f"media_metadata_mismatch:{sample_id}:{role}")
            minimum_unique = 2 if role == "input" else 3
            if facts["unique_frame_hashes"] < minimum_unique:
                raise RuntimeError(f"effectively_frozen_media:{sample_id}:{role}")
            media[role] = facts
        window = metadata["optional"]["source_window"]
        if (
            media["input"]["num_frames"] != 60
            or media["target"]["num_frames"] < 120
            or window["input_start_frame"] != 0
            or window["input_end_frame_exclusive"] != 60
            or window["target_start_frame"] != 60
            or window["target_end_frame_exclusive"] - 60
            != media["target"]["num_frames"]
        ):
            raise RuntimeError(f"temporal_contract_mismatch:{sample_id}")

        for filename in sorted(REQUIRED_FILES):
            path = sample_root / filename
            objects.append(
                {
                    "bytes": path.stat().st_size,
                    "path": f"{sample_id}/{filename}",
                    "sha256": sha256_file(path),
                }
            )
        for role, identity in metadata["optional"]["raw_objects"].items():
            key = (identity["uri"], identity["version_id"])
            value = {
                "bytes": int(identity["bytes"]),
                "etag": identity["etag"],
                "role": role,
                "uri": identity["uri"],
                "version_id": identity["version_id"],
            }
            existing = source_objects.get(key)
            if existing is not None and existing != value:
                raise RuntimeError(f"source_identity_conflict:{sample_id}:{role}")
            source_objects[key] = value
        samples.append(
            {
                "ordinal": ordinal,
                "sample_id": sample_id,
                "source_sample_id": metadata["source"]["sample_id"],
                "lab": metadata["optional"]["source_episode"]["lab"],
                "camera_role": camera_role,
                "prompt": metadata["optional"]["prompt"],
                "fingerprint": fingerprint,
                "annotation_record_digest": annotation["annotation_record_digest"],
                "media": media,
            }
        )

    objects.sort(key=lambda item: item["path"])
    sources = sorted(source_objects.values(), key=lambda item: (item["uri"], item["version_id"]))
    output_inventory = {
        "schema": "tv2v-output-inventory/1",
        "task_id": TASK_ID,
        "pipeline_commit": args.pipeline_commit,
        "sample_count": len(samples),
        "payload_object_count": len(objects),
        "payload_bytes": sum(item["bytes"] for item in objects),
        "objects": objects,
    }
    source_inventory = {
        "schema": "tv2v-source-inventory/1",
        "task_id": TASK_ID,
        "pipeline_commit": args.pipeline_commit,
        "object_count": len(sources),
        "payload_bytes": sum(item["bytes"] for item in sources),
        "objects": sources,
    }
    machine_audit = {
        "schema": "task298-formal-machine-audit/4",
        "pipeline_commit": args.pipeline_commit,
        "sample_count": len(samples),
        "payload_object_count": len(objects),
        "payload_bytes": output_inventory["payload_bytes"],
        "source_object_count": len(sources),
        "source_bytes": source_inventory["payload_bytes"],
        "unique_fingerprints": len(fingerprints),
        "full_decode_videos": len(samples) * 2,
        "candidate_inventory_digest": candidate_inventory_value["inventory_digest"],
        "samples": samples,
        "status": "PASS",
    }
    receipts = {
        "output_inventory": write_create_only(args.output_inventory, output_inventory),
        "source_inventory": write_create_only(args.source_inventory, source_inventory),
        "machine_audit": write_create_only(args.machine_audit, machine_audit),
    }
    print(json.dumps({"status": "PASS", **receipts}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
