#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.git import resolve_clean_commit  # noqa: E402
from src.pipeline.config import REFERENCE_PATH, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.inventory import expand_candidates, load_inventory, sha256_file  # noqa: E402
from src.pipeline.mp4 import probe_mp4  # noqa: E402
from src.pipeline.pipeline import validate_sample  # noqa: E402
from src.pipeline.selection import load_gate_b_selection  # noqa: E402


CORE_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def _file_identity(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _media_identity(path: Path) -> dict[str, Any]:
    probe = probe_mp4(path)
    identity = _file_identity(path)
    return {
        **identity,
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "num_frames": probe["num_frames"],
    }


def _check(identifier: str, summary: str, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": identifier,
        "status": "PASS",
        "summary": summary,
        "evidence": evidence,
    }


def _write_create_only(path: Path, payload: bytes) -> str:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different audit: {path}")
        return "verified-existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise FileExistsError(f"refusing to overwrite different audit: {path}")
            return "verified-existing"
        return "written"
    except Exception:
        raise
    finally:
        temporary.unlink(missing_ok=True)


def build_audit(
    selection_path: Path,
    inventory_path: Path,
    inventory_sha256: str,
    output_root: Path,
    producing_commit: str,
) -> dict[str, Any]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection_record = load_gate_b_selection(selection_path, inventory_sha256)
    candidates = expand_candidates(load_inventory(inventory_path, inventory_sha256))
    ordinals = selection_record["candidate_ordinals"]
    selected = [candidates[ordinal] for ordinal in ordinals]
    expected_ids = [sample["sample_id"] for sample in selection["samples"]]
    observed = sorted(output_root.iterdir(), key=lambda path: path.name)
    observed_ids = [path.name for path in observed]
    if any(not path.is_dir() for path in observed) or observed_ids != sorted(expected_ids):
        raise ValueError("Validation output sample inventory differs from Gate B selection")

    audited_samples = []
    payload_bytes = 0
    for selection_sample, candidate in zip(selection["samples"], selected):
        sample_id = selection_sample["sample_id"]
        directory = output_root / sample_id
        metadata = validate_sample(
            directory,
            expected_commit=producing_commit,
            expected_candidate=candidate,
            decode_media=True,
        )
        prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
        metadata_text = (directory / "metadata.json").read_text(encoding="utf-8")
        files = {name: _file_identity(directory / name) for name in CORE_FILES}
        reference_identity = _file_identity(directory / REFERENCE_PATH)
        references = [
            {
                "path": REFERENCE_PATH,
                "mime_type": "application/json",
                **reference_identity,
                "properties": {},
            }
        ]
        sample_bytes = sum(record["bytes"] for record in files.values())
        sample_bytes += reference_identity["bytes"]
        payload_bytes += sample_bytes
        audited_samples.append(
            {
                "candidate_ordinal": selection_sample["candidate_ordinal"],
                "sample_id": sample_id,
                "strata": selection_sample["strata"],
                "selection_reason": selection_sample["selection_reason"],
                "viewing_cues": selection_sample["viewing_cues"],
                "source": {
                    "dataset": metadata["source"]["dataset"],
                    "sample_id": metadata["source"]["sample_id"],
                    "uri": metadata["source"]["uri"],
                },
                "prompt": prompt,
                "metadata": metadata,
                "metadata_text": metadata_text,
                "files": files,
                "media": {
                    "input": _media_identity(directory / "input_video.mp4"),
                    "target": _media_identity(directory / "target_video.mp4"),
                },
                "references": references,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "automated_checks": [
                    _check(
                        "five-part-contract",
                        "Four core files and the declared camera-pose Reference are exact.",
                        {"core_objects": 4, "reference_objects": 1, "payload_objects": 5},
                    ),
                    _check(
                        "metadata-reference-identity",
                        "Metadata 1.0 and the complete Reference byte identity agree.",
                        {"sample_fingerprint": metadata["identity"]["sample_fingerprint"]},
                    ),
                    _check(
                        "media-source-identity",
                        "Publisher-native Input and Target bytes match the sealed inventory.",
                        {
                            "input_sha256": metadata["optional"]["input_sha256"],
                            "target_sha256": metadata["optional"]["target_sha256"],
                        },
                    ),
                ],
            }
        )

    sample_count = len(audited_samples)
    report = {
        "schema_version": "task290-rv2v-validation-audit/1",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "producing_commit": producing_commit,
        "source_inventory": {
            "sha256": inventory_sha256,
            "scene_count": selection["source_inventory"]["scene_count"],
            "candidate_count": selection["source_inventory"]["candidate_count"],
        },
        "selection": {
            "schema_version": selection["schema_version"],
            "sha256": selection_record["selection_sha256"],
            "candidate_ordinals": ordinals,
        },
        "data": {
            "sample_count": sample_count,
            "core_object_count": sample_count * 4,
            "reference_object_count": sample_count,
            "payload_object_count": sample_count * 5,
            "payload_bytes": payload_bytes,
        },
        "samples": audited_samples,
        "automated_checks": [
            _check(
                "complete-selection",
                "Every frozen Gate B candidate is present exactly once.",
                {"sample_count": sample_count, "candidate_ordinals": ordinals},
            ),
            _check(
                "source-census",
                "The frozen source census and candidate count match the registered selection.",
                {
                    "inventory_sha256": inventory_sha256,
                    "scene_count": selection["source_inventory"]["scene_count"],
                    "candidate_count": selection["source_inventory"]["candidate_count"],
                },
            ),
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commit = resolve_clean_commit(ROOT)
    report = build_audit(
        args.selection,
        args.inventory,
        args.inventory_sha256,
        args.output_dir,
        commit,
    )
    payload = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    status = _write_create_only(args.output, payload)
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "producing_commit": commit,
                **report["data"],
                "audit_sha256": hashlib.sha256(payload).hexdigest(),
                "output": str(args.output),
                "write_status": status,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
