#!/usr/bin/env python3
"""Generate deterministic four-file Task 316 samples from a sealed inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import (  # noqa: E402
    TaskSample,
    compute_sample_fingerprint,
    probe_video,
    validate_sample,
    write_sample,
)
from src.pipeline.camera import read_gigahands_calibrations  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CONTACT_POLICY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_FROZEN,
    PROMPT_TEXT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.inventory import (  # noqa: E402
    INVENTORY_SCHEMA,
    canonical_digest,
    validate_candidate_identity_order,
    validate_selection_coverage,
)
from src.pipeline.mano import (  # noqa: E402
    MANO_MODEL_SHA256,
    load_pinned_easymocap_mano_models,
)
from src.pipeline.media import encode_aligned_pair  # noqa: E402
from src.pipeline.sequence import prepare_sequence  # noqa: E402
from src.pipeline.source import bind_explicit_same_view_source  # noqa: E402


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SAMPLE_AUDIT_SCHEMA = "task316-formal-sample-generation-audit/1"
RUN_AUDIT_SCHEMA = "task316-formal-generation-audit/1"
SELECTION_SCHEMA = "task316-gate-b-selection/1"


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse JSON: {path}") from exc


def verify_digest(record, field: str, *, label: str):
    observed = record.get(field)
    unsigned = {key: value for key, value in record.items() if key != field}
    if observed != canonical_digest(unsigned):
        raise ValueError(f"{label} digest mismatch")


def require_file_hash(path: Path, expected: str, *, label: str):
    if not SHA256.fullmatch(expected) or file_sha256(path) != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")


def select_candidates(inventory, selection_path: Path | None, num_samples: int | None):
    candidates = inventory["candidates"]
    by_id = {candidate["sample_id"]: candidate for candidate in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("inventory contains duplicate sample IDs")
    selection = None
    if selection_path is not None:
        selection = load_json(selection_path)
        if selection.get("schema") != SELECTION_SCHEMA:
            raise ValueError("unsupported Gate B selection schema")
        verify_digest(selection, "selection_digest", label="Gate B selection")
        if selection.get("inventory_digest") != inventory["inventory_digest"]:
            raise ValueError("Gate B selection does not bind this inventory")
        validate_selection_coverage(selection)
        ids = [item.get("sample_id") for item in selection.get("samples", [])]
        if not ids or len(ids) != len(set(ids)) or any(item not in by_id for item in ids):
            raise ValueError("Gate B selection contains invalid sample IDs")
        selected = [by_id[sample_id] for sample_id in ids]
    else:
        selected = list(candidates)
    if num_samples is not None:
        selected = selected[:num_samples]
    if not selected:
        raise ValueError("formal generation selection is empty")
    return selected, selection


def contact_state(hand_record):
    if hand_record is None:
        return "absent"
    distance = float(hand_record["minimum_distance_m"])
    if hand_record["intersects"] or distance <= CONTACT_POLICY.contact_threshold_m:
        return "contact"
    if distance <= CONTACT_POLICY.proximity_threshold_m:
        return "proximity"
    return "none"


def contact_summary(frame_audits):
    states = {
        side: [contact_state(frame["hands"][side]) for frame in frame_audits]
        for side in ("left", "right")
    }
    summary = {
        side: {
            label: states[side].count(label)
            for label in ("absent", "none", "proximity", "contact")
        }
        for side in ("left", "right")
    }
    summary.update(
        {
            "left_only_contact_frames": sum(
                left == "contact" and right != "contact"
                for left, right in zip(states["left"], states["right"], strict=True)
            ),
            "right_only_contact_frames": sum(
                right == "contact" and left != "contact"
                for left, right in zip(states["left"], states["right"], strict=True)
            ),
            "both_contact_frames": sum(
                left == right == "contact"
                for left, right in zip(states["left"], states["right"], strict=True)
            ),
            "near_without_contact_frames": sum(
                "proximity" in (left, right) and "contact" not in (left, right)
                for left, right in zip(states["left"], states["right"], strict=True)
            ),
        }
    )
    return summary


def metadata_for(candidate, commit: str, media, summary, hand_alignment):
    metadata = {
        "schema_version": "1.2",
        "sample_id": candidate["sample_id"],
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "GigaHands",
            "split": "official-full-rigid-object-pose-intersection",
            "sample_id": candidate["source_id"],
            "uri": (
                "generator://gigahands-full-release/"
                f"multiview_rgb_vids{candidate['rgb']['archive_index']}.tar.gz/"
                f"{candidate['rgb']['member']}#frames="
                f"{candidate['frame_start']}:{candidate['frame_stop']}"
            ),
        },
        "media": {
            role: {
                "file": f"{role}_video.mp4",
                "width": int(media[role]["width"]),
                "height": int(media[role]["height"]),
                "fps": float(media[role]["fps"]),
                "num_frames": int(media[role]["num_frames"]),
            }
            for role in ("input", "target")
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "participant": candidate["participant"],
            "session": candidate["session"],
            "sequence": candidate["sequence"],
            "camera": candidate["camera"],
            "frame_window": {
                "start_inclusive": candidate["frame_start"],
                "stop_exclusive": candidate["frame_stop"],
            },
            "object": {
                "identity": candidate["object"],
                "rigidity": candidate["object_rigidity"],
                "pose_member": candidate["object_pose"]["member"],
                "pose_sha256": candidate["object_pose"]["sha256"],
                "mesh_member": candidate["object_mesh"]["member"],
                "mesh_sha256": candidate["object_mesh"]["sha256"],
            },
            "rgb": {
                "member": candidate["rgb"]["member"],
                "sha256": candidate["rgb"]["sha256"],
                "timestamp_member": candidate["rgb"]["sidecar_member"],
                "timestamp_sha256": candidate["rgb"]["sidecar_sha256"],
            },
            "hand_annotations": candidate["hand"],
            "hand_mesh_alignment": hand_alignment,
            "hand_presence_frame_count": candidate["hand_presence_frame_count"],
            "contact_state_frame_count": summary,
            "privacy_mode": "restricted",
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def exact_candidate_paths(candidate, args):
    rgb = candidate["rgb"]
    video = args.rgb_root / f"rgb_archive_{rgb['archive_index']}" / rgb["member"]
    timestamp = (
        args.rgb_root
        / f"rgb_archive_{rgb['sidecar_archive_index']}"
        / rgb["sidecar_member"]
    )
    hand_root = args.hand_root / candidate["session"]
    pose_path = (
        args.object_root
        / candidate["object_pose"]["archive_key"]
        / candidate["object_pose"]["member"]
    )
    mesh_path = args.object_root / "mesh_archive" / candidate["object_mesh"]["member"]
    return video, timestamp, hand_root, pose_path, mesh_path


def build_candidate(candidate, args, models):
    video, timestamp, hand_root, pose_path, mesh_path = exact_candidate_paths(
        candidate, args
    )
    for item in candidate["hand"].values():
        require_file_hash(
            args.hand_root / item["member"], item["sha256"], label="hand member"
        )
    require_file_hash(
        pose_path, candidate["object_pose"]["sha256"], label="object pose"
    )
    require_file_hash(
        mesh_path, candidate["object_mesh"]["sha256"], label="object mesh"
    )
    calibrations = read_gigahands_calibrations(hand_root / "optim_params.txt")
    source = bind_explicit_same_view_source(
        video_path=video,
        timestamp_path=timestamp,
        camera_name=candidate["camera"],
        calibrations=calibrations,
        expected_frame_count=candidate["rgb"]["source_frame_count"],
        expected_video_sha256=candidate["rgb"]["sha256"],
        expected_timestamp_sha256=candidate["rgb"]["sidecar_sha256"],
    )
    sequence = prepare_sequence(
        sequence_name=candidate["session"],
        sequence_id=candidate["sequence"],
        hand_root=hand_root,
        object_root=pose_path.parents[1],
        mesh_path=mesh_path,
        expected_mesh_sha256=candidate["object_mesh"]["sha256"],
        camera_name=candidate["camera"],
        models=models,
        expected_source_stem=source.stem,
        explicit_source=source,
    )
    build_root = args.audit_root / f".{candidate['sample_id']}.build-{os.getpid()}"
    if build_root.exists():
        raise FileExistsError(f"temporary build collision: {build_root}")
    build_root.mkdir(parents=True)
    input_path = build_root / "input_video.mp4"
    target_path = build_root / "target_video.mp4"
    frame_audits = []
    input_raw = hashlib.sha256()
    target_raw = hashlib.sha256()

    def aligned_frames():
        for rendered in sequence.iter_window(
            candidate["frame_start"], candidate["frame_stop"]
        ):
            frame_audits.append(asdict(rendered.audit))
            input_raw.update(rendered.input_bgr.tobytes())
            target_raw.update(rendered.target_bgr.tobytes())
            yield rendered.input_bgr, rendered.target_bgr

    try:
        count = encode_aligned_pair(
            aligned_frames(),
            input_path,
            target_path,
            width=candidate["rgb"]["width"],
            height=candidate["rgb"]["height"],
            fps=candidate["rgb"]["fps"],
        )
        if count != candidate["frame_count"] or len(frame_audits) != count:
            raise ValueError("encoded frame count differs from frozen source window")
        media = {
            role: probe_video(path)
            for role, path in (("input", input_path), ("target", target_path))
        }
        if media["input"] != media["target"]:
            raise ValueError("encoded Input/Target media facts differ")
        summary = contact_summary(frame_audits)
        hand_alignment = {
            side: asdict(sequence.hand_alignment[side])
            for side in ("left", "right")
        }
        metadata = metadata_for(
            candidate,
            args.pipeline_commit,
            media,
            summary,
            hand_alignment,
        )
        destination, skipped = write_sample(
            TaskSample(
                sample_id=candidate["sample_id"],
                input_video=input_path,
                target_video=target_path,
                prompt=PROMPT_TEXT,
                metadata=metadata,
            ),
            args.output_root,
        )
        if skipped:
            raise RuntimeError("candidate appeared concurrently during generation")
        audit = {
            "schema": SAMPLE_AUDIT_SCHEMA,
            "sample_id": candidate["sample_id"],
            "source_id": candidate["source_id"],
            "pipeline_commit": args.pipeline_commit,
            "inventory_digest": args.inventory_record["inventory_digest"],
            "frame_start": candidate["frame_start"],
            "frame_stop": candidate["frame_stop"],
            "contact_summary": summary,
            "object_rigidity": candidate["object_rigidity"],
            "hand_mesh_alignment": hand_alignment,
            "raw_frame_sha256": {
                "input_bgr": input_raw.hexdigest(),
                "target_bgr": target_raw.hexdigest(),
            },
            "frame_audits": frame_audits,
            "outputs": {
                name: {
                    "bytes": (destination / name).stat().st_size,
                    "sha256": file_sha256(destination / name),
                }
                for name in (
                    "input_video.mp4",
                    "target_video.mp4",
                    "prompt.txt",
                    "metadata.json",
                )
            },
        }
        audit["audit_digest"] = canonical_digest(audit)
        return audit, False
    finally:
        if build_root.exists():
            shutil.rmtree(build_root)


def verify_existing(candidate, args):
    destination = args.output_root / candidate["sample_id"]
    metadata = validate_sample(
        destination,
        expected_commit=args.pipeline_commit,
        expected_sample_id=candidate["sample_id"],
    )
    if metadata["source"]["sample_id"] != candidate["source_id"]:
        raise ValueError(f"existing sample source collision: {candidate['sample_id']}")
    audit_path = args.audit_root / f"{candidate['sample_id']}.json"
    audit = load_json(audit_path)
    if audit.get("schema") != SAMPLE_AUDIT_SCHEMA:
        raise ValueError(f"existing sample audit schema mismatch: {audit_path}")
    verify_digest(audit, "audit_digest", label="sample audit")
    if (
        audit.get("sample_id") != candidate["sample_id"]
        or audit.get("source_id") != candidate["source_id"]
        or audit.get("pipeline_commit") != args.pipeline_commit
        or audit.get("inventory_digest") != args.inventory_record["inventory_digest"]
    ):
        raise ValueError(f"existing sample audit identity mismatch: {audit_path}")
    for name, identity in audit["outputs"].items():
        path = destination / name
        if (
            path.stat().st_size != identity["bytes"]
            or file_sha256(path) != identity["sha256"]
        ):
            raise ValueError(f"existing sample output identity mismatch: {path}")
    return audit, True


def write_sample_audit(audit, audit_root: Path):
    path = audit_root / f"{audit['sample_id']}.json"
    partial = path.with_name(f".{path.name}.partial")
    if path.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite sample audit: {path}")
    partial.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)
    return path


def run(args):
    if not PROMPT_FROZEN:
        raise ValueError("formal generation requires a frozen Prompt")
    if not FULL_COMMIT.fullmatch(args.pipeline_commit):
        raise ValueError("--pipeline-commit must be a full lowercase Git SHA")
    if not SHA256.fullmatch(args.source_bundle_sha256):
        raise ValueError("--source-bundle-sha256 must be lowercase SHA-256")
    require_file_hash(
        args.source_bundle,
        args.source_bundle_sha256,
        label="immutable source bundle",
    )
    inventory = load_json(args.inventory)
    if inventory.get("schema") != INVENTORY_SCHEMA:
        raise ValueError("unsupported formal inventory schema")
    verify_digest(inventory, "inventory_digest", label="formal inventory")
    validate_candidate_identity_order(inventory.get("candidates"))
    args.inventory_record = inventory
    selected, selection = select_candidates(inventory, args.selection, args.num_samples)
    if args.run_audit.exists():
        report = load_json(args.run_audit)
        verify_digest(report, "run_audit_digest", label="generation run audit")
        expected_ids = [candidate["sample_id"] for candidate in selected]
        if (
            report.get("schema") != RUN_AUDIT_SCHEMA
            or report.get("pipeline_commit") != args.pipeline_commit
            or report.get("inventory_digest") != inventory["inventory_digest"]
            or report.get("sample_order") != expected_ids
        ):
            raise ValueError("existing generation run audit identity mismatch")
        for candidate in selected:
            verify_existing(candidate, args)
        print(json.dumps({"status": "all-existing-valid", **report}))
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.audit_root.mkdir(parents=True, exist_ok=True)
    existing = [
        candidate
        for candidate in selected
        if (args.output_root / candidate["sample_id"]).exists()
    ]
    missing = [candidate for candidate in selected if candidate not in existing]
    records = []
    for candidate in existing:
        audit, skipped = verify_existing(candidate, args)
        records.append(
            {
                "sample_id": candidate["sample_id"],
                "skipped": skipped,
                "audit_digest": audit["audit_digest"],
            }
        )
    models = None
    if missing:
        models = load_pinned_easymocap_mano_models(
            easymocap_root=args.easymocap_root,
            gigahands_root=args.gigahands_root,
            mano_left_path=args.mano_left,
            mano_right_path=args.mano_right,
            device=args.device,
        )
    for candidate in missing:
        audit, skipped = build_candidate(candidate, args, models)
        write_sample_audit(audit, args.audit_root)
        records.append(
            {
                "sample_id": candidate["sample_id"],
                "skipped": skipped,
                "audit_digest": audit["audit_digest"],
            }
        )
        print(json.dumps(records[-1]), flush=True)
    by_id = {record["sample_id"]: record for record in records}
    ordered = [by_id[candidate["sample_id"]] for candidate in selected]
    report = {
        "schema": RUN_AUDIT_SCHEMA,
        "pipeline_commit": args.pipeline_commit,
        "pipeline_version": PIPELINE_VERSION,
        "source_bundle_sha256": args.source_bundle_sha256,
        "inventory_digest": inventory["inventory_digest"],
        "selection_digest": None if selection is None else selection["selection_digest"],
        "sample_order": [candidate["sample_id"] for candidate in selected],
        "sample_count": len(selected),
        "generated_count": sum(not record["skipped"] for record in ordered),
        "skipped_valid_count": sum(record["skipped"] for record in ordered),
        "mano_model_sha256": dict(MANO_MODEL_SHA256),
        "records": ordered,
    }
    report["run_audit_digest"] = canonical_digest(report)
    partial = args.run_audit.with_name(f".{args.run_audit.name}.partial")
    if partial.exists():
        raise FileExistsError(f"partial run audit already exists: {partial}")
    args.run_audit.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, args.run_audit)
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--run-audit", type=Path, required=True)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--hand-root", type=Path, required=True)
    parser.add_argument("--object-root", type=Path, required=True)
    parser.add_argument("--easymocap-root", type=Path, required=True)
    parser.add_argument("--gigahands-root", type=Path, required=True)
    parser.add_argument("--mano-left", type=Path, required=True)
    parser.add_argument("--mano-right", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--source-bundle-sha256", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        parser.error("--num-samples must be positive")
    if args.selection is not None and args.num_samples is not None:
        parser.error("--selection and --num-samples are mutually exclusive")
    return args


if __name__ == "__main__":
    run(parse_args())
