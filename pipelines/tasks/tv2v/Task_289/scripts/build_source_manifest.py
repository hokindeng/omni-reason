#!/usr/bin/env python3
"""Build the frozen 630-candidate manifest from exact official revisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.annotations import (  # noqa: E402
    ERROR_ORDER,
    assembly_crop_bounds,
    build_state_runs,
    clip_fine_segments,
    load_coarse_assembly_labels,
    load_fine_annotations,
    load_mistake_csv,
    load_view_inventory,
    map_coarse_segments,
    map_mistake_segments,
    minimum_ego_view,
    sha256_file,
)
from src.pipeline.config import (  # noqa: E402
    HF_REPOSITORY,
    HF_REVISION,
    MISTAKE_COMMIT,
    RAW_CLIP_PREFIX,
    RAW_CLIP_URI_OVERRIDES,
    STATIC_CAMERA_FILE,
    STATIC_VIEW_INDEX,
    TASK_ID,
    TASK_NAME,
)


def git_output(repository: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def mistake_tree_digest(repository: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = git_output(repository, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    for relative in files:
        path = repository / relative
        payload = path.read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(payload).hexdigest().encode("ascii") + b"\0")
        digest.update(str(len(payload)).encode("ascii") + b"\n")
    return digest.hexdigest(), len(files)


def file_tree_digest(root: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        relative = str(path.relative_to(root))
        payload = path.read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(payload).hexdigest().encode("ascii") + b"\0")
        digest.update(str(len(payload)).encode("ascii") + b"\n")
    return digest.hexdigest()


def peak_concurrency(segments: list[dict]) -> int:
    events: list[tuple[int, int]] = []
    for segment in segments:
        events.append((int(segment["output_start_frame_60"]), 1))
        events.append((int(segment["output_end_frame_60_exclusive"]), -1))
    active = peak = 0
    for _, delta in sorted(events, key=lambda value: (value[0], value[1])):
        active += delta
        peak = max(peak, active)
    return peak


def build(args: argparse.Namespace) -> dict:
    annotations_root = args.hf_annotations_root.resolve()
    fine_root = annotations_root / "fine-grained-annotations"
    coarse_root = annotations_root / "coarse-annotations" / "coarse_labels"
    mistake_repository = args.mistake_repository.resolve()
    if git_output(mistake_repository, "rev-parse", "HEAD") != MISTAKE_COMMIT:
        raise ValueError("mistake repository is not at the frozen commit")
    if git_output(mistake_repository, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("mistake repository must be clean")

    mistake_paths = sorted((mistake_repository / "annots").glob("*.csv"))
    if len(mistake_paths) != 328:
        raise ValueError(f"expected 328 mistake CSVs, observed {len(mistake_paths)}")
    fine_by_video, split_by_video = load_fine_annotations(fine_root)
    views_by_sequence = load_view_inventory(
        annotations_root / "coarse-annotations" / "coarse_seq_views.txt"
    )

    rows_by_sequence: dict[str, list[dict]] = {}
    malformed: dict[str, list[dict]] = {}
    for path in mistake_paths:
        sequence = path.stem
        rows = load_mistake_csv(path, allow_non_positive=True)
        invalid = [row for row in rows if row["start_frame_30"] >= row["end_frame_30_exclusive"]]
        if invalid:
            malformed[sequence] = invalid
        rows_by_sequence[sequence] = rows

    selected_views: dict[str, list[tuple[str, str, int]]] = {}
    exclusions: list[dict] = []
    for sequence in sorted(rows_by_sequence):
        views = views_by_sequence.get(sequence, set())
        if STATIC_CAMERA_FILE not in views:
            exclusions.append(
                {"sequence_id": sequence, "reason": "missing-front-static-v3"}
            )
            continue
        ego = minimum_ego_view(views)
        if ego is None:
            exclusions.append({"sequence_id": sequence, "reason": "missing-egocentric-view"})
            continue
        if sequence in malformed:
            exclusions.append(
                {
                    "sequence_id": sequence,
                    "reason": "non-positive-mistake-interval",
                    "source_rows": [int(row["source_row"]) for row in malformed[sequence]],
                }
            )
            continue
        ego_index, ego_camera = ego
        selected_views[sequence] = [
            ("static", STATIC_CAMERA_FILE, STATIC_VIEW_INDEX),
            ("egocentric", ego_camera, ego_index),
        ]

    selected_paths = {
        f"recordings/{sequence}/{camera}"
        for sequence, choices in selected_views.items()
        for _, camera, _ in choices
    }
    api = HfApi()
    observed_revision = api.dataset_info(HF_REPOSITORY, revision=HF_REVISION).sha
    if observed_revision != HF_REVISION:
        raise ValueError("Hugging Face revision resolution drift")
    hf_files: dict[str, dict] = {}
    for item in api.list_repo_tree(
        HF_REPOSITORY,
        path_in_repo="recordings",
        repo_type="dataset",
        revision=HF_REVISION,
        recursive=True,
        expand=False,
    ):
        if item.path not in selected_paths:
            continue
        if item.lfs is None or not item.lfs.sha256:
            raise ValueError(f"selected file lacks LFS SHA-256: {item.path}")
        hf_files[item.path] = {
            "size": int(item.size),
            "sha256": str(item.lfs.sha256),
        }
    missing_paths = sorted(selected_paths - set(hf_files))
    if missing_paths:
        raise ValueError(f"selected Hugging Face videos are missing: {missing_paths}")

    candidates: list[dict] = []
    processes: list[dict] = []
    for sequence in sorted(selected_views):
        mistake_rows = rows_by_sequence[sequence]
        coarse_path = coarse_root / f"assembly_{sequence}.txt"
        coarse_rows = load_coarse_assembly_labels(coarse_path)
        crop_start, crop_end = assembly_crop_bounds(coarse_rows, mistake_rows)
        coarse_segments = map_coarse_segments(coarse_rows, crop_start, crop_end)
        mistake_segments = map_mistake_segments(mistake_rows, crop_start, crop_end)
        total_frames = 2 * (crop_end - crop_start)
        static_video_key = f"{sequence}/{STATIC_CAMERA_FILE}"
        static_fine_rows = fine_by_video.get(static_video_key)
        if not static_fine_rows:
            raise ValueError(f"missing fine annotation pair: {static_video_key}")
        full_fine_segments = clip_fine_segments(static_fine_rows, crop_start, crop_end)
        if not full_fine_segments:
            raise ValueError(f"assembly crop contains no fine actions: {static_video_key}")
        fine_semantics = [
            (
                int(row["start_frame_30"]),
                int(row["end_frame_30_inclusive"]),
                int(row["action_id"]),
                str(row["action_label"]),
            )
            for row in full_fine_segments
        ]
        fine_segments = [
            {
                "segment_index": segment_index,
                "start_frame_30": int(row["start_frame_30"]),
                "end_frame_30_inclusive": int(row["end_frame_30_inclusive"]),
                "action_id": int(row["action_id"]),
                "action_label": str(row["action_label"]),
                "output_start_frame_60": int(row["output_start_frame_60"]),
                "output_end_frame_60_exclusive": int(
                    row["output_end_frame_60_exclusive"]
                ),
            }
            for segment_index, row in enumerate(full_fine_segments)
        ]
        state_runs_full = build_state_runs(
            full_fine_segments, mistake_segments, total_frames
        )
        state_runs = [
            {
                "start_frame": int(run["start_frame"]),
                "end_frame_exclusive": int(run["end_frame_exclusive"]),
                "action_labels": list(run["action_labels"]),
                "status": str(run["status"]),
                "error_types": list(run["error_types"]),
            }
            for run in state_runs_full
        ]
        errors = sorted(
            {
                str(row["error_type"])
                for row in mistake_segments
                if row["label"] == "mistake"
            },
            key=lambda value: ERROR_ORDER.index(value),
        )
        risk_facts = {
            "mistake_types": errors,
            "has_correction": any(
                row["label"] == "correction" for row in mistake_segments
            ),
            "has_no_action": any(run["status"] == "none" for run in state_runs),
            "has_mistake_without_fine_action": any(
                run["status"] == "mistake" and not run["action_labels"]
                for run in state_runs
            ),
            "max_fine_concurrency": peak_concurrency(full_fine_segments),
            "fine_segment_count": len(fine_segments),
            "mistake_segment_count": sum(
                row["label"] == "mistake" for row in mistake_segments
            ),
            "state_run_count": len(state_runs),
        }
        process_index = len(processes)
        processes.append(
            {
                "process_index": process_index,
                "sequence_id": sequence,
                "crop": {
                    "boundary_policy": "official-coarse-and-mistake-union-v1",
                    "source_start_frame_30": crop_start,
                    "source_end_frame_30_exclusive": crop_end,
                    "source_start_frame_60": 2 * crop_start,
                    "source_end_frame_60_exclusive": 2 * crop_end,
                },
                "expected_num_frames": total_frames,
                "coarse_segments": coarse_segments,
                "fine_segments": fine_segments,
                "mistake_segments": mistake_segments,
                "risk_facts": risk_facts,
            }
        )
        for view_type, camera, view_index in selected_views[sequence]:
            video_key = f"{sequence}/{camera}"
            fine_rows = fine_by_video.get(video_key)
            if not fine_rows:
                raise ValueError(f"missing fine annotation pair: {video_key}")
            if any(bool(row["is_rgb"]) != (view_type == "static") for row in fine_rows):
                raise ValueError(f"fine annotation modality mismatch: {video_key}")
            selected_fine = clip_fine_segments(fine_rows, crop_start, crop_end)
            if not selected_fine:
                raise ValueError(f"assembly crop contains no fine actions: {video_key}")
            observed_semantics = [
                (
                    int(row["start_frame_30"]),
                    int(row["end_frame_30_inclusive"]),
                    int(row["action_id"]),
                    str(row["action_label"]),
                )
                for row in selected_fine
            ]
            if observed_semantics != fine_semantics:
                raise ValueError(f"selected views have different fine semantics: {sequence}")
            upstream_path = f"recordings/{sequence}/{camera}"
            view_name = f"v{view_index}" if view_type == "static" else f"e{view_index}"
            source_id = f"{sequence}::{view_name}"
            index = len(candidates)
            errors = sorted(
                {
                    str(row["error_type"])
                    for row in mistake_segments
                    if row["label"] == "mistake"
                },
                key=lambda value: ERROR_ORDER.index(value),
            )
            candidates.append(
                {
                    "index": index,
                    "sample_id": f"{TASK_ID}_{TASK_NAME}_{index:09d}",
                    "source_id": source_id,
                    "process_index": process_index,
                    "sequence_id": sequence,
                    "annotation_split": split_by_video[video_key],
                    "view": {
                        "type": view_type,
                        "index": view_index,
                        "name": view_name,
                        "camera_file": camera,
                    },
                    "upstream": {
                        "repository": HF_REPOSITORY,
                        "revision": HF_REVISION,
                        "path": upstream_path,
                        "size": hf_files[upstream_path]["size"],
                        "sha256": hf_files[upstream_path]["sha256"],
                    },
                    "raw_clip_uri": RAW_CLIP_URI_OVERRIDES.get(
                        source_id, f"{RAW_CLIP_PREFIX}{sequence}/{camera}"
                    ),
                    "expected_num_frames": total_frames,
                    "risk_facts": risk_facts,
                }
            )

    if len(candidates) != 630:
        raise ValueError(f"expected 630 candidates, observed {len(candidates)}")
    tree_digest, tree_files = mistake_tree_digest(mistake_repository)
    coarse_assembly_paths = sorted(coarse_root.glob("assembly_*.txt"))
    annotation_files = [
        fine_root / "actions.csv",
        fine_root / "train.csv",
        fine_root / "validation.csv",
        fine_root / "test.csv",
        annotations_root / "coarse-annotations" / "coarse_seq_views.txt",
        annotations_root / "README.md",
    ]
    return {
        "schema": "task289-source-manifest/3",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source_revisions": {
            "huggingface": HF_REVISION,
            "mistake_git": MISTAKE_COMMIT,
        },
        "annotation_inventory": {
            "huggingface_files": [
                {
                    "path": str(path.relative_to(annotations_root)),
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in annotation_files
            ],
            "mistake_tree_file_count": tree_files,
            "mistake_tree_digest": tree_digest,
            "mistake_csv_count": len(mistake_paths),
            "coarse_assembly_label_file_count": len(coarse_assembly_paths),
            "coarse_assembly_tree_digest": file_tree_digest(
                coarse_root, coarse_assembly_paths
            ),
        },
        "view_policy": {
            "static": {"view": "v3", "camera_file": STATIC_CAMERA_FILE},
            "egocentric": "minimum available official e1-e4 index",
            "views_per_process": 2,
        },
        "timebase": {
            "video_fps": 60,
            "annotation_fps": 30,
            "fine_end": "inclusive",
            "mistake_end": "exclusive",
            "coarse_end": "exclusive",
            "assembly_crop_boundary": (
                "union of official assembly coarse labels and mistake CSV intervals"
            ),
        },
        "candidate_order": "sequence_id lexical ascending; static v3 then selected ego",
        "expected_candidate_count": len(candidates),
        "upstream_selected_bytes": sum(
            int(candidate["upstream"]["size"]) for candidate in candidates
        ),
        "exclusions": exclusions,
        "processes": processes,
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-annotations-root", type=Path, required=True)
    parser.add_argument("--mistake-repository", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "manifests" / "selected_manifest_v3.json"
    )
    args = parser.parse_args()
    payload = build(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "candidate_count": payload["expected_candidate_count"],
                "upstream_selected_bytes": payload["upstream_selected_bytes"],
                "exclusion_count": len(payload["exclusions"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
