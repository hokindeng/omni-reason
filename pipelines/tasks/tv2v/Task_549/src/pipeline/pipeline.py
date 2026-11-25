"""MOTSynth Task 549 source inventory and deterministic four-file renderer."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

import cv2

from core.base import compute_sample_fingerprint

TASK_ID = "Task_549"
TASK_NAME = "pedestrian_pose_depth_occlusion_visualization"
WINDOW_FRAMES = 81
FPS = 20
MOTSYNTH_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (3, 7), (7, 8), (8, 9), (9, 10), (3, 11),
    (11, 12), (12, 13), (13, 14), (14, 15),
    (11, 16), (16, 17), (17, 18),
    (11, 19), (19, 20), (20, 21),
)
OCCLUSION_COLORS_RGB = {
    "visible": [0, 255, 0],
    "partially_occluded": [255, 255, 0],
    "heavily_occluded": [255, 0, 0],
}


def _sequence_filter_set(sequence_filter: str | None) -> set[str] | None:
    if not sequence_filter:
        return None
    return {item.strip().zfill(3) for item in sequence_filter.split(",") if item.strip()}


def visibility_state(annotation: dict[str, Any]) -> tuple[str, float]:
    values = annotation.get("keypoints")
    if not isinstance(values, list) or len(values) != 66:
        raise ValueError("annotation must contain 22 COCO keypoints")
    visible = sum(int(value) == 2 for value in values[2::3])
    ratio = visible / 22.0
    if ratio >= 0.75:
        return "visible", ratio
    if ratio >= 0.35:
        return "partially_occluded", ratio
    return "heavily_occluded", ratio


def depth_value(annotation: dict[str, Any]) -> float:
    values = annotation.get("keypoints_3d")
    if not isinstance(values, list) or len(values) != 88:
        raise ValueError("annotation must contain 22 four-value 3D keypoints")
    points = [values[index:index + 4] for index in range(0, 88, 4)]
    return float((points[18][2] + points[21][2]) / 2.0)


def _load_sequence(root: Path, sequence: str) -> dict[int, list[dict[str, Any]]]:
    payload = json.loads(
        (root / "annotations" / f"{sequence}.json").read_text(encoding="utf-8")
    )
    image_frames = {int(item["id"]): int(item["frame_n"]) for item in payload["images"]}
    result: dict[int, list[dict[str, Any]]] = {}
    for annotation in payload.get("annotations", []):
        if int(annotation.get("category_id", 1)) != 1:
            continue
        frame = image_frames.get(int(annotation["image_id"]))
        if frame is not None:
            result.setdefault(frame, []).append(annotation)
    return result


def sequence_names(root: Path, split: str = "all") -> Iterable[str]:
    frames = root / "frames"
    for path in sorted(frames.iterdir(), key=lambda item: int(item.name)):
        if not path.is_dir() or not path.name.isdigit():
            continue
        remainder = int(path.name) % 10
        actual = "test" if remainder == 0 else "val" if remainder == 1 else "train"
        if split == "all" or split == actual:
            yield path.name


def _frame_paths(root: Path, sequence: str) -> list[Path]:
    return sorted(
        (root / "frames" / sequence / "rgb").glob("*.jpg"),
        key=lambda item: int(item.stem),
    )


def inventory(root: Path, split: str = "all") -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    sequences = frames = annotations = 0
    for sequence in sequence_names(root, split):
        paths = _frame_paths(root, sequence)
        annotation_path = root / "annotations" / f"{sequence}.json"
        if not paths or not annotation_path.is_file():
            raise ValueError(f"incomplete MOTSynth sequence: {sequence}")
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        sequences += 1
        frames += len(paths)
        annotations += len(payload.get("annotations", []))
        for start in range(0, len(paths) - WINDOW_FRAMES + 1, WINDOW_FRAMES):
            candidates.append({
                "sequence": sequence,
                "start_frame": int(paths[start].stem),
                "end_frame": int(paths[start + WINDOW_FRAMES - 1].stem),
            })
    return {
        "schema": "task549-source-inventory/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "split": split,
        "sequences": sequences,
        "frames": frames,
        "annotations": annotations,
        "window_frames": WINDOW_FRAMES,
        "stride": WINDOW_FRAMES,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "digest": hashlib.sha256(
            json.dumps(candidates, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def candidate_plan_for_sequences(
    sequences: Iterable[str], windows_per_sequence: int = 22
) -> list[dict[str, Any]]:
    """Build the deterministic complete candidate ledger for known sequences."""
    candidates: list[dict[str, Any]] = []
    for sequence in sorted(sequences, key=int):
        for window_index in range(windows_per_sequence):
            start_frame = 1 + window_index * WINDOW_FRAMES
            candidates.append({
                "sequence": str(sequence).zfill(3),
                "start_frame": start_frame,
                "end_frame": start_frame + WINDOW_FRAMES - 1,
                "window_index": window_index,
            })
    return candidates


def select_candidates(
    candidates: list[dict[str, Any]],
    limit: int | None,
    strategy: str = "ordered",
) -> list[dict[str, Any]]:
    """Select ordered or split/temporal representatives from the full ledger."""
    if strategy == "ordered":
        return candidates if limit is None else candidates[:limit]
    if strategy != "representative":
        raise ValueError(f"unknown candidate selection strategy: {strategy}")
    if limit is None:
        raise ValueError("representative selection requires --num-samples")
    if limit < 3 or limit % 3:
        raise ValueError("representative sample count must be a positive multiple of 3")

    by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for candidate in candidates:
        sequence = candidate["sequence"]
        split = (
            "test" if int(sequence) % 10 == 0
            else "val" if int(sequence) % 10 == 1
            else "train"
        )
        if sequence not in by_split[split]:
            by_split[split].append(sequence)
    per_split = limit // 3
    selected: list[dict[str, Any]] = []
    temporal_indices = (0, 11, 21)
    for split in ("train", "val", "test"):
        sequences = by_split[split]
        if per_split > len(sequences):
            raise ValueError(f"not enough {split} sequences for representative selection")
        for rank in range(per_split):
            position = (rank * (len(sequences) - 1)) // max(per_split - 1, 1)
            sequence = sequences[position]
            window_index = temporal_indices[rank % len(temporal_indices)]
            selected.append({
                "sequence": sequence,
                "start_frame": 1 + window_index * WINDOW_FRAMES,
                "end_frame": 1 + window_index * WINDOW_FRAMES + WINDOW_FRAMES - 1,
                "window_index": window_index,
                "selection_stratum": f"{split}:sequence-quantile-{rank + 1}/{per_split}:"
                f"temporal-{window_index}",
            })
    return selected


def _repair_representative_candidates(
    selected: list[dict[str, Any]],
    full_candidates: list[dict[str, Any]],
    annotations: dict[str, dict[int, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Keep representative samples annotation-backed when alternatives exist."""
    candidates_by_sequence: dict[str, list[dict[str, Any]]] = {}
    for candidate in full_candidates:
        candidates_by_sequence.setdefault(candidate["sequence"], []).append(candidate)

    repaired: list[dict[str, Any]] = []
    used_keys: set[tuple[str, int]] = set()
    for original in selected:
        sequence = original["sequence"]
        desired_index = original["window_index"]
        sequence_annotations = annotations.get(sequence, {})

        def has_annotations(candidate: dict[str, Any]) -> bool:
            return any(
                frame in sequence_annotations
                for frame in range(candidate["start_frame"], candidate["end_frame"] + 1)
            )

        options = [
            candidate
            for candidate in candidates_by_sequence[sequence]
            if (sequence, candidate["start_frame"]) not in used_keys
            and has_annotations(candidate)
        ]
        if options and not has_annotations(original):
            replacement = min(
                options,
                key=lambda candidate: (
                    abs(candidate["window_index"] - desired_index),
                    candidate["window_index"],
                ),
            )
            repaired_candidate = dict(replacement)
            repaired_candidate["selection_stratum"] = (
                original["selection_stratum"] + ":annotation-backed"
            )
        else:
            repaired_candidate = dict(original)

        used_keys.add((sequence, repaired_candidate["start_frame"]))
        repaired.append(repaired_candidate)
    return repaired


def _draw_target(frame: Any, records: list[dict[str, Any]]) -> tuple[Any, dict[str, int]]:
    counts = {key: 0 for key in OCCLUSION_COLORS_RGB}
    for record in records:
        annotation = record["annotation"]
        state = record["occlusion_state"]
        counts[state] += 1
        color = tuple(reversed(OCCLUSION_COLORS_RGB[state]))
        x, y, width, height = [int(round(value)) for value in annotation["bbox"]]
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        points: list[tuple[int, int] | None] = []
        keypoints = annotation["keypoints"]
        for index in range(0, len(keypoints), 3):
            px, py, visibility = keypoints[index:index + 3]
            point = None if int(visibility) == 0 else (int(round(px)), int(round(py)))
            points.append(point)
            if point is not None:
                cv2.circle(frame, point, 3, color, -1)
        for left, right in MOTSYNTH_EDGES:
            if points[left] is not None and points[right] is not None:
                cv2.line(frame, points[left], points[right], color, 2)
    return frame, counts


def _encode(path: Path, frames: list[Any], width: int, height: int) -> None:
    ffmpeg = os.environ.get("TV2V_FFMPEG", "ffmpeg")
    command = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{width}x{height}", "-framerate", str(FPS),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise RuntimeError(
            f"cannot start ffmpeg encoder {ffmpeg!r}; set TV2V_FFMPEG to a "
            "browser-compatible ffmpeg binary"
        ) from error
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(
            f"ffmpeg H.264 encode failed for {path}: {stderr[-4000:]}"
        )


def render_candidate(
    root: Path,
    candidate: dict[str, Any],
    output_root: Path,
    generation_commit: str,
) -> dict[str, Any]:
    sequence = candidate["sequence"]
    paths = _frame_paths(root, sequence)
    start = next(
        index for index, path in enumerate(paths)
        if int(path.stem) == candidate["start_frame"]
    )
    selected = paths[start:start + WINDOW_FRAMES]
    annotations = _load_sequence(root, sequence)
    input_frames: list[Any] = []
    target_frames: list[Any] = []
    frame_stats: list[dict[str, Any]] = []
    sample_id = f"{sequence}_{candidate['start_frame']:04d}"
    optional = {
        "sequence": sequence,
        "frame_start": candidate["start_frame"],
        "frame_end": candidate["end_frame"],
        "window_frames": WINDOW_FRAMES,
        "stride": WINDOW_FRAMES,
        "occlusion_thresholds": {"visible_min": 0.75, "partial_min": 0.35},
        "occlusion_colors_rgb": OCCLUSION_COLORS_RGB,
        "skeleton_topology": "motsynth_gta_style_tree_22_keypoints",
        "depth_statistic": "mean_z_of_keypoints_19_and_22",
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "MOTSynth",
            "split": (
                "test" if int(sequence) % 10 == 0
                else "val" if int(sequence) % 10 == 1 else "train"
            ),
            "sample_id": sample_id,
            "uri": (
                f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/"
                f"frames/{sequence}"
            ),
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": 0, "height": 0,
                      "fps": FPS, "num_frames": WINDOW_FRAMES},
            "target": {"file": "target_video.mp4", "width": 0, "height": 0,
                       "fps": FPS, "num_frames": WINDOW_FRAMES},
        },
        "pipeline": {
            "name": "task549_motsynth_pipeline",
            "version": "0.2.0",
            "commit": generation_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    for path in selected:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"cannot decode frame: {path}")
        input_frames.append(frame)
        records = []
        for annotation in annotations.get(int(path.stem), []):
            state, ratio = visibility_state(annotation)
            records.append({
                "annotation": annotation,
                "occlusion_state": state,
                "visible_keypoint_fraction": ratio,
                "depth_z": depth_value(annotation),
            })
        target, counts = _draw_target(frame.copy(), records)
        target_frames.append(target)
        frame_stats.append({
            "frame": int(path.stem), "people": len(records), "counts": counts,
        })
    if len(selected) != WINDOW_FRAMES:
        raise ValueError("candidate does not contain a complete frame window")
    height, width = input_frames[0].shape[:2]
    metadata["media"]["input"].update({"width": width, "height": height})
    metadata["media"]["target"].update({"width": width, "height": height})
    optional["frame_statistics"] = frame_stats
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    sample_dir = output_root / sample_id
    if sample_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {sample_dir}")
    sample_dir.mkdir(parents=True)
    _encode(sample_dir / "input_video.mp4", input_frames, width, height)
    _encode(sample_dir / "target_video.mp4", target_frames, width, height)
    prompt = (
        "Preserve the original video and draw each pedestrian's bounding box and "
        "visible 22-keypoint skeleton. Use green for visible pedestrians (RGB "
        "0,255,0), yellow for partially occluded pedestrians (RGB 255,255,0), "
        "and red for heavily occluded pedestrians (RGB 255,0,0). Keep the "
        "official 3D depth statistic in metadata only. Do not add text labels."
    )
    (sample_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    (sample_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"sample_id": sample_id, "status": "written", "output": str(sample_dir)}


def generate(
    root: Path,
    output_root: Path,
    limit: int | None,
    split: str,
    generation_commit: str,
    strategy: str = "ordered",
) -> dict[str, Any]:
    plan = inventory(root, split)
    selected = select_candidates(plan["candidates"], limit, strategy)
    results = []
    for candidate in selected:
        sample_id = f"{candidate['sequence']}_{candidate['start_frame']:04d}"
        if (output_root / sample_id / "metadata.json").is_file():
            results.append({"sample_id": sample_id, "status": "skipped"})
            continue
        results.append(render_candidate(root, candidate, output_root, generation_commit))
    return {
        "inventory": {key: value for key, value in plan.items() if key != "candidates"},
        "results": results,
    }


def load_annotation_archive(
    path: Path, sequence_filter: str | None = None
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    result: dict[str, dict[int, list[dict[str, Any]]]] = {}
    selected_sequences = _sequence_filter_set(sequence_filter)
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith(".json"):
                continue
            sequence = Path(member).stem.zfill(3)
            if selected_sequences is not None and sequence not in selected_sequences:
                continue
            payload = json.loads(archive.read(member))
            frames = {int(item["id"]): int(item["frame_n"]) for item in payload["images"]}
            by_frame: dict[int, list[dict[str, Any]]] = {}
            for annotation in payload.get("annotations", []):
                if int(annotation.get("category_id", 1)) != 1:
                    continue
                frame = frames.get(int(annotation["image_id"]))
                if frame is not None:
                    by_frame.setdefault(frame, []).append(annotation)
            result[sequence] = by_frame
    return result


def generate_from_archives(
    video_archives: list[Path],
    annotations_archive: Path,
    output_root: Path,
    limit: int | None,
    generation_commit: str,
    sequence_filter: str | None = None,
    strategy: str = "ordered",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    selected_sequences = _sequence_filter_set(sequence_filter)
    sequence_names: list[str] = []
    for archive_path in video_archives:
        with zipfile.ZipFile(archive_path) as archive:
            sequence_names.extend(
                Path(member).stem.zfill(3)
                for member in archive.namelist()
                if member.lower().endswith(".mp4") and not member.endswith("/")
            )
    sequence_names = sorted(set(sequence_names), key=int)
    full_candidates = candidate_plan_for_sequences(sequence_names)
    selected_candidates = select_candidates(full_candidates, limit, strategy)
    selected_sequence_set = {candidate["sequence"] for candidate in selected_candidates}
    annotation_filter = sequence_filter
    if strategy == "representative":
        annotation_filter = ",".join(sorted(selected_sequence_set, key=int))
    annotations = load_annotation_archive(annotations_archive, annotation_filter)
    if strategy == "representative":
        selected_candidates = _repair_representative_candidates(
            selected_candidates, full_candidates, annotations
        )
    selected_keys = {
        (candidate["sequence"], candidate["start_frame"]): candidate
        for candidate in selected_candidates
    }
    bounded = strategy == "ordered" and limit is not None
    with tempfile.TemporaryDirectory(prefix="task549-") as temp_dir:
        temp_root = Path(temp_dir)
        for archive_path in video_archives:
            with zipfile.ZipFile(archive_path) as archive:
                members = sorted(
                    member for member in archive.namelist()
                    if member.lower().endswith(".mp4") and not member.endswith("/")
                )
                for member in members:
                    sequence = Path(member).stem.zfill(3)
                    if selected_sequences is not None and sequence not in selected_sequences:
                        continue
                    if strategy == "representative" and sequence not in selected_sequence_set:
                        continue
                    video_path = Path(archive.extract(member, temp_root))
                    capture = cv2.VideoCapture(str(video_path))
                    if not capture.isOpened():
                        raise ValueError(f"cannot decode source video: {member}")
                    frames: list[Any] = []
                    frame_number = 1
                    try:
                        while not bounded or len(results) < limit:
                            ok, frame = capture.read()
                            if not ok:
                                break
                            frames.append(frame)
                            if len(frames) < WINDOW_FRAMES:
                                frame_number += 1
                                continue
                            candidate = {
                                "sequence": sequence,
                                "start_frame": frame_number - WINDOW_FRAMES + 1,
                                "end_frame": frame_number,
                            }
                            candidate_key = (sequence, candidate["start_frame"])
                            if strategy == "ordered" or candidate_key in selected_keys:
                                if candidate_key in selected_keys:
                                    candidate.update(selected_keys[candidate_key])
                                result = _render_stream_window(
                                    frames, candidate, annotations.get(sequence, {}),
                                    output_root, generation_commit,
                                )
                                results.append(result)
                            frames = []
                            frame_number += 1
                    finally:
                        capture.release()
                    video_path.unlink(missing_ok=True)
                    if bounded and len(results) >= limit:
                        return results
    return results


def _render_stream_window(
    input_frames: list[Any],
    candidate: dict[str, Any],
    annotations: dict[int, list[dict[str, Any]]],
    output_root: Path,
    generation_commit: str,
) -> dict[str, Any]:
    sample_id = f"{candidate['sequence']}_{candidate['start_frame']:04d}"
    sample_dir = output_root / sample_id
    if sample_dir.exists():
        expected = {
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        }
        observed = {path.name for path in sample_dir.iterdir() if path.is_file()}
        if observed == expected and all((sample_dir / name).stat().st_size > 0 for name in expected):
            return {"sample_id": sample_id, "status": "skipped", "output": str(sample_dir)}
        raise FileExistsError(f"refusing to overwrite incomplete sample: {sample_dir}")
    target_frames: list[Any] = []
    frame_stats: list[dict[str, Any]] = []
    for offset, frame in enumerate(input_frames):
        source_frame = candidate["start_frame"] + offset
        records = []
        for annotation in annotations.get(source_frame, []):
            state, ratio = visibility_state(annotation)
            records.append({
                "annotation": annotation,
                "occlusion_state": state,
                "visible_keypoint_fraction": ratio,
                "depth_z": depth_value(annotation),
            })
        target, counts = _draw_target(frame.copy(), records)
        target_frames.append(target)
        frame_stats.append({
            "frame": source_frame, "people": len(records), "counts": counts,
        })
    height, width = input_frames[0].shape[:2]
    optional = {
        "sequence": candidate["sequence"],
        "frame_start": candidate["start_frame"],
        "frame_end": candidate["end_frame"],
        "window_frames": WINDOW_FRAMES,
        "stride": WINDOW_FRAMES,
        "occlusion_thresholds": {"visible_min": 0.75, "partial_min": 0.35},
        "occlusion_colors_rgb": OCCLUSION_COLORS_RGB,
        "skeleton_topology": "motsynth_gta_style_tree_22_keypoints",
        "depth_statistic": "mean_z_of_keypoints_19_and_22",
        "frame_statistics": frame_stats,
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": "MOTSynth",
            "split": (
                "test" if int(candidate["sequence"]) % 10 == 0
                else "val" if int(candidate["sequence"]) % 10 == 1 else "train"
            ),
            "sample_id": sample_id,
            "uri": (
                f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/"
                f"source_archives/{candidate['sequence']}.mp4"
            ),
        },
        "media": {
            "input": {"file": "input_video.mp4", "width": width, "height": height,
                      "fps": FPS, "num_frames": WINDOW_FRAMES},
            "target": {"file": "target_video.mp4", "width": width, "height": height,
                       "fps": FPS, "num_frames": WINDOW_FRAMES},
        },
        "pipeline": {
            "name": "task549_motsynth_pipeline",
            "version": "0.2.1",
            "commit": generation_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    sample_dir.mkdir(parents=True)
    _encode(sample_dir / "input_video.mp4", input_frames, width, height)
    _encode(sample_dir / "target_video.mp4", target_frames, width, height)
    prompt = (
        "Preserve the original video and draw each pedestrian's bounding box and "
        "visible 22-keypoint skeleton. Use green for visible pedestrians (RGB "
        "0,255,0), yellow for partially occluded pedestrians (RGB 255,255,0), "
        "and red for heavily occluded pedestrians (RGB 255,0,0). Keep the "
        "official 3D depth statistic in metadata only. Do not add text labels."
    )
    (sample_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    (sample_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"sample_id": sample_id, "status": "written", "output": str(sample_dir)}
