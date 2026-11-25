#!/usr/bin/env python3
"""Create or resume Task 328 Metadata 1.0 samples from pinned Raw RGB."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from PIL import Image


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import compute_sample_fingerprint, validate_sample_directory  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_FULL_UNITS,
    FORMAL_GATE_B_UNITS,
    FPS,
    INPUT_SIZE,
    NUM_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    REFERENCE_SIZE,
    REVIEW_LANGUAGE,
    SOURCE_DATASET,
    SOURCE_INVENTORY_SHA256,
    SOURCE_REVISION,
    TARGET_SIZE,
    TASK_ID,
    TASK_NAME,
    TASK_SLUG,
)
from src.pipeline.panel import compose, render_panel, validate_annotation  # noqa: E402


PROMPT_PATH = TASK_ROOT / "prompt.txt"
BYTES_PER_SOURCE_FRAME = 512 * 512 * 3
HAN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
REQUIRED_ACTIONS = {"brush", "cut", "dust", "empty", "hit", "measure", "pour_in_some"}
FULL_PILOT_ORDINALS = {
    702,
    28_563,
    35_582,
    53_422,
    56_569,
    60_912,
    62_422,
    64_982,
    *range(67_900, 67_920),
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(arguments: list[str], *, payload: bytes | None = None, timeout: int = 600) -> bytes:
    return subprocess.run(
        arguments,
        input=payload,
        check=True,
        capture_output=True,
        timeout=timeout,
    ).stdout


def require_clean_commit(expected_commit: str) -> None:
    observed = run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], timeout=30
    ).decode().strip()
    if observed != expected_commit:
        raise ValueError("expected commit does not equal checked-out HEAD")
    status = run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        timeout=30,
    ).decode()
    if status:
        raise ValueError("formal generation requires a clean committed worktree")


def safe_source_path(source_root: Path, relative: str) -> Path:
    posix = PurePosixPath(relative)
    if posix.is_absolute() or not posix.parts or any(part in {"", ".", ".."} for part in posix.parts):
        raise ValueError("unsafe source asset path")
    result = source_root.joinpath(*posix.parts)
    if not result.is_file() or result.is_symlink():
        raise ValueError(f"source asset is not a regular file: {relative}")
    return result


def verify_source(path: Path, identity: dict[str, Any]) -> None:
    if set(identity) != {"path", "bytes", "sha256"}:
        raise ValueError("source identity fields differ")
    if path.stat().st_size != identity["bytes"] or sha256_file(path) != identity["sha256"]:
        raise ValueError(f"source byte identity differs: {identity['path']}")


def validate_selection(selection: dict[str, Any]) -> list[dict[str, Any]]:
    schema = selection.get("schema")
    if schema not in {
        "task328-gate-b-selection/1",
        "task328-full-pilot-selection/1",
        "task328-full-selection/1",
    }:
        raise ValueError("selection schema differs")
    if selection.get("source_revision") != SOURCE_REVISION:
        raise ValueError("selection source revision differs")
    if selection.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256:
        raise ValueError("selection source inventory differs")
    is_gate_b = schema == "task328-gate-b-selection/1"
    is_pilot = schema == "task328-full-pilot-selection/1"
    is_full = schema == "task328-full-selection/1"
    expected_count = (
        FORMAL_GATE_B_UNITS
        if is_gate_b
        else 28
        if is_pilot
        else EXPECTED_FULL_UNITS
    )
    if is_gate_b:
        if selection.get("scan_cap") != 64 or selection.get("formal_sample_count") != expected_count:
            raise ValueError("selection count or scan cap differs")
    elif selection.get("formal_sample_count") != expected_count:
        raise ValueError("Full selection count differs")
    if is_full:
        population = selection.get("full_population")
        if population != {
            "complete_chunk_count": 3_536,
            "episodes_per_complete_chunk": 20,
            "sequence_count": 711,
        }:
            raise ValueError("Full population contract differs")
        if not re.fullmatch(r"[0-9a-f]{64}", selection.get("supervision_sha256", "")):
            raise ValueError("Full supervision digest differs")
    if REVIEW_LANGUAGE != "English" or HAN_PATTERN.search(canonical_json(selection)):
        raise ValueError("Gate B human-facing selection text must be English-only")
    samples = selection.get("samples")
    if not isinstance(samples, list) or len(samples) != expected_count:
        raise ValueError("selection sample count differs")
    indices = []
    coverage = {"left": set(), "right": set()}
    transition_hands: set[str] = set()
    transition_samples = 0
    chunks = set()
    action_object_pairs = set()
    action_samples: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        required = {
            "sample_index",
            "candidate_ordinal",
            "source_chunk",
            "episode_index",
            "episode_source_start_frame",
            "window_start_frame",
            "window_num_frames",
            "objects",
            "answer_spans",
            "reference_camera",
            "source_assets",
            "strata",
            "selection_reason",
            "visual_review",
        }
        if set(sample) != required:
            raise ValueError("selection sample fields differ")
        indices.append(sample["sample_index"])
        chunks.add(sample["source_chunk"])
        action = sample["strata"].get("action")
        if action not in REQUIRED_ACTIONS:
            raise ValueError("selection action is outside the fixed source action vocabulary")
        action_object_pairs.add((action, tuple(sample["objects"])))
        action_samples.setdefault(action, []).append(sample)
        if sample["window_num_frames"] != NUM_FRAMES or sample["window_start_frame"] < 0:
            raise ValueError("every formal window must contain exactly 80 frames")
        if sample["reference_camera"] not in {"exo_cam_0", "exo_cam_1", "exo_cam_2", "exo_cam_3", "front_cam"}:
            raise ValueError("reference camera is not an allowed synchronized external view")
        spans = sample["answer_spans"]
        if not isinstance(spans, list) or not spans:
            raise ValueError("answer spans must be a non-empty list")
        cursor = 0
        if len(spans) > 1:
            transition_samples += 1
        for span in spans:
            if set(span) != {"start", "stop", "answers"}:
                raise ValueError("answer span fields differ")
            if span["start"] != cursor or not cursor < span["stop"] <= sample["window_num_frames"]:
                raise ValueError("answer spans must contiguously cover the complete window")
            validate_annotation(sample["objects"], span["answers"])
            for hand in coverage:
                coverage[hand].add(span["answers"][hand]["status"])
            cursor = span["stop"]
        for hand in coverage:
            statuses = [span["answers"][hand]["status"] for span in spans]
            if len(set(statuses)) > 1:
                transition_hands.add(hand)
        if cursor != sample["window_num_frames"]:
            raise ValueError("answer spans do not cover the complete window")
        if set(sample["source_assets"]) != {"ego", "reference"}:
            raise ValueError("source assets must bind ego and one Reference video")
        if not isinstance(sample["visual_review"], dict) or sample["visual_review"].get("accepted") is not True:
            raise ValueError("every formal sample needs a positive full-window visual review")
    if indices != list(range(expected_count)):
        raise ValueError("sample indices must be the canonical contiguous range")
    if is_pilot:
        if {sample["candidate_ordinal"] for sample in samples} != FULL_PILOT_ORDINALS:
            raise ValueError("Full pilot ordinals differ from the authorized fixed set")
        return samples
    if is_full:
        if any(sample["candidate_ordinal"] != index for index, sample in enumerate(samples)):
            raise ValueError("Full candidate ordinals differ from source-order enumeration")
        chunk_counts: dict[str, int] = {}
        sequences: set[str] = set()
        for sample in samples:
            chunk_counts[sample["source_chunk"]] = chunk_counts.get(sample["source_chunk"], 0) + 1
            sequence = sample["strata"].get("sequence")
            if not isinstance(sequence, str) or sample["source_chunk"].split("/")[1] != sequence:
                raise ValueError("Full sequence binding differs")
            sequences.add(sequence)
        if (
            len(chunk_counts) != 3_536
            or set(chunk_counts.values()) != {20}
            or len(sequences) != 711
        ):
            raise ValueError("Full chunk or sequence expansion differs")
        return samples
    if any(values != {"GRASPING", "NOT GRASPING"} for values in coverage.values()):
        raise ValueError("each anatomical hand must cover both grasp statuses")
    if len(chunks) != FORMAL_GATE_B_UNITS:
        raise ValueError("formal Gate B requires eight distinct source chunks")
    if len(action_object_pairs) != FORMAL_GATE_B_UNITS:
        raise ValueError("formal Gate B requires eight distinct action/object combinations")
    if set(action_samples) != REQUIRED_ACTIONS or len(action_samples.get("brush", [])) != 1:
        raise ValueError("formal Gate B must cover all seven source actions with at most one brush sample")
    repeated = [rows for rows in action_samples.values() if len(rows) > 1]
    if len(repeated) != 1 or len(repeated[0]) != 2:
        raise ValueError("exactly one non-brush action must supply the eighth sample")
    repeated_rows = repeated[0]
    trajectories = {
        tuple(
            (span["answers"]["left"]["status"], span["answers"]["right"]["status"])
            for span in row["answer_spans"]
        )
        for row in repeated_rows
    }
    if len({tuple(row["objects"]) for row in repeated_rows}) != 2 or len(trajectories) != 2:
        raise ValueError("the repeated action must use distinct object pairs and status trajectories")
    if transition_samples < 2 or transition_hands != {"left", "right"}:
        raise ValueError("at least two samples must include transitions covering both anatomical hands")
    return samples


def decode_source_window(path: Path, start_frame: int) -> bytes:
    data = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={start_frame + NUM_FRAMES},setpts=PTS-STARTPTS",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=600,
    )
    if len(data) != NUM_FRAMES * BYTES_PER_SOURCE_FRAME:
        raise ValueError("decoded source window does not contain exactly 80 native frames")
    return data


def compose_video_bytes(source: bytes, panels: list[Image.Image]) -> bytes:
    if len(panels) != NUM_FRAMES:
        raise ValueError("one deterministic Panel is required per frame")
    frames: list[bytes] = []
    for index in range(NUM_FRAMES):
        begin = index * BYTES_PER_SOURCE_FRAME
        source_frame = Image.frombytes("RGB", (512, 512), source[begin : begin + BYTES_PER_SOURCE_FRAME])
        composed = compose(source_frame, panels[index])
        if composed.crop((0, 0, 512, 512)).tobytes() != source_frame.tobytes():
            raise ValueError("panel composition changed the source region")
        frames.append(composed.tobytes())
    return b"".join(frames)


def encode_composite(payload: bytes, destination: Path) -> None:
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1024x512",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "h264_nvenc",
            "-profile:v",
            "high",
            "-level:v",
            "3.1",
            "-preset",
            "p4",
            "-rc",
            "constqp",
            "-qp",
            "10",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        payload=payload,
        timeout=600,
    )


def encode_static_composites(
    source: Path,
    start_frame: int,
    blank_panel: Image.Image,
    target_panel: Image.Image,
    input_destination: Path,
    target_destination: Path,
    temporary_root: Path,
) -> None:
    """Encode Full's two static-panel composites without Python frame copies."""
    input_panel = temporary_root / "input-panel.png"
    target_panel_path = temporary_root / "target-panel.png"
    blank_panel.save(input_panel, format="PNG")
    target_panel.save(target_panel_path, format="PNG")
    filter_graph = (
        f"[0:v]trim=start_frame={start_frame}:end_frame={start_frame + NUM_FRAMES},"
        "setpts=PTS-STARTPTS,format=rgb24,split=2[ego_input][ego_target];"
        f"[1:v]trim=start_frame=0:end_frame={NUM_FRAMES},setpts=PTS-STARTPTS,"
        "format=rgb24[input_panel];"
        f"[2:v]trim=start_frame=0:end_frame={NUM_FRAMES},setpts=PTS-STARTPTS,"
        "format=rgb24[target_panel];"
        "[ego_input][input_panel]hstack=inputs=2:shortest=1[input_out];"
        "[ego_target][target_panel]hstack=inputs=2:shortest=1[target_out]"
    )
    arguments = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-i",
        str(source),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(input_panel),
        "-loop",
        "1",
        "-framerate",
        str(FPS),
        "-i",
        str(target_panel_path),
        "-filter_complex",
        filter_graph,
    ]
    for label, destination in (
        ("[input_out]", input_destination),
        ("[target_out]", target_destination),
    ):
        arguments.extend(
            [
                "-map",
                label,
                "-an",
                "-frames:v",
                str(NUM_FRAMES),
                "-r",
                str(FPS),
                "-c:v",
                "h264_nvenc",
                "-profile:v",
                "high",
                "-level:v",
                "3.1",
                "-preset",
                "p4",
                "-rc",
                "constqp",
                "-qp",
                "10",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(destination),
            ]
        )
    try:
        run(arguments, timeout=600)
    finally:
        input_panel.unlink(missing_ok=True)
        target_panel_path.unlink(missing_ok=True)


def encode_reference(source: Path, start_frame: int, destination: Path) -> None:
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-n",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={start_frame + NUM_FRAMES},setpts=PTS-STARTPTS",
            "-r",
            str(FPS),
            "-c:v",
            "h264_nvenc",
            "-profile:v",
            "high",
            "-level:v",
            "3.1",
            "-preset",
            "p4",
            "-rc",
            "constqp",
            "-qp",
            "10",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        timeout=600,
    )


def probe(path: Path, expected_size: tuple[int, int]) -> dict[str, Any]:
    result = json.loads(
        run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ],
            timeout=120,
        )
    )
    streams = result.get("streams", [])
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise ValueError("generated media must contain exactly one video stream")
    stream = streams[0]
    if (stream["width"], stream["height"]) != expected_size:
        raise ValueError("generated media geometry differs")
    if Fraction(stream["avg_frame_rate"]) != Fraction(FPS, 1):
        raise ValueError("generated media frame rate differs")
    if int(stream.get("nb_frames", 0)) != NUM_FRAMES:
        raise ValueError("generated media frame count differs")
    if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
        raise ValueError("generated media browser codec differs")
    # Generation checks the frame count declared by the newly written MP4.
    # The independent Full audit uses ``-count_frames`` plus strict FFmpeg
    # decode/readback on every asset before canonical publication.  Avoiding
    # that dataset-scale duplicate decode here does not change output bytes.
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": FPS,
        "num_frames": int(stream["nb_frames"]),
    }


def write_text_new(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def build_metadata(
    *,
    sample: dict[str, Any],
    sample_id: str,
    commit: str,
    selection_sha256: str,
    input_facts: dict[str, Any],
    target_facts: dict[str, Any],
    reference_facts: dict[str, Any],
    reference_path: Path,
) -> dict[str, Any]:
    source_chunk = sample["source_chunk"]
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": "complete-six-rgb",
            "sample_id": f"candidate-{sample['candidate_ordinal']:09d}",
            "uri": (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_328_robot_object_contact_slip_correction_data-pipeline/upstream/"
                f"{SOURCE_REVISION}/{source_chunk}/"
            ),
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_facts},
            "target": {"file": "target_video.mp4", **target_facts},
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": "reference/auxiliary.mp4",
                    "mime_type": "video/mp4",
                    "bytes": reference_path.stat().st_size,
                    "sha256": sha256_file(reference_path),
                    "properties": reference_facts,
                }
            ],
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "review_language": REVIEW_LANGUAGE,
            "answer_spans": sample["answer_spans"],
            "candidate_ordinal": sample["candidate_ordinal"],
            "episode_index": sample["episode_index"],
            "episode_source_start_frame": sample["episode_source_start_frame"],
            "objects": sample["objects"],
            "prompt_sha256": sha256_file(PROMPT_PATH),
            "reference_camera": sample["reference_camera"],
            "selection_manifest_sha256": selection_sha256,
            "source_assets": sample["source_assets"],
            "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
            "source_revision": SOURCE_REVISION,
            "window_start_frame": sample["window_start_frame"],
            "window_num_frames": sample["window_num_frames"],
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def generate_one(
    sample: dict[str, Any],
    *,
    source_root: Path,
    output_root: Path,
    commit: str,
    selection_sha256: str,
) -> dict[str, Any]:
    sample_id = f"{TASK_SLUG}_{sample['sample_index']:09d}"
    destination = output_root / sample_id
    if destination.exists():
        validate_sample_directory(destination, expected_commit=commit)
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        if metadata["optional"]["selection_manifest_sha256"] != selection_sha256:
            raise ValueError("existing sample belongs to another selection manifest")
        return {"sample_id": sample_id, "status": "revalidated", "created": False}

    ego_identity = sample["source_assets"]["ego"]
    reference_identity = sample["source_assets"]["reference"]
    ego_path = safe_source_path(source_root, ego_identity["path"])
    reference_source = safe_source_path(source_root, reference_identity["path"])
    verify_source(ego_path, ego_identity)
    verify_source(reference_source, reference_identity)
    source_start = sample["episode_source_start_frame"] + sample["window_start_frame"]
    blank_panel = render_panel(sample["objects"])
    target_panels: list[Image.Image] = []
    for frame_index in range(NUM_FRAMES):
        span = next(
            item
            for item in sample["answer_spans"]
            if item["start"] <= frame_index < item["stop"]
        )
        target_panels.append(render_panel(sample["objects"], span["answers"]))

    temp_parent = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=output_root))
    temp_root = temp_parent / sample_id
    temp_root.mkdir()
    try:
        (temp_root / "reference").mkdir()
        if len(sample["answer_spans"]) == 1:
            encode_static_composites(
                ego_path,
                source_start,
                blank_panel,
                target_panels[0],
                temp_root / "input_video.mp4",
                temp_root / "target_video.mp4",
                temp_parent,
            )
        else:
            ego_rgb = decode_source_window(ego_path, source_start)
            encode_composite(
                compose_video_bytes(ego_rgb, [blank_panel] * NUM_FRAMES),
                temp_root / "input_video.mp4",
            )
            encode_composite(
                compose_video_bytes(ego_rgb, target_panels),
                temp_root / "target_video.mp4",
            )
        encode_reference(reference_source, source_start, temp_root / "reference" / "auxiliary.mp4")
        prompt = PROMPT_PATH.read_text(encoding="utf-8")
        if not prompt.endswith("\n"):
            raise ValueError("committed prompt must end with a newline")
        write_text_new(temp_root / "prompt.txt", prompt)
        input_facts = probe(temp_root / "input_video.mp4", INPUT_SIZE)
        target_facts = probe(temp_root / "target_video.mp4", TARGET_SIZE)
        reference_facts = probe(temp_root / "reference" / "auxiliary.mp4", REFERENCE_SIZE)
        metadata = build_metadata(
            sample=sample,
            sample_id=sample_id,
            commit=commit,
            selection_sha256=selection_sha256,
            input_facts=input_facts,
            target_facts=target_facts,
            reference_facts=reference_facts,
            reference_path=temp_root / "reference" / "auxiliary.mp4",
        )
        write_text_new(temp_root / "metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        validate_sample_directory(temp_root, expected_commit=commit)
        temp_root.rename(destination)
        temp_parent.rmdir()
    except Exception:
        shutil.rmtree(temp_parent, ignore_errors=True)
        raise
    return {
        "sample_id": sample_id,
        "status": "created",
        "created": True,
        "payload_bytes": sum(path.stat().st_size for path in destination.rglob("*") if path.is_file()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--sample-stop", type=int)
    args = parser.parse_args()
    require_clean_commit(args.expected_commit)
    if not args.source_root.is_dir() or args.source_root.is_symlink():
        raise ValueError("source root must be a real directory on the authorized worker")
    selection_bytes = args.selection.read_bytes()
    selection = json.loads(selection_bytes)
    samples = validate_selection(selection)
    sample_stop = len(samples) if args.sample_stop is None else args.sample_stop
    if not 0 <= args.sample_start < sample_stop <= len(samples):
        raise ValueError("sample range is outside the validated selection")
    selected_samples = samples[args.sample_start:sample_stop]
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.output_root.is_symlink():
        raise ValueError("output root must not be a symlink")
    allowed = {f"{TASK_SLUG}_{index:09d}" for index in range(len(samples))}
    existing = {path.name for path in args.output_root.iterdir()}
    if not existing.issubset(allowed):
        raise ValueError("output root contains an unexpected entry")
    selection_sha256 = sha256_bytes(selection_bytes)
    rows = [
        generate_one(
            sample,
            source_root=args.source_root,
            output_root=args.output_root,
            commit=args.expected_commit,
            selection_sha256=selection_sha256,
        )
        for sample in selected_samples
    ]
    report = {
        "schema": "task328-generation/1",
        "commit": args.expected_commit,
        "selection_sha256": selection_sha256,
        "sample_count": len(rows),
        "created_count": sum(bool(row["created"]) for row in rows),
        "rows": rows,
    }
    print(canonical_json(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
