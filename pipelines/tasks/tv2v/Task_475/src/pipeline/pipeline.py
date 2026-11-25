"""Formal deterministic Task_475 generation and machine audit."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from core import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import (
    CLIP_LENGTH,
    DATASET_NAME,
    FPS,
    FRONT_FOV_CENSUS_CONTRACT_DIGEST,
    FRONT_FOV_RENDERER_CONTRACT_DIGEST,
    GATE_B_SELECTION,
    INPUT_HEIGHT,
    INPUT_VIDEO_CRF,
    INPUT_WIDTH,
    PIPELINE_VERSION,
    PROMPT,
    REPOSITORY_ROOT,
    SOURCE_INVENTORY_DIGEST,
    TARGET_HEIGHT,
    TARGET_VIDEO_CRF,
    TARGET_WIDTH,
    TASK_ID,
    TASK_NAME,
    TASK_ROOT,
)
from .render import (
    camera_forward_yaw,
    camera_horizontal_fov,
    encode_video,
    ffprobe,
    front_fov_contract,
    radar_resolution,
    render_camera,
    render_radar,
)
from .source import (
    Candidate,
    build_roster,
    cache_path,
    load_inventory,
    materialize_candidate,
    sha256_file,
    unsigned_s3_client,
)

CANONICAL_FILES = (
    "input_video.mp4",
    "metadata.json",
    "prompt.txt",
    "target_video.mp4",
)


def sample_id(candidate: Candidate) -> str:
    if candidate.reserve or candidate.canonical_ordinal < 0:
        raise ValueError("reserve candidates do not receive canonical sample IDs")
    return f"{TASK_ID}_{TASK_NAME}_{candidate.canonical_ordinal:09d}"


def _write_no_overwrite(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite different file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _media_source_records(
    candidate: Candidate,
    source_records: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    prefix = f"{candidate.sequence}/"
    return [
        source_records[key]
        for key in sorted(source_records)
        if key.startswith(prefix) and "/calib/" not in key
    ]


def _calibration_records(
    candidate: Candidate,
    source_records: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    result = {}
    for name in ("P_camera.txt", "T_camera_lidar.txt", "T_radar_lidar.txt"):
        key = f"{candidate.sequence}/calib/{name}"
        result[name] = source_records[key]
    return result


def _metadata(
    candidate: Candidate,
    source_records: dict[str, dict[str, Any]],
    commit: str,
    yaw: float,
    horizontal_fov: dict[str, float | int],
) -> dict[str, Any]:
    identifier = sample_id(candidate)
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": identifier,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": DATASET_NAME,
            "split": candidate.split,
            "sample_id": (
                f"{candidate.sequence}:{candidate.start_radar_timestamp_us}"
            ),
            "uri": f"s3://boreas/{candidate.sequence}/",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": INPUT_WIDTH,
                "height": INPUT_HEIGHT,
                "fps": float(FPS),
                "num_frames": CLIP_LENGTH,
            },
            "target": {
                "file": "target_video.mp4",
                "width": TARGET_WIDTH,
                "height": TARGET_HEIGHT,
                "fps": float(FPS),
                "num_frames": CLIP_LENGTH,
            },
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": {
            "canonical_ordinal": candidate.canonical_ordinal,
            "sequence": candidate.sequence,
            "sequence_window_round_index": candidate.sequence_window_round_index,
            "radar_timestamps_us": list(candidate.radar_timestamps_us),
            "camera_timestamps_us": list(candidate.camera_timestamps_us),
            "pair_abs_deltas_us": list(candidate.pair_abs_deltas_us),
            "radar_gaps_us": list(candidate.radar_gaps_us),
            "camera_pose_speed_mps": list(candidate.camera_pose_speed_mps),
            "source_objects": _media_source_records(candidate, source_records),
            "calibration": _calibration_records(candidate, source_records),
            "camera_forward_yaw_rad": round(yaw, 12),
            "camera_horizontal_fov": horizontal_fov,
            "front_fov_census_contract_sha256": FRONT_FOV_CENSUS_CONTRACT_DIGEST,
            "front_fov_renderer_contract_sha256": (
                FRONT_FOV_RENDERER_CONTRACT_DIGEST
            ),
            "radar_resolution_m_per_bin": [
                radar_resolution(timestamp)
                for timestamp in candidate.radar_timestamps_us
            ],
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
        metadata
    )
    validate_metadata(
        metadata,
        sample_id=identifier,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def _validate_media_probe(
    path: Path,
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    probe = ffprobe(path)
    if (
        probe["codec_name"] != "h264"
        or probe["pix_fmt"] != "yuv420p"
        or int(probe["width"]) != width
        or int(probe["height"]) != height
        or probe["r_frame_rate"] != "4/1"
        or int(probe["nb_read_frames"]) != CLIP_LENGTH
    ):
        raise ValueError(f"media contract mismatch: {path}: {probe}")
    return probe


def _expected_metadata_facts(
    candidate: Candidate,
    source_records: dict[str, dict[str, Any]],
    yaw: float,
    horizontal_fov: dict[str, float | int],
) -> dict[str, Any]:
    return {
        "canonical_ordinal": candidate.canonical_ordinal,
        "sequence": candidate.sequence,
        "sequence_window_round_index": candidate.sequence_window_round_index,
        "radar_timestamps_us": list(candidate.radar_timestamps_us),
        "camera_timestamps_us": list(candidate.camera_timestamps_us),
        "pair_abs_deltas_us": list(candidate.pair_abs_deltas_us),
        "radar_gaps_us": list(candidate.radar_gaps_us),
        "camera_pose_speed_mps": list(candidate.camera_pose_speed_mps),
        "source_objects": _media_source_records(candidate, source_records),
        "calibration": _calibration_records(candidate, source_records),
        "camera_forward_yaw_rad": round(yaw, 12),
        "camera_horizontal_fov": horizontal_fov,
        "front_fov_census_contract_sha256": FRONT_FOV_CENSUS_CONTRACT_DIGEST,
        "front_fov_renderer_contract_sha256": FRONT_FOV_RENDERER_CONTRACT_DIGEST,
        "radar_resolution_m_per_bin": [
            radar_resolution(timestamp) for timestamp in candidate.radar_timestamps_us
        ],
    }


def validate_existing_sample(
    root: Path,
    candidate: Candidate,
    source_records: dict[str, dict[str, Any]],
    commit: str,
    yaw: float,
    horizontal_fov: dict[str, float | int],
) -> dict[str, Any]:
    names = sorted(path.name for path in root.iterdir() if path.is_file())
    if names != sorted(CANONICAL_FILES):
        raise ValueError(f"existing sample violates four-file contract: {root}")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=commit,
        require_1_2=True,
    )
    if metadata["optional"] != _expected_metadata_facts(
        candidate, source_records, yaw, horizontal_fov
    ):
        raise ValueError(f"existing sample source identity mismatch: {root}")
    if (root / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
        raise ValueError(f"existing sample Prompt mismatch: {root}")
    _validate_media_probe(
        root / "input_video.mp4", width=INPUT_WIDTH, height=INPUT_HEIGHT
    )
    _validate_media_probe(
        root / "target_video.mp4", width=TARGET_WIDTH, height=TARGET_HEIGHT
    )
    return metadata


def generate_one(
    output_root: Path,
    raw_cache: Path,
    candidate: Candidate,
    inventory: dict[str, Any],
    commit: str,
    client,
) -> str:
    identifier = sample_id(candidate)
    final_root = output_root / identifier
    source_records = materialize_candidate(
        candidate, raw_cache, inventory, client=client
    )
    yaw = camera_forward_yaw(raw_cache, candidate.sequence)
    horizontal_fov = camera_horizontal_fov(raw_cache, candidate.sequence)
    front_fov_contract(horizontal_fov)
    if final_root.exists():
        validate_existing_sample(
            final_root,
            candidate,
            source_records,
            commit,
            yaw,
            horizontal_fov,
        )
        return "skipped-valid"

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_root = output_root / f".{identifier}.tmp"
    if temporary_root.exists():
        raise FileExistsError(f"temporary sample already exists: {temporary_root}")
    temporary_root.mkdir()
    work_root = output_root.parent / ".task475-frame-work"
    try:
        camera_frames = []
        radar_frames = []
        for camera_timestamp, radar_timestamp in zip(
            candidate.camera_timestamps_us, candidate.radar_timestamps_us
        ):
            camera_frames.append(
                render_camera(
                    cache_path(
                        raw_cache,
                        f"{candidate.sequence}/camera/{camera_timestamp}.png",
                    )
                )
            )
            radar_frame, _statistics = render_radar(
                cache_path(
                    raw_cache,
                    f"{candidate.sequence}/radar/{radar_timestamp}.png",
                ),
                radar_timestamp,
                yaw,
                horizontal_fov,
            )
            radar_frames.append(radar_frame)
        encode_video(
            camera_frames,
            temporary_root / "input_video.mp4",
            work_root,
            crf=INPUT_VIDEO_CRF,
        )
        encode_video(
            radar_frames,
            temporary_root / "target_video.mp4",
            work_root,
            crf=TARGET_VIDEO_CRF,
        )
        (temporary_root / "prompt.txt").write_text(
            PROMPT, encoding="utf-8", newline="\n"
        )
        metadata = _metadata(
            candidate, source_records, commit, yaw, horizontal_fov
        )
        (temporary_root / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if sorted(path.name for path in temporary_root.iterdir()) != sorted(
            CANONICAL_FILES
        ):
            raise ValueError("temporary sample violates four-file contract")
        temporary_root.replace(final_root)
        return "created"
    except Exception:
        if (
            temporary_root.exists()
            and temporary_root.parent.resolve() == output_root.resolve()
        ):
            shutil.rmtree(temporary_root)
        raise


def _decode_video(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) != CLIP_LENGTH:
        raise ValueError(f"decoded frame-count mismatch: {path}: {len(frames)}")
    return frames


def _frame_error(
    observed: list[np.ndarray], expected: list[np.ndarray]
) -> dict[str, float | int]:
    if len(observed) != len(expected):
        raise ValueError("frame sequence length mismatch")
    differences = []
    maxima = []
    for observed_frame, expected_frame in zip(observed, expected):
        if observed_frame.ndim == 3 and expected_frame.ndim == 2:
            expected_frame = cv2.cvtColor(expected_frame, cv2.COLOR_GRAY2BGR)
        if observed_frame.shape != expected_frame.shape:
            raise ValueError("decoded frame geometry mismatch")
        delta = np.abs(
            observed_frame.astype(np.int16) - expected_frame.astype(np.int16)
        )
        differences.append(float(delta.mean()))
        maxima.append(int(delta.max()))
    return {
        "maximum_frame_mean_absolute_error": round(max(differences), 6),
        "maximum_pixel_absolute_error": max(maxima),
    }


def audit_sample(
    output_root: Path,
    raw_cache: Path,
    candidate: Candidate,
    inventory: dict[str, Any],
    commit: str,
    client,
) -> dict[str, Any]:
    root = output_root / sample_id(candidate)
    source_records = materialize_candidate(
        candidate, raw_cache, inventory, client=client
    )
    yaw = camera_forward_yaw(raw_cache, candidate.sequence)
    horizontal_fov = camera_horizontal_fov(raw_cache, candidate.sequence)
    front_fov_contract(horizontal_fov)
    metadata = validate_existing_sample(
        root,
        candidate,
        source_records,
        commit,
        yaw,
        horizontal_fov,
    )
    expected_input = [
        render_camera(
            cache_path(
                raw_cache,
                f"{candidate.sequence}/camera/{timestamp}.png",
            )
        )
        for timestamp in candidate.camera_timestamps_us
    ]
    expected_target = []
    radar_statistics = []
    for timestamp in candidate.radar_timestamps_us:
        frame, statistics = render_radar(
            cache_path(
                raw_cache,
                f"{candidate.sequence}/radar/{timestamp}.png",
            ),
            timestamp,
            yaw,
            horizontal_fov,
        )
        expected_target.append(frame)
        radar_statistics.append(statistics)
    observed_input = _decode_video(root / "input_video.mp4")
    observed_target = _decode_video(root / "target_video.mp4")
    input_error = _frame_error(observed_input, expected_input)
    target_error = _frame_error(observed_target, expected_target)
    if input_error["maximum_frame_mean_absolute_error"] > 3.0:
        raise ValueError(f"input/source decoded agreement failure: {root}")
    if target_error["maximum_frame_mean_absolute_error"] > 2.0:
        raise ValueError(f"target/source decoded agreement failure: {root}")
    if any(
        item["standard_deviation"] <= 0 or item["nonzero_fraction"] <= 0.01
        for item in radar_statistics
    ):
        raise ValueError(f"blank or constant radar Target: {root}")
    if any(item["nonzero_outside_fov"] != 0 for item in radar_statistics):
        raise ValueError(f"radar Target leaked outside calibrated front FOV: {root}")
    files = {
        name: {
            "bytes": (root / name).stat().st_size,
            "sha256": sha256_file(root / name),
        }
        for name in CANONICAL_FILES
    }
    return {
        "sample_id": root.name,
        "split": candidate.split,
        "sequence": candidate.sequence,
        "canonical_ordinal": candidate.canonical_ordinal,
        "sequence_window_round_index": candidate.sequence_window_round_index,
        "mean_camera_pose_speed_mps": round(
            sum(candidate.camera_pose_speed_mps)
            / len(candidate.camera_pose_speed_mps),
            6,
        ),
        "maximum_pair_delta_us": max(candidate.pair_abs_deltas_us),
        "radar_gaps_us": list(candidate.radar_gaps_us),
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
        "input_source_decoded_agreement": input_error,
        "target_source_decoded_agreement": target_error,
        "radar_frame_statistics": radar_statistics,
        "machine_qc": "PASS",
    }


def parse_sample_indices(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample indices must be integers") from error
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("sample indices must be non-empty and unique")
    if any(index < 0 or index >= 10_000 for index in values):
        raise argparse.ArgumentTypeError("sample indices must be in [0, 9999]")
    return values


def _select_candidates(
    roster: list[Candidate],
    *,
    num_samples: int | None,
    sample_indices: list[int] | None,
    gate_b_selection: bool,
) -> list[Candidate]:
    if gate_b_selection:
        indices = [item["ordinal"] for item in GATE_B_SELECTION]
    elif sample_indices is not None:
        indices = sample_indices
    elif num_samples is not None:
        if num_samples < 1 or num_samples > len(roster):
            raise ValueError(f"--num-samples must be in [1, {len(roster)}]")
        indices = list(range(num_samples))
    else:
        indices = list(range(len(roster)))
    by_ordinal = {item.canonical_ordinal: item for item in roster}
    return [by_ordinal[index] for index in indices]


def run(args: argparse.Namespace) -> dict[str, Any]:
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    inventory = load_inventory()
    raw_cache = args.raw_cache.resolve()
    roster, reserve = build_roster(raw_cache, inventory)
    selected = _select_candidates(
        roster,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
        gate_b_selection=args.gate_b_selection,
    )
    plan = {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "producing_commit": commit,
        "source_inventory_digest_sha256": SOURCE_INVENTORY_DIGEST,
        "primary_count": len(roster),
        "reserve_count": len(reserve),
        "selected_ordinals": [item.canonical_ordinal for item in selected],
        "selected_sample_ids": [sample_id(item) for item in selected],
    }
    if args.plan_only:
        return {"status": "PLAN_PASS", **plan}

    output_root = args.output_root.resolve()
    client = unsigned_s3_client()
    created = 0
    skipped = 0
    for candidate in selected:
        disposition = generate_one(
            output_root,
            raw_cache,
            candidate,
            inventory,
            commit,
            client,
        )
        created += disposition == "created"
        skipped += disposition == "skipped-valid"
    samples = [
        audit_sample(
            output_root,
            raw_cache,
            candidate,
            inventory,
            commit,
            client,
        )
        for candidate in selected
    ]
    fingerprints = [item["sample_fingerprint"] for item in samples]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample fingerprint in selected output")
    audit = {
        "schema": "task475-machine-audit/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "producing_commit": commit,
        "source_inventory_digest_sha256": SOURCE_INVENTORY_DIGEST,
        "selection": plan,
        "created": created,
        "skipped_valid": skipped,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * 4,
        "payload_bytes": sum(
            value["bytes"]
            for sample in samples
            for value in sample["files"].values()
        ),
        "unique_fingerprints": True,
        "sequence_exclusive_split": True,
        "selection_is_target_independent": True,
        "overall": "PASS",
        "samples": samples,
    }
    if args.audit_output is not None:
        _write_no_overwrite(
            args.audit_output.resolve(),
            (json.dumps(audit, indent=2, ensure_ascii=False) + "\n").encode(),
        )
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task_475 Boreas V2V samples"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=TASK_ROOT / "outputs",
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=TASK_ROOT / "raw_cache",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-indices", type=parse_sample_indices)
    selection.add_argument("--gate-b-selection", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
