from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from core import validate_metadata

EXPECTED_PROMPT = "Given event-camera frames that visualize brightness changes as sparse light and dark edges, contours, and corners rather than normal RGB images, render the publisher-provided object mask, 3D bounding box, and 6D pose over each frame without any in-frame text labels or legend. Use one fixed object-identity color for each mask and its matching 3D box across all frames: object 1 amber RGB(255,194,66), object 2 cyan RGB(62,207,255), object 3 pink RGB(255,99,146), object 4 light green RGB(155,235,120), and object 5 purple RGB(198,142,255). Independently draw the 6D pose axes as +X red RGB(255,70,70), +Y green RGB(80,235,105), and +Z blue RGB(70,145,255) in the fixed camera coordinate system, with a white origin dot outlined in black."
EXPECTED_OBJECT_COLORS = [
    {"object_index": 1, "name": "amber", "rgb": [255, 194, 66], "applies_to": ["mask", "3d_box"]},
    {"object_index": 2, "name": "cyan", "rgb": [62, 207, 255], "applies_to": ["mask", "3d_box"]},
    {"object_index": 3, "name": "pink", "rgb": [255, 99, 146], "applies_to": ["mask", "3d_box"]},
    {"object_index": 4, "name": "light green", "rgb": [155, 235, 120], "applies_to": ["mask", "3d_box"]},
    {"object_index": 5, "name": "purple", "rgb": [198, 142, 255], "applies_to": ["mask", "3d_box"]},
]
EXPECTED_AXIS_COLORS = [
    {"axis": "+X", "name": "red", "rgb": [255, 70, 70]},
    {"axis": "+Y", "name": "green", "rgb": [80, 235, 105]},
    {"axis": "+Z", "name": "blue", "rgb": [70, 145, 255]},
]
EXPECTED_AXIS_ORIGIN = {"fill_rgb": [255, 255, 255], "outline_rgb": [0, 0, 0]}
EXPECTED_TEXT_POLICY = "no in-frame object labels, class labels, or legend"
REQUIRED = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def independent_probe(ffprobe: str, path: Path) -> dict[str, Any]:
    payload = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)
    ]))
    streams = payload.get("streams", [])
    video = [item for item in streams if item.get("codec_type") == "video"]
    audio = [item for item in streams if item.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"{path}: expected one video stream and no audio")
    stream = video[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    observed = {
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream.get("nb_read_frames", 0)),
    }
    expected = {"codec": "h264", "pixel_format": "yuv420p", "width": 640, "height": 360, "fps": 30.0, "num_frames": 81}
    if observed != expected:
        raise ValueError(f"{path}: media mismatch {observed}")
    return observed


def audit(output_dir: Path, selection: dict[str, Any], ffprobe: str, expected_commit: str) -> dict[str, Any]:
    if selection.get("schema") != "epose-selection/1" or not isinstance(selection.get("samples"), list):
        raise ValueError("invalid selection manifest")
    selected = {item["sample_id"]: item for item in selection["samples"]}
    if len(selected) != len(selection["samples"]):
        raise ValueError("selection contains duplicate sample IDs")
    observed_dirs = sorted(item for item in output_dir.iterdir() if item.is_dir() and not item.name.startswith("."))
    observed_ids = {item.name for item in observed_dirs}
    if observed_ids != set(selected):
        missing = sorted(set(selected) - observed_ids)
        extra = sorted(observed_ids - set(selected))
        raise ValueError(f"output/selection identity mismatch; missing={missing}, extra={extra}")
    records = []
    fingerprints: set[str] = set()
    source_windows: set[tuple[str, str, int, int]] = set()
    bbox_issue_samples = []
    split_by_archive: dict[str, str] = {}
    split_by_sequence_group: dict[tuple[str, str], str] = {}
    for sample_dir in observed_dirs:
        if sample_dir.name not in selected:
            raise ValueError(f"unexpected sample directory: {sample_dir.name}")
        if {item.name for item in sample_dir.iterdir()} != REQUIRED:
            raise ValueError(f"{sample_dir}: exact four-file contract failed")
        prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").rstrip("\n")
        if prompt != EXPECTED_PROMPT:
            raise ValueError(f"{sample_dir}: Prompt drift")
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=sample_dir.name, expected_commit=expected_commit, require_1_2=True)
        candidate = selected[sample_dir.name]
        if metadata["source"]["split"] != candidate["split"]:
            raise ValueError(f"{sample_dir}: split identity mismatch")
        archive = candidate["archive"]
        sequence_group = (archive, candidate["sequence"])
        if archive in split_by_archive and split_by_archive[archive] != candidate["split"]:
            raise ValueError(f"{sample_dir}: archive group crossed splits")
        if sequence_group in split_by_sequence_group and split_by_sequence_group[sequence_group] != candidate["split"]:
            raise ValueError(f"{sample_dir}: sequence group crossed splits")
        split_by_archive[archive] = candidate["split"]
        split_by_sequence_group[sequence_group] = candidate["split"]
        frames = metadata["optional"]["frame_ids"]
        if frames != candidate["frame_ids"] or len(frames) != 81 or frames != list(range(frames[0], frames[0] + 81)):
            raise ValueError(f"{sample_dir}: source/metadata 81-frame identity mismatch")
        if metadata["optional"]["prompt"] != EXPECTED_PROMPT or metadata["optional"]["box_truth_source"] != "publisher MAT keypointprojections only":
            raise ValueError(f"{sample_dir}: truth-source contract mismatch")
        if (
            metadata["optional"].get("object_identity_color_policy") != EXPECTED_OBJECT_COLORS
            or metadata["optional"].get("axis_color_policy") != EXPECTED_AXIS_COLORS
            or metadata["optional"].get("axis_origin") != EXPECTED_AXIS_ORIGIN
            or metadata["optional"].get("text_policy") != EXPECTED_TEXT_POLICY
        ):
            raise ValueError(f"{sample_dir}: color/text rendering policy drift")
        object_count = int(candidate["object_count"])
        identity_arrays = (
            metadata["optional"]["mask_sha256_by_frame_object"],
            metadata["optional"]["keypoint_block_sha256_by_frame_object"],
            metadata["optional"]["pose_block_sha256_by_frame_object"],
            metadata["optional"]["class_indices_by_frame"],
        )
        if len(metadata["optional"]["event_frame_sha256"]) != 81 or len(metadata["optional"]["mat_sha256"]) != 81 or any(len(values) != 81 for values in identity_arrays):
            raise ValueError(f"{sample_dir}: source identity arrays incomplete")
        if any(len(per_frame) != object_count for values in identity_arrays for per_frame in values):
            raise ValueError(f"{sample_dir}: per-object identity cardinality mismatch")
        if any(len(set(per_frame)) != object_count for values in identity_arrays[1:3] for per_frame in values):
            raise ValueError(f"{sample_dir}: MAT keypoint/pose blocks are not independently identifiable")
        if any(values != identity_arrays[3][0] for values in identity_arrays[3]):
            raise ValueError(f"{sample_dir}: class identity is not stable over 81 frames")
        pose_diagnostics = metadata["optional"]["pose_diagnostics_by_frame_object"]
        if len(pose_diagnostics) != 81 or any(len(values) != object_count for values in pose_diagnostics):
            raise ValueError(f"{sample_dir}: pose diagnostics cardinality mismatch")
        if metadata["optional"]["pose_validity_policy"] != "publisher MAT pose rendered without normalization; require finite homogeneous object-to-camera block, positive camera Z, determinant in [0.75,1.25], and condition number <=2.0":
            raise ValueError(f"{sample_dir}: pose validity policy drift")
        for values in pose_diagnostics:
            for diagnostic in values:
                if not 0.75 <= float(diagnostic["determinant"]) <= 1.25 or float(diagnostic["condition_number"]) > 2.0 or float(diagnostic["camera_z"]) <= 0:
                    raise ValueError(f"{sample_dir}: invalid publisher pose diagnostic")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate sample fingerprint: {fingerprint}")
        fingerprints.add(fingerprint)
        window = (candidate["archive"], candidate["sequence"], frames[0], frames[-1])
        if window in source_windows:
            raise ValueError(f"duplicate source window: {window}")
        source_windows.add(window)
        input_probe = independent_probe(ffprobe, sample_dir / "input_video.mp4")
        target_probe = independent_probe(ffprobe, sample_dir / "target_video.mp4")
        if input_probe != target_probe:
            raise ValueError(f"{sample_dir}: Input/Target media mismatch")
        input_sha = sha256_file(sample_dir / "input_video.mp4")
        target_sha = sha256_file(sample_dir / "target_video.mp4")
        if input_sha == target_sha:
            raise ValueError(f"{sample_dir}: overlay target unexpectedly byte-identical to input")
        discrepancies = metadata["optional"]["bbox_txt_mat_discrepancies"]
        if candidate["sequence"] == "five_obj_clut/r_01_gl":
            affected = {(int(item["frame_id"]), int(item["object_index"])) for item in discrepancies}
            expected = {(frame, object_index) for frame in frames for object_index in (4, 5)}
            if affected != expected or not all(
                item["sequence"] == candidate["sequence"]
                and item["duplicates_third_txt_row"]
                and item["independent_mat_block"]
                and item["truth_source"] == "publisher MAT keypointprojections"
                for item in discrepancies
            ):
                raise ValueError(f"{sample_dir}: known bbox defect coverage is incomplete")
            bbox_issue_samples.append(sample_dir.name)
        records.append({
            "sample_id": sample_dir.name,
            "stratum": candidate["stratum"],
            "fingerprint": fingerprint,
            "input_sha256": input_sha,
            "target_sha256": target_sha,
            "prompt_sha256": sha256_file(sample_dir / "prompt.txt"),
            "metadata_sha256": sha256_file(sample_dir / "metadata.json"),
            "bbox_discrepancy_count": len(discrepancies),
        })
    if not records:
        raise ValueError("audit found no samples")
    return {
        "schema": "task-414-independent-audit/1",
        "status": "PASS",
        "expected_commit": expected_commit,
        "sample_count": len(records),
        "four_file_payload_count": len(records) * 4,
        "unique_fingerprint_count": len(fingerprints),
        "unique_source_window_count": len(source_windows),
        "bbox_issue_samples": bbox_issue_samples,
        "records": records,
        "checks": ["complete-selection", "four-file-contract", "metadata-1.2", "pipeline-commit", "prompt", "color-text-rendering-policy", "81-frame-source-identity", "per-object-mat-mask-pose-identity", "raw-publisher-pose-validity", "split-group-isolation", "media", "unique-fingerprint", "unique-source-window", "known-bbox-truth-source"],
    }
