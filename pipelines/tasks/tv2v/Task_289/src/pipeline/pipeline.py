"""Task_289 deterministic four-file generation."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import boto3

from core.base import (
    compute_sample_fingerprint,
    sha256_file,
    validate_sample,
    video_metadata,
)

from .config import (
    BAR_BACKGROUND_RGB,
    BAR_MISTAKE_RGB,
    BAR_NEUTRAL_RGB,
    BAR_OK_RGB,
    OUTPUT_NUM_FRAMES,
    OUTPUT_VIDEO_FPS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_FRAME_STEP,
    SOURCE_VIDEO_FPS,
    TASK_ID,
    TASK_NAME,
)
from .manifest import load_manifest, select_candidates
from .render import bar_geometry, extract_sampled_window, render_video
from .s3io import download_raw_clip, inspect_s3_sample, upload_sample
from .semantic import sampled_annotation_segments


def raw_expected_metadata(candidate: dict, process: dict) -> dict[str, str]:
    return {
        "candidate-id": candidate.get("parent_source_id", candidate["source_id"]),
        "upstream-sha256": candidate["upstream"]["sha256"],
        "crop-start-60": str(process["crop"]["source_start_frame_60"]),
        "crop-end-60": str(process["crop"]["source_end_frame_60_exclusive"]),
        "crop-boundary-policy": str(process["crop"]["boundary_policy"]),
        "frame-count": str(process["expected_num_frames"]),
        "fps": str(SOURCE_VIDEO_FPS),
    }


def validate_raw_head(head: dict, candidate: dict, process: dict) -> str:
    observed = head.get("Metadata", {})
    for key, value in raw_expected_metadata(candidate, process).items():
        if observed.get(key) != value:
            raise ValueError(f"Raw clip metadata mismatch for {key}")
    clip_sha = observed.get("clip-sha256")
    if not clip_sha or len(clip_sha) != 64:
        raise ValueError("Raw clip lacks SHA-256 metadata")
    return clip_sha


def task_optional(
    candidate: dict,
    process: dict,
    raw_clip: dict[str, Any],
    input_media: dict,
) -> dict[str, Any]:
    window = candidate["window"]
    source_start = int(window["source_start_frame"])
    source_end = int(window["source_end_frame_exclusive"])
    annotation_arguments = {
        "source_start_frame": source_start,
        "source_end_frame_exclusive": source_end,
        "source_frame_step": SOURCE_FRAME_STEP,
        "output_frames": OUTPUT_NUM_FRAMES,
    }
    window_metadata = {
        key: value for key, value in window.items() if key != "state_runs"
    }
    window_metadata.update(
        {
            "source_fps": SOURCE_VIDEO_FPS,
            "output_fps": OUTPUT_VIDEO_FPS,
            "output_duration_seconds": OUTPUT_NUM_FRAMES / OUTPUT_VIDEO_FPS,
            "sampling_policy": "contiguous-486-source-frames-every-sixth-frame-v1",
        }
    )
    return {
        "sequence_id": candidate["sequence_id"],
        "parent_source_id": candidate["parent_source_id"],
        "view": candidate["view"],
        "upstream": candidate["upstream"],
        "raw_clip": raw_clip,
        "assembly_crop": process["crop"],
        "semantic_window": window_metadata,
        "coarse_segments": sampled_annotation_segments(
            process["coarse_segments"], **annotation_arguments
        ),
        "fine_segments": sampled_annotation_segments(
            process["fine_segments"], **annotation_arguments
        ),
        "mistake_segments": sampled_annotation_segments(
            process["mistake_segments"], **annotation_arguments
        ),
        "state_runs": window["state_runs"],
        "status_bar": status_bar_metadata(input_media),
    }


def status_bar_metadata(input_media: dict[str, Any]) -> dict[str, Any]:
    geometry = bar_geometry(int(input_media["width"]), int(input_media["height"]))
    return {
        "position": "top",
        "x": geometry["x"],
        "y": geometry["y"],
        "width": geometry["width"],
        "height": geometry["height"],
        "font_family": "Aileron",
        "font_source": "Pillow 12.3.0 bundled default",
        "background_rgb": list(BAR_BACKGROUND_RGB),
        "neutral_rgb": list(BAR_NEUTRAL_RGB),
        "ok_rgb": list(BAR_OK_RGB),
        "mistake_rgb": list(BAR_MISTAKE_RGB),
    }


def validate_task_sample(
    directory: Path,
    candidate: dict,
    process: dict,
    *,
    expected_commit: str,
) -> dict[str, Any]:
    metadata = validate_sample(directory, expected_commit)
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("task-wide Prompt bytes drifted")
    validate_task_metadata(metadata, candidate, process)
    return metadata


def validate_task_metadata(
    metadata: dict[str, Any], candidate: dict, process: dict
) -> None:
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("sample task identity drift")
    if metadata["source"]["sample_id"] != candidate["source_id"]:
        raise ValueError("sample source ID drift")
    if metadata["source"]["uri"] != candidate["raw_clip_uri"]:
        raise ValueError("sample Raw URI drift")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if int(media["num_frames"]) != OUTPUT_NUM_FRAMES:
            raise ValueError(f"sample {role} frame-count drift")
        if abs(float(media["fps"]) - OUTPUT_VIDEO_FPS) > 0.01:
            raise ValueError(f"sample {role} FPS drift")
    if metadata["media"]["input"] != {
        **metadata["media"]["target"],
        "file": "input_video.mp4",
    }:
        raise ValueError("sample Input/Target media are not frame-aligned")

    raw_clip = metadata["optional"].get("raw_clip")
    if not isinstance(raw_clip, dict) or list(raw_clip) != [
        "size",
        "sha256",
        "version_id",
    ]:
        raise ValueError("sample Raw clip identity is malformed")
    if (
        not isinstance(raw_clip["size"], int)
        or raw_clip["size"] <= 0
        or not isinstance(raw_clip["sha256"], str)
        or len(raw_clip["sha256"]) != 64
        or not isinstance(raw_clip["version_id"], str)
        or not raw_clip["version_id"]
    ):
        raise ValueError("sample Raw clip identity is incomplete")
    expected = task_optional(
        candidate,
        process,
        raw_clip,
        metadata["media"]["input"],
    )
    if metadata["optional"] != expected:
        raise ValueError("sample semantic-window metadata drift")


class Task289Pipeline:
    def __init__(
        self,
        manifest_path: Path,
        output: Path,
        *,
        commit: str,
        s3_client=None,
        output_s3_prefix: str | None = None,
        cleanup_uploaded: bool = False,
    ):
        self.manifest_path = manifest_path
        self.manifest = load_manifest(manifest_path)
        self.output = output
        self.commit = commit
        self.s3 = s3_client or boto3.client("s3")
        self.output_s3_prefix = output_s3_prefix
        self.cleanup_uploaded = cleanup_uploaded
        if cleanup_uploaded and not output_s3_prefix:
            raise ValueError("cleanup_uploaded requires output_s3_prefix")

    def generate_one(
        self,
        candidate: dict,
        process: dict,
        *,
        raw_source: Path | None = None,
        raw_head: dict[str, Any] | None = None,
    ) -> Path:
        sample_id = candidate["sample_id"]
        destination = self.output / sample_id
        if destination.exists():
            validate_task_sample(
                destination, candidate, process, expected_commit=self.commit
            )
            return destination
        if raw_source is None or raw_head is None:
            raise ValueError("missing sample requires one validated cached Raw clip")
        self.output.mkdir(parents=True, exist_ok=True)
        parent = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=self.output))
        temporary = parent / sample_id
        temporary.mkdir()
        try:
            input_video = temporary / "input_video.mp4"
            input_media = extract_sampled_window(
                raw_source,
                input_video,
                source_start_frame=int(candidate["window"]["source_start_frame"]),
            )
            state_runs = candidate["window"]["state_runs"]
            target_video = temporary / "target_video.mp4"
            render_result = render_video(
                input_video,
                target_video,
                state_runs,
                expected_num_frames=OUTPUT_NUM_FRAMES,
            )
            target_media = render_result["media"]
            for key in ("width", "height", "num_frames"):
                if int(input_media[key]) != int(target_media[key]):
                    raise ValueError(f"Input/Target {key} mismatch")
            if abs(float(input_media["fps"]) - float(target_media["fps"])) > 0.01:
                raise ValueError("Input/Target FPS mismatch")
            raw_identity = {
                "size": int(raw_head["ContentLength"]),
                "sha256": str(raw_head["Metadata"]["clip-sha256"]),
                "version_id": str(raw_head.get("VersionId") or ""),
            }
            optional = task_optional(candidate, process, raw_identity, input_media)
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "Assembly101",
                    "split": candidate["annotation_split"],
                    "sample_id": candidate["source_id"],
                    "uri": candidate["raw_clip_uri"],
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
            (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            validate_task_sample(
                temporary, candidate, process, expected_commit=self.commit
            )
            temporary.rename(destination)
            parent.rmdir()
            return destination
        except Exception:
            shutil.rmtree(parent, ignore_errors=True)
            raise

    def run(
        self, *, num_samples: int | None = None, source_ids: list[str] | None = None
    ) -> dict[str, Any]:
        selected = select_candidates(
            self.manifest, num_samples=num_samples, source_ids=source_ids
        )
        processes = self.manifest["processes"]
        counts: dict[str, Any] = {
            "processed": 0,
            "skipped": 0,
            "uploaded": 0,
            "cleaned": 0,
            "failed": 0,
            "s3_samples": [],
        }
        with tempfile.TemporaryDirectory(prefix="task289-raw-cache-") as cache_name:
            cache_root = Path(cache_name)
            cached_process_index: int | None = None
            raw_cache: dict[str, tuple[Path, dict[str, Any]]] = {}
            for candidate in selected:
                process_index = int(candidate["process_index"])
                process = processes[process_index]
                try:
                    if self.output_s3_prefix:
                        remote = inspect_s3_sample(
                            self.s3,
                            self.output_s3_prefix,
                            candidate["sample_id"],
                            expected_commit=self.commit,
                        )
                        if remote["status"] == "complete":
                            if remote["prompt"] != PROMPT + "\n":
                                raise ValueError(
                                    "complete S3 sample Prompt bytes drifted"
                                )
                            validate_task_metadata(
                                remote["metadata"], candidate, process
                            )
                            counts["skipped"] += 1
                            counts["s3_samples"].append(
                                {"sample_id": candidate["sample_id"], **remote}
                            )
                            continue
                    existed = (self.output / candidate["sample_id"]).exists()
                    raw_source = None
                    raw_head = None
                    if not existed:
                        if cached_process_index != process_index:
                            for cached_path, _ in raw_cache.values():
                                cached_path.unlink(missing_ok=True)
                            raw_cache.clear()
                            cached_process_index = process_index
                        parent_source_id = str(candidate["parent_source_id"])
                        cached = raw_cache.get(parent_source_id)
                        if cached is None:
                            raw_source = cache_root / (
                                f"{int(candidate['parent_candidate_index']):09d}.mp4"
                            )
                            raw_head = download_raw_clip(
                                self.s3, candidate["raw_clip_uri"], raw_source
                            )
                            clip_sha = validate_raw_head(
                                raw_head, candidate, process
                            )
                            if sha256_file(raw_source) != clip_sha:
                                raise ValueError(
                                    "downloaded Raw clip SHA-256 mismatch"
                                )
                            raw_media = video_metadata(raw_source)
                            if int(raw_media["num_frames"]) != int(
                                candidate["raw_expected_num_frames"]
                            ):
                                raise ValueError(
                                    "Raw clip frame count differs from manifest"
                                )
                            if (
                                abs(float(raw_media["fps"]) - SOURCE_VIDEO_FPS)
                                > 0.01
                            ):
                                raise ValueError("Raw clip FPS differs from manifest")
                            raw_cache[parent_source_id] = (raw_source, raw_head)
                        else:
                            raw_source, raw_head = cached
                    destination = self.generate_one(
                        candidate,
                        process,
                        raw_source=raw_source,
                        raw_head=raw_head,
                    )
                    if existed:
                        counts["skipped"] += 1
                    else:
                        counts["processed"] += 1
                    if self.output_s3_prefix:
                        inventory = upload_sample(
                            self.s3, destination, self.output_s3_prefix
                        )
                        counts["uploaded"] += 1
                        counts["s3_samples"].append(inventory)
                        if self.cleanup_uploaded:
                            shutil.rmtree(destination)
                            counts["cleaned"] += 1
                except Exception:
                    counts["failed"] += 1
                    raise
        return counts
