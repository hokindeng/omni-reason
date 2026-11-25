"""Deterministic MOVi-A-only Task 64 Gate B pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from core import (
    TaskSample,
    compute_sample_fingerprint,
    read_video_metadata,
    validate_sample,
    write_sample,
)

from .config import (
    CORRUPTION_END,
    CORRUPTION_START,
    ENCODE_CRF,
    FPS,
    FRAME_COUNT,
    HEIGHT,
    MINIMUM_LUMA_PSNR_DB,
    MINIMUM_LUMA_SSIM,
    MINIMUM_RGB_PSNR_DB,
    PIPELINE_VERSION,
    PROMPT,
    QUALITY_COLOR_SPACE,
    RAW_S3_URI,
    SOURCE_DATASET,
    SOURCE_VISIBILITY_HEIGHT,
    SOURCE_VISIBILITY_WIDTH,
    SPLITS,
    TASK_ID,
    TASK_NAME,
    WIDTH,
    PipelineConfig,
)
from .eligibility import (
    CandidateDecision,
    evaluate_candidate,
    load_manifest,
    run_preflight,
)
from .source import MoviAReader, SourceExample
from .video import (
    RenderedPair,
    RoundTripMetrics,
    encode_video,
    render_pair,
    round_trip_metrics,
    validate_encoded_video,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics_pass(metrics: RoundTripMetrics) -> bool:
    return (
        math.isfinite(metrics.minimum_rgb_psnr_db)
        and math.isfinite(metrics.minimum_bt601_luma_psnr_db)
        and math.isfinite(metrics.minimum_bt601_luma_ssim)
        and metrics.minimum_rgb_psnr_db >= MINIMUM_RGB_PSNR_DB
        and metrics.minimum_bt601_luma_psnr_db >= MINIMUM_LUMA_PSNR_DB
        and metrics.minimum_bt601_luma_ssim >= MINIMUM_LUMA_SSIM
    )


def _metrics_text(metrics: RoundTripMetrics) -> str:
    return (
        f"RGB PSNR diagnostic={metrics.minimum_rgb_psnr_db:.4f} dB, "
        f"BT.601-luma PSNR={metrics.minimum_bt601_luma_psnr_db:.4f} dB, "
        f"BT.601-luma SSIM={metrics.minimum_bt601_luma_ssim:.6f}"
    )


def _media(
    filename: str, observed: dict[str, int | float]
) -> dict[str, str | int | float]:
    return {
        "file": filename,
        "width": int(observed["width"]),
        "height": int(observed["height"]),
        "fps": float(observed["fps"]),
        "num_frames": int(observed["num_frames"]),
    }


def _decision(item: dict[str, Any]) -> CandidateDecision:
    return CandidateDecision(
        split=str(item["split"]),
        dataset_index=int(item["dataset_index"]),
        video_name=str(item["video_name"]),
        status=str(item["status"]),
        reason=str(item["reason"]),
        selected_instance_index=(
            int(item["selected_instance_index"])
            if item.get("selected_instance_index") is not None
            else None
        ),
        segmentation_id=(
            int(item["segmentation_id"])
            if item.get("segmentation_id") is not None
            else None
        ),
        interval_visibility_pixels=(
            int(item["interval_visibility_pixels"])
            if item.get("interval_visibility_pixels") is not None
            else None
        ),
        source_visibility_pixels_by_frame=tuple(
            int(value) for value in item.get("source_visibility_pixels_by_frame", [])
        ),
        output_mask_pixels_by_frame=tuple(
            int(value) for value in item.get("output_mask_pixels_by_frame", [])
        ),
        image_positions_by_frame=tuple(
            (float(position[0]), float(position[1]))
            for position in item.get("image_positions_by_frame", [])
        ),
        object_collision_frames_zero_based=tuple(
            int(value) for value in item.get("object_collision_frames_zero_based", [])
        ),
        support_pixels_by_frame=tuple(
            int(value) for value in item.get("support_pixels_by_frame", [])
        ),
        minimum_background_observations=(
            int(item["minimum_background_observations"])
            if item.get("minimum_background_observations") is not None
            else None
        ),
        output_index=int(item["output_index"])
        if item.get("output_index") is not None
        else None,
    )


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.config.validate()

    def preflight(self) -> dict[str, Any]:
        return run_preflight(self.config.dataset_root, self.config.manifest_path)

    def _selected(self, manifest: dict[str, Any]) -> list[CandidateDecision]:
        eligible = [
            _decision(item)
            for item in manifest["candidates"]
            if item["status"] == "eligible"
        ]
        if self.config.candidate_indices is not None:
            requested = set(self.config.candidate_indices)
            selected = [item for item in eligible if item.output_index in requested]
            missing = requested - {item.output_index for item in selected}
            if missing:
                raise ValueError(
                    f"output indices absent from eligible manifest: {sorted(missing)}"
                )
            return selected
        if self.config.num_samples is not None:
            return eligible[: self.config.num_samples]
        return eligible

    def _metadata(
        self,
        sample_id: str,
        decision: CandidateDecision,
        input_video: Path,
        target_video: Path,
        manifest_sha256: str,
    ) -> dict[str, Any]:
        input_media = read_video_metadata(input_video)
        target_media = read_video_metadata(target_video)
        for role, observed in (("input", input_media), ("target", target_media)):
            actual = (
                int(observed["width"]),
                int(observed["height"]),
                float(observed["fps"]),
                int(observed["num_frames"]),
            )
            if (
                actual[:2] != (WIDTH, HEIGHT)
                or abs(actual[2] - FPS) > 0.01
                or actual[3] != FRAME_COUNT
            ):
                raise ValueError(f"{role} media violates Task 64 contract: {observed}")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": SOURCE_DATASET,
                "split": decision.split,
                "sample_id": f"movi_a/{decision.split}/{decision.video_name}",
                "uri": f"{RAW_S3_URI}#{decision.split}/{decision.video_name}",
            },
            "media": {
                "input": _media("input_video.mp4", input_media),
                "target": _media("target_video.mp4", target_media),
            },
            "pipeline": {
                "name": f"{TASK_ID}_{TASK_NAME}_data-pipeline",
                "version": PIPELINE_VERSION,
                "commit": self.config.pipeline_commit,
            },
            "optional": {
                "target_origin": "untouched_paired_source_rollout",
                "selected_object": {
                    "instance_index": decision.selected_instance_index,
                    "segmentation_id": decision.segmentation_id,
                    "interval_visibility_pixels": decision.interval_visibility_pixels,
                    "source_visibility_resolution": [
                        SOURCE_VISIBILITY_WIDTH,
                        SOURCE_VISIBILITY_HEIGHT,
                    ],
                    "source_visibility_pixels_by_frame": list(
                        decision.source_visibility_pixels_by_frame
                    ),
                    "output_mask_resolution": [WIDTH, HEIGHT],
                    "output_mask_pixels_by_frame": list(
                        decision.output_mask_pixels_by_frame
                    ),
                    "image_positions_by_frame": [
                        list(position) for position in decision.image_positions_by_frame
                    ],
                    "object_collision_frames_zero_based": list(
                        decision.object_collision_frames_zero_based
                    ),
                },
                "corruption": {
                    "first_frame": CORRUPTION_START,
                    "last_frame": CORRUPTION_END,
                    "support_pixels_by_frame": list(decision.support_pixels_by_frame),
                    "minimum_background_observations": decision.minimum_background_observations,
                    "mask_dilation": "chebyshev_radius_2",
                    "background_fill": "per_pixel_channel_lower_median_background_observations",
                },
                "encoding": {
                    "codec": "h264",
                    "profile": "high",
                    "pixel_format": "yuv420p",
                    "crf": ENCODE_CRF,
                    "preset": "medium",
                    "quality_color_space": QUALITY_COLOR_SPACE,
                    "minimum_rgb_psnr_db": MINIMUM_RGB_PSNR_DB,
                    "minimum_luma_psnr_db": MINIMUM_LUMA_PSNR_DB,
                    "minimum_luma_ssim": MINIMUM_LUMA_SSIM,
                    "rgb_psnr_role": "secondary_chroma_safeguard",
                },
                "preflight": {
                    "manifest_sha256": manifest_sha256,
                    "source_dataset_index": decision.dataset_index,
                    "eligible_output_index": decision.output_index,
                },
            },
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def _validate_existing(
        self,
        example: SourceExample,
        decision: CandidateDecision,
        rendered: RenderedPair,
        destination: Path,
        manifest_sha256: str,
    ) -> Path:
        validate_sample(
            destination,
            expected_commit=self.config.pipeline_commit,
        )
        validate_encoded_video(destination / "input_video.mp4")
        validate_encoded_video(destination / "target_video.mp4")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"existing sample has non-exact Prompt: {destination}")
        expected = self._metadata(
            destination.name,
            decision,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
            manifest_sha256,
        )
        observed = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        if observed != expected:
            raise FileExistsError(
                f"existing sample contract differs and will not be overwritten: {destination}"
            )
        input_metrics = round_trip_metrics(
            destination / "input_video.mp4",
            rendered.input_frames,
        )
        target_metrics = round_trip_metrics(
            destination / "target_video.mp4",
            rendered.target_frames,
        )
        if not _metrics_pass(input_metrics) or not _metrics_pass(target_metrics):
            raise ValueError(
                f"existing encoded pair differs from deterministic render for "
                f"{decision.split}/{decision.video_name}: "
                f"input=({_metrics_text(input_metrics)}), "
                f"target=({_metrics_text(target_metrics)})"
            )
        return destination

    def _render(
        self,
        example: SourceExample,
        decision: CandidateDecision,
        manifest_sha256: str,
    ) -> Path:
        if decision.output_index is None:
            raise ValueError("eligible decision is missing output_index")
        sample_id = f"{TASK_ID}_{TASK_NAME}_{decision.output_index:09d}"
        destination = Path(self.config.output_root).expanduser().resolve() / sample_id
        observed_decision = evaluate_candidate(example)
        observed_decision = replace(
            observed_decision, output_index=decision.output_index
        )
        if observed_decision != decision:
            raise ValueError(
                f"source eligibility changed since preflight for {decision.split}/"
                f"{decision.video_name}"
            )
        if example.video is None:
            raise ValueError("rendering requires source RGB video")
        rendered = render_pair(example.video, example.segmentations, decision)
        if destination.exists():
            output = self._validate_existing(
                example,
                decision,
                rendered,
                destination,
                manifest_sha256,
            )
            print(f"skipped valid existing {sample_id}")
            return output
        with tempfile.TemporaryDirectory(prefix="task64-render-") as temporary:
            temporary_root = Path(temporary)
            input_video = temporary_root / "input_video.mp4"
            target_video = temporary_root / "target_video.mp4"
            encode_video(rendered.input_frames, input_video)
            encode_video(rendered.target_frames, target_video)
            input_metrics = round_trip_metrics(input_video, rendered.input_frames)
            target_metrics = round_trip_metrics(target_video, rendered.target_frames)
            if not _metrics_pass(input_metrics) or not _metrics_pass(target_metrics):
                raise ValueError(
                    f"encoding quality below contract for {sample_id}: "
                    f"input=({_metrics_text(input_metrics)}), "
                    f"target=({_metrics_text(target_metrics)})"
                )
            metadata = self._metadata(
                sample_id,
                decision,
                input_video,
                target_video,
                manifest_sha256,
            )
            output = write_sample(
                TaskSample(
                    sample_id=sample_id,
                    input_video=input_video,
                    target_video=target_video,
                    prompt=PROMPT,
                    metadata=metadata,
                ),
                self.config.output_root,
                expected_commit=self.config.pipeline_commit,
            )
        self._validate_existing(
            example,
            decision,
            rendered,
            output,
            manifest_sha256,
        )
        print(
            f"generated {sample_id} from {decision.split}/{decision.video_name}; "
            f"input {_metrics_text(input_metrics)}; "
            f"target {_metrics_text(target_metrics)}"
        )
        return output

    def generate(self) -> list[Path]:
        if not self.config.manifest_path.exists():
            self.preflight()
        manifest = load_manifest(self.config.dataset_root, self.config.manifest_path)
        if self.config.preflight_only:
            return []
        selected = self._selected(manifest)
        if not selected:
            raise RuntimeError("no eligible samples selected")
        manifest_sha256 = _file_sha256(self.config.manifest_path)
        wanted = {(item.split, item.dataset_index): item for item in selected}
        reader = MoviAReader(self.config.dataset_root)
        outputs: list[Path] = []
        for split in SPLITS:
            split_indices = {
                index for candidate_split, index in wanted if candidate_split == split
            }
            if not split_indices:
                continue
            for example in reader.iter_examples(split, include_video=True):
                key = (split, example.dataset_index)
                if key in wanted:
                    outputs.append(self._render(example, wanted[key], manifest_sha256))
                if example.dataset_index >= max(split_indices):
                    break
        if len(outputs) != len(selected):
            raise RuntimeError(
                f"selected source retrieval incomplete: expected={len(selected)}, "
                f"observed={len(outputs)}"
            )
        return outputs
