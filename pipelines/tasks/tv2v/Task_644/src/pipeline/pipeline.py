"""End-to-end Task 644 RGB-to-diffuse-albedo pipeline."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from core import compute_sample_fingerprint

from .config import (
    FPS,
    HEIGHT,
    PIPELINE_VERSION,
    PROMPT,
    RAW_ARCHIVE_URI,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
    VIDEO_CRF,
    WIDTH,
    PipelineConfig,
)
from .sources import Candidate, SintelSource
from .sample_io import TaskSample, validate_sample, video_metadata, write_sample
from .video import decode_rgb, decoded_psnr, write_video


def _source(candidate: Candidate) -> dict[str, str]:
    return {
        "dataset": SOURCE_DATASET,
        "split": "training",
        "sample_id": candidate.source_id,
        "uri": f"{RAW_ARCHIVE_URI}#{candidate.source_id}",
    }


def _optional(candidate: Candidate) -> dict:
    return {
        "sequence": candidate.sequence,
        "window_start_frame_id": candidate.frame_ids[0],
        "window_end_frame_id": candidate.frame_ids[-1],
        "window_frames": len(candidate.frame_ids),
        "stride_frames": 1,
        "input_render_pass": "clean",
        "target_render_pass": "albedo",
        "pairing": "same_sequence_same_frame_ids",
    }


def _validate_existing(path: Path, sample_id: str, candidate: Candidate, commit: str) -> None:
    validate_sample(path, commit)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    expected = {
        "source": _source(candidate),
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": _optional(candidate),
    }
    for key, value in expected.items():
        if metadata[key] != value:
            raise FileExistsError(f"existing {sample_id} differs at {key}; refusing overwrite")
    if metadata["media"]["input"] != metadata["media"]["target"] | {"file": "input_video.mp4"}:
        raise FileExistsError(f"existing {sample_id} is not frame aligned")


class TaskPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config

    def run(self) -> list[Path]:
        output_root = Path(self.config.output_root).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        outputs: list[Path] = []
        with SintelSource(self.config.dataset_root) as source:
            candidates = list(enumerate(source.candidates(), start=1))
            if self.config.candidate_indices is not None:
                requested = set(self.config.candidate_indices)
                candidates = [item for item in candidates if item[0] in requested]
                missing = requested - {index for index, _ in candidates}
                if missing:
                    raise ValueError(f"candidate indices unavailable: {sorted(missing)}")
            if self.config.num_samples is not None:
                candidates = candidates[: self.config.num_samples]
            for sample_index, candidate in candidates:
                sample_id = f"{TASK_ID}_{TASK_NAME}_{sample_index:09d}"
                destination = output_root / sample_id
                if destination.exists():
                    _validate_existing(destination, sample_id, candidate, self.config.pipeline_commit)
                    outputs.append(destination)
                    print(f"skipped valid {sample_id}")
                    continue
                clean_frames = [
                    decode_rgb(candidate.read_clean(frame_id), f"clean/{candidate.sequence}/{frame_id}")
                    for frame_id in candidate.frame_ids
                ]
                albedo_frames = [
                    decode_rgb(candidate.read_albedo(frame_id), f"albedo/{candidate.sequence}/{frame_id}")
                    for frame_id in candidate.frame_ids
                ]
                if any(frame.shape != (HEIGHT, WIDTH, 3) for frame in clean_frames + albedo_frames):
                    raise ValueError(f"unexpected native geometry for {candidate.source_id}")
                with tempfile.TemporaryDirectory(prefix="task644-") as temporary:
                    temporary_root = Path(temporary)
                    input_video = temporary_root / "input_video.mp4"
                    target_video = temporary_root / "target_video.mp4"
                    input_count, width, height = write_video(
                        zip(clean_frames, candidate.frame_ids), input_video, FPS, VIDEO_CRF
                    )
                    target_count, target_width, target_height = write_video(
                        zip(albedo_frames, candidate.frame_ids), target_video, FPS, VIDEO_CRF
                    )
                    if (width, height, input_count) != (target_width, target_height, target_count):
                        raise ValueError("input and target are not frame aligned")
                    input_audit = decoded_psnr(input_video, clean_frames)
                    target_audit = decoded_psnr(target_video, albedo_frames)
                    metadata = {
                        "schema_version": "1.2",
                        "sample_id": sample_id,
                        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                        "source": _source(candidate),
                        "media": {
                            "input": {
                                "file": "input_video.mp4", "width": width, "height": height,
                                "fps": FPS, "num_frames": input_count,
                            },
                            "target": {
                                "file": "target_video.mp4", "width": target_width,
                                "height": target_height, "fps": FPS, "num_frames": target_count,
                            },
                        },
                        "pipeline": {
                            "name": TASK_NAME,
                            "version": PIPELINE_VERSION,
                            "commit": self.config.pipeline_commit,
                        },
                        "optional": _optional(candidate),
                        "identity": {"sample_fingerprint": ""},
                    }
                    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
                    written = write_sample(
                        TaskSample(sample_id, input_video, target_video, PROMPT, metadata), output_root
                    )
                validate_sample(written, self.config.pipeline_commit)
                observed_input = video_metadata(written / "input_video.mp4")
                observed_target = video_metadata(written / "target_video.mp4")
                if observed_input != observed_target:
                    raise RuntimeError("published input and target metadata differ")
                outputs.append(written)
                print(
                    f"generated {sample_id} from {candidate.source_id}; "
                    f"input_psnr={input_audit['minimum_psnr_db']:.3f}; "
                    f"target_psnr={target_audit['minimum_psnr_db']:.3f}"
                )
        return outputs
