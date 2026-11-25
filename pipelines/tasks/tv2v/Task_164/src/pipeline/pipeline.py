from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from core import compute_sample_fingerprint, validate_metadata

from .config import (
    FPS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_S3_URI,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
    PipelineConfig,
)
from .s3_store import publish_sample
from .source import Candidate, inventory
from .video import encode, probe


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        config.validate()
        self.candidates = inventory(config.raw_root)
        if len(self.candidates) != config.expected_samples:
            raise ValueError(
                f"expected {config.expected_samples} candidates, found {len(self.candidates)}"
            )

    def selected(self) -> list[Candidate]:
        if self.config.sample_indices is not None:
            return [self.candidates[i] for i in sorted(self.config.sample_indices)]
        if self.config.num_samples is not None:
            return self.candidates[: self.config.num_samples]
        return self.candidates

    def _metadata(
        self, candidate: Candidate, input_media: dict, target_media: dict
    ) -> dict:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        start = candidate.window_index * WINDOW_FRAMES
        optional = {
            "alignment_release": "Data_v2_RAFT_refined",
            "device": candidate.device,
            "window": {
                "index": candidate.window_index,
                "start_frame": start,
                "end_frame_inclusive": start + WINDOW_FRAMES - 1,
            },
            "target_uri": f"{RAW_S3_URI}/archives/Data_v2.zip#{candidate.device}.zip!/{candidate.device}/{candidate.split}/target/{candidate.sequence_id}_*.jpg",
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "VDmoire_Data_v2",
                "split": candidate.split,
                "sample_id": candidate.stable_key,
                "uri": f"{RAW_S3_URI}/archives/Data_v2.zip#{candidate.device}.zip!/{candidate.device}/{candidate.split}/source/{candidate.sequence_id}_*.jpg",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": input_media["width"],
                    "height": input_media["height"],
                    "fps": input_media["fps"],
                    "num_frames": input_media["num_frames"],
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": target_media["width"],
                    "height": target_media["height"],
                    "fps": target_media["fps"],
                    "num_frames": target_media["num_frames"],
                },
            },
            "pipeline": {
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": self.config.expected_commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def _validate_pair(self, candidate: Candidate) -> None:
        differences = []
        for source, target in zip(
            candidate.input_frames, candidate.target_frames, strict=True
        ):
            a, b = cv2.imread(str(source)), cv2.imread(str(target))
            if a is None or b is None or a.shape != b.shape:
                raise ValueError(f"invalid aligned pair: {source.name}")
            differences.append(float(np.mean(cv2.absdiff(a, b))))
        if max(differences) <= 0.01:
            raise ValueError(
                f"unexpected identical moire/clean window: {candidate.stable_key}"
            )

    def render(self, candidate: Candidate) -> tuple[Path, bool]:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.index:09d}"
        destination = self.config.output_root / sample_id
        if destination.exists():
            self.validate_existing(destination)
            return destination, True
        self._validate_pair(candidate)
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="task164-") as temp:
            root = Path(temp)
            input_path = root / "input_video.mp4"
            target_path = root / "target_video.mp4"
            encode(candidate.input_frames, input_path, FPS)
            encode(candidate.target_frames, target_path, FPS)
            input_media, target_media = probe(input_path), probe(target_path)
            for media in (input_media, target_media):
                if (
                    media["codec"] != "h264"
                    or media["num_frames"] != WINDOW_FRAMES
                    or abs(media["fps"] - FPS) > 0.01
                ):
                    raise ValueError(
                        f"encoded media violates Task 164 contract: {media}"
                    )
            metadata = self._metadata(candidate, input_media, target_media)
            validate_metadata(
                metadata,
                sample_id=sample_id,
                expected_commit=self.config.expected_commit,
                require_1_2=True,
            )
            staging = root / sample_id
            staging.mkdir()
            shutil.copy2(input_path, staging / "input_video.mp4")
            shutil.copy2(target_path, staging / "target_video.mp4")
            (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            (staging / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            staging.replace(destination)
        self.validate_existing(destination)
        return destination, False

    def validate_existing(self, destination: Path) -> None:
        names = {p.name for p in destination.iterdir() if p.is_file()}
        if names != {
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        }:
            raise ValueError(f"invalid four-file sample: {destination}")
        metadata = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        validate_metadata(
            metadata,
            sample_id=destination.name,
            expected_commit=self.config.expected_commit,
            require_1_2=True,
        )
        if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError("prompt bytes drift")
        for role in ("input", "target"):
            observed = probe(destination / f"{role}_video.mp4")
            declared = metadata["media"][role]
            for key in ("width", "height", "num_frames"):
                if observed[key] != declared[key]:
                    raise ValueError(f"{role} metadata mismatch: {key}")
            if abs(observed["fps"] - declared["fps"]) > 0.01:
                raise ValueError(f"{role} FPS mismatch")

    def generate(self) -> dict:
        generated = skipped = 0
        published_objects = published_bytes = 0
        for candidate in self.selected():
            path, existed = self.render(candidate)
            skipped += int(existed)
            generated += int(not existed)
            if self.config.s3_prefix is not None:
                uploaded = publish_sample(
                    path,
                    self.config.s3_prefix,
                    profile=self.config.profile,
                    region=self.config.region,
                )
                published_objects += uploaded["objects"]
                published_bytes += uploaded["bytes"]
            print(("skipped " if existed else "generated ") + path.name, flush=True)
        return {
            "selected": len(self.selected()),
            "generated": generated,
            "skipped": skipped,
            "published_objects": published_objects,
            "published_bytes": published_bytes,
        }
