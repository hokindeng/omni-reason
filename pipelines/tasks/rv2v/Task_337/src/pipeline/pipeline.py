"""Task 337 deterministic RH20T completion-quality pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile

import numpy as np
import cv2


cv2.setNumThreads(1)

from core.base import (
    TaskSample,
    canonical_fingerprint,
    image_metadata,
    sha256_file,
    validate_sample,
    video_metadata,
    write_sample,
)
from .config import (
    CAMERA_POLICY,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    REFERENCE_PATH,
    REFERENCE_VERSION,
    SOURCE_DATASET,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    status_for_rating,
)
from .render import audit_overlay_pair, render_pair
from .reference_card import render_reference_card
from .source import load_inventory, materialize_candidate


def read_timestamps(path: Path) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iu":
        raise ValueError("timestamps.npy must contain one non-empty integer vector")
    if not bool(np.all(values[1:] > values[:-1])):
        raise ValueError("source timestamps must be strictly increasing")
    return values


def require_non_frozen_video(path: Path) -> None:
    """Reject one-frame and visually frozen sources before rendering."""
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or frame_count < 2:
        capture.release()
        raise ValueError(f"source video must contain at least two frames: {path}")
    frames = []
    for position in sorted({0, frame_count // 2, frame_count - 1}):
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"cannot decode source frame {position}: {path}")
        frames.append(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA))
    capture.release()
    maximum_change = max(
        float(cv2.absdiff(frames[left], frames[right]).mean())
        for left in range(len(frames))
        for right in range(left + 1, len(frames))
    )
    if maximum_change < 0.5:
        raise ValueError(f"source video appears frozen: {path}")


class Task337Pipeline:
    def __init__(
        self,
        inventory_path: Path,
        source_root: Path,
        output_root: Path,
        *,
        commit: str,
        download_raw: bool,
    ):
        self.inventory_path = inventory_path
        self.inventory = load_inventory(inventory_path)
        self.source_root = source_root
        self.output_root = output_root
        self.commit = commit
        self.download_raw = download_raw

    def validate_existing(self, index: int, candidate: dict, destination: Path) -> None:
        validate_sample(destination, self.commit)
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        expected_prompt = PROMPT_TEMPLATE.format(
            task_description=candidate["task_description"]
        ).strip() + "\n"
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError(f"existing Prompt drift: {destination.name}")
        if metadata["source"]["sample_id"] != candidate["episode_id"]:
            raise ValueError(f"existing source identity drift: {destination.name}")
        optional = metadata["optional"]
        status, quality_score = status_for_rating(candidate["rating"])
        expected = {
            "raw_rating": candidate["rating"],
            "completion_status": status,
            "quality_score": quality_score,
            "reference_version": REFERENCE_VERSION,
            "reference_contains_episode_answer": False,
        }
        if self.inventory["schema_version"] == "task337-source-inventory/2":
            expected.update(
                {
                    "dataset_split": candidate["split"],
                    "split_group": candidate["split_group"],
                    "privacy_screening": candidate["privacy_audit"]["audit_id"],
                    "source_qc_audit": candidate["source_qc"]["audit_id"],
                }
            )
        for key, value in expected.items():
            if optional.get(key) != value:
                raise ValueError(f"existing Metadata drift: {destination.name}/{key}")
        with tempfile.TemporaryDirectory(prefix="task337-existing-reference-") as name:
            reference = Path(name) / "rating_rubric.png"
            render_reference_card(reference)
            if sha256_file(reference) != sha256_file(destination / REFERENCE_PATH):
                raise ValueError(f"existing Reference drift: {destination.name}")

    def generate_one(self, index: int, candidate: dict) -> tuple[Path, dict]:
        episode_id = candidate["episode_id"]
        source_root = materialize_candidate(candidate, self.source_root, self.download_raw)
        upstream_metadata = json.loads(
            (source_root / "metadata.json").read_text(encoding="utf-8")
        )
        rating = upstream_metadata.get("rating")
        if type(rating) is not int or rating != candidate["rating"] or not 0 <= rating <= 9:
            raise ValueError(f"source rating mismatch: {episode_id}")
        source_video = source_root / "color.mp4"
        source_media = video_metadata(source_video)
        require_non_frozen_video(source_video)
        timestamps = read_timestamps(source_root / "timestamps.npy")
        if int(source_media["num_frames"]) != int(timestamps.size):
            raise ValueError(f"timestamp/frame mismatch: {episode_id}")
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index + 1:09d}"
        status, quality_score = status_for_rating(rating)
        prompt = PROMPT_TEMPLATE.format(task_description=candidate["task_description"])
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            reference_image = temporary / "rating_rubric.png"
            bbox = render_pair(source_video, rating, input_video, target_video)
            render_reference_card(reference_image)
            input_media = video_metadata(input_video)
            target_media = video_metadata(target_video)
            if input_media != target_media or input_media != source_media:
                raise ValueError(f"complete-timeline media mismatch: {episode_id}")
            pair_audit = audit_overlay_pair(input_video, target_video, bbox)
            optional = {
                "rh20t_task_id": candidate["rh20t_task_id"],
                "task_description": candidate["task_description"],
                "configuration_id": candidate["configuration_id"],
                "robot": candidate["robot"],
                "camera_serial": candidate["camera_serial"],
                "camera_role": "in_hand",
                "camera_policy": CAMERA_POLICY,
                "upstream_revision": SOURCE_REVISION,
                "rating_field": "rating",
                "raw_rating": rating,
                "completion_status": status,
                "quality_score": quality_score,
                "overlay_bbox_xyxy": bbox,
                "source_timestamp_count": int(timestamps.size),
                "source_first_timestamp": int(timestamps[0]),
                "source_last_timestamp": int(timestamps[-1]),
                "license_partition": "RH20T-C",
                "license": "CC BY-SA 4.0",
                "privacy_screening": candidate.get("privacy_audit", {}).get(
                    "audit_id",
                    "dense-frame-pass-no-face-badge-screen-document-2026-08-26",
                ),
                "privacy_screening_method": candidate.get("privacy_audit", {}).get(
                    "method", "gate-b-manual-dense-frame-v1"
                ),
                "privacy_screened_frame_count": candidate.get("privacy_audit", {}).get(
                    "decoded_frame_count", int(source_media["num_frames"])
                ),
                "source_qc_audit": candidate.get("source_qc", {}).get(
                    "audit_id", "gate-b-source-qc-2026-08-26"
                ),
                "dataset_split": candidate.get("split", "gate-b-validation"),
                "split_group": candidate.get("split_group", episode_id),
                "reference_version": REFERENCE_VERSION,
                "reference_controls": ["completion_quality_decision_rubric"],
                "reference_does_not_control": [
                    "episode_identity",
                    "task_identity",
                    "robot_motion",
                    "camera_view",
                    "timeline",
                    "episode_rating",
                    "target_answer",
                ],
                "reference_contains_episode_answer": False,
                "reference_sha256": sha256_file(reference_image),
            }
            metadata = {
                "schema_version": "1.0",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
                "source": {
                    "dataset": SOURCE_DATASET,
                    "split": "rh20t-c",
                    "sample_id": episode_id,
                    "uri": candidate["raw_prefix"],
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "reference": {
                    "directory": "reference",
                    "assets": [
                        {
                            "path": REFERENCE_PATH,
                            "mime_type": "image/png",
                            "bytes": reference_image.stat().st_size,
                            "sha256": sha256_file(reference_image),
                            "properties": image_metadata(reference_image),
                        }
                    ],
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(
                    sample_id,
                    input_video,
                    target_video,
                    reference_image,
                    prompt,
                    metadata,
                ),
                self.output_root,
            )
            if skipped:
                raise RuntimeError(f"unexpected existing sample: {sample_id}")
        return destination, pair_audit

    def run(
        self,
        num_samples: int | None = None,
        source_ids: list[str] | None = None,
        *,
        workers: int = 1,
    ) -> dict:
        if type(workers) is not int or workers < 1:
            raise ValueError("--workers must be a positive integer")
        candidates = self.inventory["candidates"]
        indexed = list(enumerate(candidates))
        if num_samples is not None and source_ids:
            raise ValueError("--num-samples and --source-ids are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            indexed = indexed[:num_samples]
        elif source_ids:
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("duplicate --source-ids")
            index_by_id = {item["episode_id"]: (index, item) for index, item in indexed}
            missing = sorted(set(source_ids) - set(index_by_id))
            if missing:
                raise ValueError(f"unknown source IDs: {missing}")
            indexed = [index_by_id[source_id] for source_id in source_ids]
        def process(item: tuple[int, dict]) -> tuple[str, str, dict | None]:
            index, candidate = item
            sample_id = f"{TASK_ID}_{TASK_NAME}_{index + 1:09d}"
            destination = self.output_root / sample_id
            if destination.exists():
                self.validate_existing(index, candidate, destination)
                return "skipped", sample_id, None
            _, audit = self.generate_one(index, candidate)
            return "processed", sample_id, audit

        result = {"processed": 0, "skipped": 0, "failed": 0, "audits": {}}
        if workers == 1:
            completed = (process(item) for item in indexed)
            for status, sample_id, audit in completed:
                result[status] += 1
                if audit is not None:
                    result["audits"][sample_id] = audit
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(process, item) for item in indexed]
                try:
                    for future in as_completed(futures):
                        status, sample_id, audit = future.result()
                        result[status] += 1
                        if audit is not None:
                            result["audits"][sample_id] = audit
                except Exception:
                    result["failed"] += 1
                    for future in futures:
                        future.cancel()
                    raise
        result["audits"] = dict(sorted(result["audits"].items()))
        return result
