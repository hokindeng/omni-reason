"""Deterministic Raw-to-Final pipeline for Task_6."""

from __future__ import annotations

import json
import hashlib
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import boto3
import cv2
import numpy as np
from pycocotools import mask as coco_mask

from core import (
    TaskSample,
    compute_sample_fingerprint,
    publish_sample,
    resolve_clean_commit,
    sample_exists,
    validate_sample,
    video_metadata,
    write_sample,
)
from . import config as defaults
from .refined_raw import ArchiveClip as Candidate
from .refined_raw import ArchiveReader, indexed_clips, load_index, paired_members
from .render_task6 import (CONTRACT_SOURCES, TASK_CONTRACT, build_prompt,
                           label_only_target, palette_meta,
                           target_round_trip_audit, write_mp4)


def discover_candidates(_keys: list[str] | None = None) -> list[Candidate]:
    """Expand the audited archive index into deterministic 128-frame clips."""
    return indexed_clips(load_index())


def repository_head_sha() -> str:
    """Return the clean exact commit used for formal generation."""
    task_root = Path(__file__).resolve().parents[2]
    return resolve_clean_commit(task_root)


def validation_publish_uri(value: str, *, expected_run_id: str | None = None) -> str:
    """Accept only a content-addressed Workflow 3.5 Gate B Validation prefix."""
    uri = value.rstrip("/")
    parsed = urlparse(uri)
    expected = (
        r"^validation/Task_6_autonomous_driving_object_recognition/"
        r"runs/[0-9a-f]{64}/gate-b$"
    )
    if parsed.scheme != "s3" or parsed.netloc != "__OMNI_TV2V_BUCKET__" or not re.fullmatch(
        expected, parsed.path.strip("/")
    ):
        raise ValueError(
            "Publication is restricted to s3://__OMNI_TV2V_BUCKET__/validation/"
            "Task_6_autonomous_driving_object_recognition/runs/"
            "<generation-run-id>/gate-b/"
        )
    uri_run_id = parsed.path.strip("/").split("/")[-2]
    if expected_run_id is not None and uri_run_id != expected_run_id:
        raise ValueError(
            f"Validation prefix run {uri_run_id} does not match expected run {expected_run_id}"
        )
    return uri


def publication_uri(
    value: str,
    *,
    expected_run_id: str,
    current_commit: str,
    full_generation_commit: str | None = None,
) -> str:
    """Accept run-bound Validation or the exact canonical Final identity."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_run_id):
        raise ValueError("--generation-run-id must be a 64-character lowercase SHA-256")
    uri = value.rstrip("/")
    canonical_final = (
        "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
        "Task_6_autonomous_driving_object_recognition"
    )
    if uri != canonical_final:
        return validation_publish_uri(uri, expected_run_id=expected_run_id)
    if full_generation_commit is None:
        raise ValueError(
            "--full-generation-commit is required for canonical Final publication"
        )
    if not re.fullmatch(r"[0-9a-f]{40}", full_generation_commit):
        raise ValueError("--full-generation-commit must be a full lowercase Git SHA")
    if full_generation_commit != current_commit:
        raise ValueError("canonical Final publication must run at the declared merged commit")
    task_root = Path(__file__).resolve().parents[2]
    parents = subprocess.run(
        ["git", "-C", str(task_root), "rev-list", "--parents", "-n", "1", current_commit],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    if len(parents) < 3:
        raise ValueError("canonical Final publication requires a merged Gate B commit")
    return uri


def candidate_optional(
    candidate: Candidate,
    source_window: dict | None = None,
    round_trip_audit: dict | None = None,
) -> dict:
    source_contract = CONTRACT_SOURCES[candidate.dataset_key]
    optional = {
        "source_window": source_window or {
            "archive_keys": list(candidate.archive_keys),
            "frame_start": candidate.frame_start,
            "num_frames": candidate.frame_count,
        },
        "task_contract": {
            "version": TASK_CONTRACT["schema_version"],
            "source_key": candidate.dataset_key,
            "label_interpretation": source_contract["label_interpretation"],
            "palette": palette_meta(candidate.dataset_key),
        },
    }
    if round_trip_audit is not None:
        optional["target_round_trip_audit"] = round_trip_audit
    return optional


def validate_task_sample(sample_dir: Path, *, expected_commit: str | None = None) -> None:
    """Require frame-for-frame timing and geometry alignment for Task_6 masks."""
    validate_sample(sample_dir, expected_commit=expected_commit, require_1_2=True)
    source = video_metadata(Path(sample_dir) / "input_video.mp4")
    target = video_metadata(Path(sample_dir) / "target_video.mp4")
    if source != target:
        raise ValueError("Task_6 input and target must match width, height, FPS, and frame count")
    sample_dir = Path(sample_dir)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    task_contract = metadata.get("optional", {}).get("task_contract", {})
    source_key = task_contract.get("source_key")
    if source_key not in CONTRACT_SOURCES or not CONTRACT_SOURCES[source_key]["included"]:
        raise ValueError("Task_6 metadata must bind one approved source_key")
    if task_contract.get("version") != TASK_CONTRACT["schema_version"]:
        raise ValueError("Task_6 metadata task-contract version is stale")
    if task_contract.get("label_interpretation") != CONTRACT_SOURCES[source_key]["label_interpretation"]:
        raise ValueError("Task_6 metadata label interpretation does not match the frozen contract")
    if task_contract.get("palette") != palette_meta(source_key):
        raise ValueError("Task_6 metadata palette/render mapping does not match the frozen contract")
    if prompt != build_prompt(source_key):
        raise ValueError("Task_6 prompt does not match its metadata-bound source contract")

    expected_streams = {
        "input_video.mp4": {"codec_name": "h264", "pix_fmt": "yuv420p"},
        "target_video.mp4": {"codec_name": "h264", "pix_fmt": "yuv420p"},
    }
    for filename, expected in expected_streams.items():
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,profile,pix_fmt",
                "-of", "json", str(sample_dir / filename),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(probe.stdout).get("streams", [])
        if len(streams) != 1 or any(streams[0].get(key) != value for key, value in expected.items()):
            raise ValueError(f"Task_6 {filename} encoding does not match the frozen contract")

    audit = metadata.get("optional", {}).get("target_round_trip_audit", {})
    required_audit = {
        "contract_version", "decoded_frames", "interior_pixels",
        "interior_class_mismatches", "boundary_class_mismatches",
        "maximum_interior_mismatch_fraction_per_frame", "target_sha256", "status",
    }
    if set(audit) != required_audit or audit.get("status") != "pass":
        raise ValueError("Task_6 metadata must contain the complete passing target round-trip audit")
    if audit["contract_version"] != TASK_CONTRACT["schema_version"]:
        raise ValueError("Task_6 target round-trip audit contract version is stale")
    if int(audit["decoded_frames"]) != target["num_frames"]:
        raise ValueError("Task_6 target round-trip audit frame count is stale")
    limit = float(TASK_CONTRACT["render"]["decoded_target_semantic_contract"][
        "maximum_interior_mismatch_fraction_per_frame"
    ])
    if float(audit["maximum_interior_mismatch_fraction_per_frame"]) > limit:
        raise ValueError("Task_6 target round-trip audit exceeds the semantic mismatch limit")
    digest = hashlib.sha256((sample_dir / "target_video.mp4").read_bytes()).hexdigest()
    if audit["target_sha256"] != digest:
        raise ValueError("Task_6 target video does not match its generation-time audit")


def task_sample_exists(
    sample_id: str,
    publish_s3_uri: str,
    *,
    s3_client,
    expected_commit: str,
) -> bool:
    """Validate an existing remote Task 6 sample fully before resume skips it."""
    if not sample_exists(
        sample_id,
        publish_s3_uri,
        s3_client=s3_client,
        expected_commit=expected_commit,
    ):
        return False
    parsed = urlparse(publish_s3_uri)
    prefix = f"{parsed.path.strip('/')}/{sample_id}"
    with tempfile.TemporaryDirectory(prefix="task6-remote-resume-") as temporary:
        sample_dir = Path(temporary) / sample_id
        sample_dir.mkdir()
        for filename in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
            s3_client.download_file(
                parsed.netloc,
                f"{prefix}/{filename}",
                str(sample_dir / filename),
            )
        validate_task_sample(sample_dir, expected_commit=expected_commit)
    return True


class TaskPipeline:
    def __init__(self, config: dict | None = None, *, s3_client=None):
        values = config or {}
        self.raw_root = Path(values.get("raw_root", defaults.RAW_ROOT))
        self.output_root = Path(values.get("output_root", defaults.OUTPUT_ROOT))
        self.raw_s3_uri = str(values.get("raw_s3_uri", defaults.RAW_S3_URI)).rstrip("/")
        self.num_samples = values.get("num_samples")
        self.sample_indices = tuple(sorted(set(values.get("sample_indices", ()))))
        self.shard_count = int(values.get("shard_count", 1))
        self.shard_index = int(values.get("shard_index", 0))
        if self.shard_count < 1:
            raise ValueError("shard_count must be at least 1")
        if self.shard_index < 0 or self.shard_index >= self.shard_count:
            raise ValueError("shard_index must satisfy 0 <= shard_index < shard_count")
        if self.shard_count > 1 and (self.num_samples is not None or self.sample_indices):
            raise ValueError("Full sharding cannot be combined with sample selection")
        self.publish_s3_uri = values.get("publish_s3_uri")
        self.generation_run_id = values.get("generation_run_id")
        self.full_generation_commit = values.get("full_generation_commit")
        self.pipeline_commit = repository_head_sha()
        if self.publish_s3_uri:
            if not self.generation_run_id:
                raise ValueError("--generation-run-id is required with --publish-s3-uri")
            self.publish_s3_uri = publication_uri(
                str(self.publish_s3_uri),
                expected_run_id=str(self.generation_run_id),
                current_commit=self.pipeline_commit,
                full_generation_commit=self.full_generation_commit,
            )
        elif self.generation_run_id:
            raise ValueError("--generation-run-id requires --publish-s3-uri")
        elif self.full_generation_commit:
            raise ValueError("--full-generation-commit requires --publish-s3-uri")
        if values.get("local_only") and self.publish_s3_uri:
            raise ValueError("--local-only cannot be combined with --publish-s3-uri")
        self.resume = bool(values.get("resume", True))
        self.s3 = s3_client or boto3.client("s3", region_name="us-east-2")
        self._downloaded_archives: set[Path] = set()
        self._archive_names: dict[str, tuple[str, ...]] = {}

    def _raw_location(self) -> tuple[str, str]:
        parsed = urlparse(self.raw_s3_uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(f"Invalid Raw S3 URI: {self.raw_s3_uri}")
        return parsed.netloc, parsed.path.strip("/")

    def candidates(self) -> list[tuple[int, Candidate]]:
        complete = discover_candidates()
        if not complete:
            raise RuntimeError(f"No paired Raw candidates found under {self.raw_s3_uri}/")
        indexed = list(enumerate(complete, start=1))
        if self.sample_indices:
            requested = set(self.sample_indices)
            indexed = [item for item in indexed if item[0] in requested]
            found = {item[0] for item in indexed}
            if found != requested:
                missing = ", ".join(str(item) for item in sorted(requested - found))
                raise ValueError(f"Requested global sample indices not found: {missing}")
            return indexed
        if self.num_samples is not None:
            return indexed[: int(self.num_samples)]
        if self.shard_count > 1:
            start = len(indexed) * self.shard_index // self.shard_count
            end = len(indexed) * (self.shard_index + 1) // self.shard_count
            return indexed[start:end]
        return indexed

    def _download_archive(self, key: str) -> Path:
        bucket, prefix = self._raw_location()
        destination = self.raw_root / "datasets" / key
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(bucket, f"{prefix}/datasets/{key}", str(destination))
            self._downloaded_archives.add(destination)
        return destination

    def _evict_downloaded_archives(self, keys: set[str]) -> None:
        """Evict only cache files downloaded by this process after their final use."""
        for key in keys:
            path = self.raw_root / "datasets" / key
            if path in self._downloaded_archives and path.exists():
                path.unlink()
                self._downloaded_archives.remove(path)

    @staticmethod
    def _resize(image):
        height, width = image.shape[:2]
        return cv2.resize(
            image,
            (defaults.WIDTH, int(height * defaults.WIDTH / width)),
            interpolation=cv2.INTER_AREA,
        )

    def _viper_frames(self, reader: ArchiveReader, candidate: Candidate):
        key = candidate.archive_keys[0]
        split, sequence = candidate.source_id.rsplit(":", 1)[0].split("/")
        annotation_name = f"repo/coco/annotations/instances_{split}2017.json"
        coco = json.loads(reader.bytes(key, annotation_name))
        available = set(reader.names(key))
        images = []
        for item in coco["images"]:
            basename = Path(item["file_name"]).name
            if basename.split("_", 1)[0] != sequence:
                continue
            member = f"repo/images/{split}/{split}/img/{sequence}/{basename}"
            if member in available:
                images.append((basename, member, item))
        images.sort()
        images = images[candidate.frame_start:candidate.frame_start + candidate.frame_count]
        if len(images) != candidate.frame_count:
            raise ValueError(
                f"{candidate.source_id}: expected {candidate.frame_count} VIPER frames, "
                f"materialized {len(images)}"
            )
        reader.precache(key, [member for _, member, _ in images])
        annotations: dict[int, list[dict]] = {}
        for annotation in coco["annotations"]:
            annotations.setdefault(int(annotation["image_id"]), []).append(annotation)
        id_to_name = {int(k): v for k, v in
                      CONTRACT_SOURCES["viper"]["class_id_to_name"].items()}
        colour = {entry["class"]: entry["rgb"][::-1]
                  for entry in palette_meta("viper")["classes"]}
        inputs, targets, refs = [], [], []
        for _, member, info in images:
            rgb = reader.image(key, member, cv2.IMREAD_COLOR)
            if rgb is None:
                raise ValueError(f"Unreadable VIPER image {member}")
            target = np.zeros_like(rgb)
            for annotation in annotations.get(int(info["id"]), []):
                class_name = id_to_name.get(int(annotation["category_id"]))
                if class_name not in colour:
                    continue
                segmentation = annotation["segmentation"]
                if isinstance(segmentation, list):
                    rles = coco_mask.frPyObjects(segmentation, int(info["height"]), int(info["width"]))
                    mask = coco_mask.decode(rles)
                    mask = np.any(mask, axis=2) if mask.ndim == 3 else mask.astype(bool)
                else:
                    mask = coco_mask.decode(segmentation).astype(bool)
                target[mask] = colour[class_name]
            inputs.append(self._resize(rgb))
            targets.append(cv2.resize(
                target, (inputs[-1].shape[1], inputs[-1].shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ))
            refs.append(member)
        return inputs, targets, refs, refs

    def _archive_frames(self, candidate: Candidate):
        paths = {key: self._download_archive(key) for key in candidate.archive_keys}
        reader = ArchiveReader(paths, names_cache=self._archive_names)
        try:
            if candidate.dataset_key == "viper":
                return self._viper_frames(reader, candidate)
            pairs = paired_members(reader, candidate)
            by_archive: dict[str, list[str]] = {}
            for rgb_key, rgb_member, label_key, label_member in pairs:
                by_archive.setdefault(rgb_key, []).append(rgb_member)
                by_archive.setdefault(label_key, []).append(label_member)
            for key, members in by_archive.items():
                reader.precache(key, members)
            inputs, targets, rgb_refs, label_refs = [], [], [], []
            source = CONTRACT_SOURCES[candidate.dataset_key]
            id_map = {int(k): v for k, v in source.get("class_id_to_name", {}).items()}
            for rgb_key, rgb_member, label_key, label_member in pairs:
                rgb = reader.image(rgb_key, rgb_member, cv2.IMREAD_COLOR)
                label = reader.image(label_key, label_member, cv2.IMREAD_UNCHANGED)
                if rgb is None or label is None:
                    raise ValueError(f"Unreadable archive members {rgb_member}, {label_member}")
                rgb = self._resize(rgb)
                if id_map:
                    if label.ndim == 3:
                        ids = label[:, :, 2]
                    else:
                        ids = label
                    ids = cv2.resize(ids, (rgb.shape[1], rgb.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                    target = np.zeros_like(rgb)
                    colours = {entry["class"]: entry["rgb"][::-1]
                               for entry in palette_meta(candidate.dataset_key)["classes"]}
                    for class_id, class_name in id_map.items():
                        if class_name in colours:
                            target[ids == class_id] = colours[class_name]
                else:
                    label = cv2.resize(label[:, :, :3], (rgb.shape[1], rgb.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
                    target = label_only_target(label, candidate.dataset_key)
                inputs.append(rgb)
                targets.append(target)
                rgb_refs.append(f"{rgb_key}::{rgb_member}")
                label_refs.append(f"{label_key}::{label_member}")
            if len(inputs) != candidate.frame_count:
                raise ValueError(
                    f"{candidate.source_id}: expected {candidate.frame_count} paired frames, "
                    f"materialized {len(inputs)}"
                )
            return inputs, targets, rgb_refs, label_refs
        finally:
            reader.close()

    def _render(self, candidate: Candidate, sample_id: str) -> Path:
        inputs, targets, rgb_refs, label_refs = self._archive_frames(candidate)

        with tempfile.TemporaryDirectory(prefix="task6-render-") as temporary:
            temporary = Path(temporary)
            input_path, target_path = temporary / "input.mp4", temporary / "target.mp4"
            target_crf = int(TASK_CONTRACT["render"]["target_encoding"]["crf"])
            if not write_mp4(inputs, str(input_path)) or not write_mp4(
                targets, str(target_path), crf=target_crf
            ):
                raise RuntimeError(f"FFmpeg failed for {sample_id}")
            round_trip_audit = target_round_trip_audit(
                targets, target_path, candidate.dataset_key
            )
            input_media, target_media = video_metadata(input_path), video_metadata(target_path)
            bucket, prefix = self._raw_location()
            source_uri = f"s3://{bucket}/{prefix}/datasets/{candidate.archive_keys[0]}"
            source_window = {
                "archive_keys": list(candidate.archive_keys),
                "first_rgb_member": rgb_refs[0],
                "last_rgb_member": rgb_refs[-1],
                "first_label_member": label_refs[0],
                "last_label_member": label_refs[-1],
                "num_frames": len(inputs),
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": defaults.TASK_ID, "name": defaults.TASK_NAME, "modality": "v2v"},
                "source": {"dataset": candidate.dataset_name, "split": candidate.split,
                           "sample_id": candidate.source_id, "uri": source_uri},
                "media": {"input": {"file": "input_video.mp4", **input_media},
                          "target": {"file": "target_video.mp4", **target_media}},
                "pipeline": {
                    "name": defaults.TASK_NAME,
                    "version": defaults.PIPELINE_VERSION,
                    "commit": self.pipeline_commit,
                },
                "optional": candidate_optional(candidate, source_window, round_trip_audit),
            }
            metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
            output = write_sample(TaskSample(sample_id, build_prompt(candidate.dataset_key),
                                             input_path, target_path, metadata), self.output_root)
        validate_task_sample(output, expected_commit=self.pipeline_commit)
        return output

    def run(self) -> list[Path]:
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        candidates = self.candidates()
        remaining_archives = Counter(
            key for _, candidate in candidates for key in set(candidate.archive_keys)
        )
        for index, candidate in candidates:
            sample_id = f"{defaults.TASK_ID}_{defaults.TASK_NAME}_{index:09d}"
            try:
                if self.resume and self.publish_s3_uri and task_sample_exists(
                        sample_id, self.publish_s3_uri, s3_client=self.s3,
                        expected_commit=self.pipeline_commit):
                    print(f"[skip] {sample_id} already exists remotely")
                    continue
                destination = self.output_root / sample_id
                if self.resume and destination.exists():
                    validate_task_sample(destination, expected_commit=self.pipeline_commit)
                    print(f"[skip] {sample_id} already exists locally")
                    continue
                output = self._render(candidate, sample_id)
                if self.publish_s3_uri:
                    publish_sample(
                        output,
                        self.publish_s3_uri,
                        s3_client=self.s3,
                        expected_commit=self.pipeline_commit,
                    )
                outputs.append(output)
            finally:
                completed_keys: set[str] = set()
                for key in set(candidate.archive_keys):
                    remaining_archives[key] -= 1
                    if remaining_archives[key] == 0:
                        completed_keys.add(key)
                self._evict_downloaded_archives(completed_keys)
        return outputs
