"""Unified Task_1 medical-segmentation pipeline."""

from __future__ import annotations

import gc
import fnmatch
import io
import re
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
import cv2
import numpy as np

from core import (TaskSample, compute_sample_fingerprint, publish_sample, sample_exists,
                  validate_sample, video_metadata, write_sample)
from . import config as defaults
from .global_stream import file_sha256, validate_candidate_manifest
from .identity import format_sample_id
from .registry import load_registries


LITS_PROFILE_ID = "M-028"
CVC300_PROFILE_ID = "M-003"
HELA_PROFILE_ID = "M-012"
U373_PROFILE_ID = "M-014"
PNG_STACK_PROFILE_IDS = frozenset({"M-034", "M-035", "M-036"})
NPY_STACK_PROFILE_IDS = frozenset(
    {"M-089", "M-091", "M-095", "M-096", "M-097", "M-098", "M-099"}
)
NIFTI_PAIR_PROFILE_IDS = frozenset({"M-037", "M-061", "M-110", "M-111"})
TOTALSEG_PROFILE_IDS = frozenset({"M-029", "M-030", "M-032", "M-033"})
CAMUS_PROFILE_ID = "M-085"
HCC_PROFILE_IDS = frozenset({"M-018", "M-019", "M-020"})
GLOBAL_STREAM_IMPLEMENTED = True
IMPLEMENTED_PROFILE_IDS = frozenset(
    {
        CVC300_PROFILE_ID,
        HELA_PROFILE_ID,
        U373_PROFILE_ID,
        LITS_PROFILE_ID,
        *PNG_STACK_PROFILE_IDS,
        *NPY_STACK_PROFILE_IDS,
        *NIFTI_PAIR_PROFILE_IDS,
        *TOTALSEG_PROFILE_IDS,
        CAMUS_PROFILE_ID,
        *HCC_PROFILE_IDS,
    }
)

NPY_SUBTASK_LABELS = {
    "M-089": {
        "MRI_LeftVentricularMyocardium": "healthy_myocardium",
        "MRI_MyocardialInfarction": "infarcted_core",
        "MRI_NoReflow": "microvascular_obstruction",
    },
    "M-091": {"MRI_Prostate": "prostate"},
    "M-095": {"MRI_VestibularSchwannoma": "vestibular_schwannoma"},
    "M-096": {
        "MRI_ProstatePeripheralZone/ADC": "peripheral_zone",
        "MRI_ProstatePeripheralZone/T2": "peripheral_zone",
        "MRI_ProstateTransitionalZone/ADC": "transition_zone",
        "MRI_ProstateTransitionalZone/T2": "transition_zone",
    },
    "M-097": {"CT_LungCancer": "lung_tumor"},
    "M-098": {"CT_PancreasCancer": "pancreatic_tumor"},
    "M-099": {"CT_ColonCancer": "colon_cancer"},
}


def window_bounds(
    length: int,
    size: int,
    stride: int,
    minimum_frames: int = defaults.MIN_FRAMES,
) -> list[tuple[int, int]]:
    if minimum_frames < 1 or size < minimum_frames or stride < 1:
        raise ValueError(
            "minimum_frames and stride must be >= 1, and window_size must "
            "be >= minimum_frames"
        )
    return [(start, min(start + size, length)) for start in range(0, length, stride)
            if min(start + size, length) - start >= minimum_frames]


def label_value_counts(labels: np.ndarray) -> dict[int, int]:
    """Count the approved uint8 label values without sorting the full volume."""
    if labels.dtype != np.dtype(np.uint8):
        raise ValueError(f"Raw labels must be uint8, found {labels.dtype}")
    if labels.size == 0:
        raise ValueError("Raw label volume must not be empty")
    counts = np.bincount(labels.ravel(order="K"), minlength=3)
    unexpected = [int(value) for value in np.flatnonzero(counts) if value not in (0, 1, 2)]
    if unexpected:
        raise ValueError(f"Raw label volume contains unexpected values: {unexpected}")
    return {value: int(counts[value]) for value in (0, 1, 2) if counts[value]}


def load_volume(path: Path) -> np.ndarray:
    import nibabel as nib

    array = np.asarray(nib.load(str(path)).dataobj)
    return np.transpose(array, (2, 1, 0))


def render_slice(image: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, high = -160.0, 240.0
    gray = ((np.clip(image, low, high) - low) / (high - low) * 255).astype(np.uint8)
    source = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    target = source.copy()
    for value, color in ((1, (0, 200, 0)), (2, (0, 0, 255))):
        mask = labels == value
        if not mask.any():
            continue
        layer = target.copy()
        layer[mask] = color
        target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(target, contours, -1, color, 1)
    return source, target


def write_video(frames: list[np.ndarray], path: Path, fps: int) -> dict[str, int | float]:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video: {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return {"width": width, "height": height, "fps": float(fps), "num_frames": len(frames)}


def validate_task_sample(sample_dir: Path) -> None:
    """Enforce Task_1's frame-aligned overlay relationship after shared validation."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    input_media = video_metadata(sample_dir / "input_video.mp4")
    target_media = video_metadata(sample_dir / "target_video.mp4")
    if input_media != target_media:
        raise ValueError("Task_1 input and target must have matching media properties")


class TaskPipeline:
    def __init__(self, config: dict | None = None):
        values = config or {}
        self.raw_root = Path(values.get("raw_root", defaults.RAW_ROOT))
        self.stage = str(values.get("stage", "local"))
        self.pr_number = values.get("pr_number")
        self.head_sha = values.get("head_sha")
        self.approved_merge_commit = values.get("approved_merge_commit")
        self.publish_uri = self._publication_uri()
        self.output_root = Path(values.get("output_root", self._default_output_root()))
        self.window_size = int(values.get("window_size", defaults.WINDOW_SIZE))
        self.stride = int(values.get("stride", defaults.STRIDE))
        self.num_samples = values.get("num_samples")
        self.sample_indices = set(values.get("sample_indices") or ())
        self.max_cases = values.get("max_cases")
        self.resume = bool(values.get("resume", True))
        self.count_only = bool(values.get("count_only", False))
        self.global_stream_run = bool(values.get("global_stream_run", False))
        self.use_canonical_raw = bool(
            values.get("use_canonical_raw", self.stage != "local")
        )
        candidate_manifest_value = values.get("candidate_manifest")
        self.candidate_manifest_sha256 = (
            file_sha256(Path(candidate_manifest_value))
            if candidate_manifest_value is not None
            else None
        )
        self.sample_index_offset = int(values.get("sample_index_offset", 0))
        if self.sample_index_offset < 0:
            raise ValueError("sample_index_offset must be non-negative")
        self.last_candidate_count: int | None = None
        self.s3 = boto3.client("s3", region_name="us-east-2")
        self.registries = load_registries(
            Path(values.get("source_registry", defaults.SOURCE_REGISTRY)),
            Path(values.get("profile_registry", defaults.PROFILE_REGISTRY)),
        )
        self.profile_id = str(values.get("profile_id", LITS_PROFILE_ID))
        if self.profile_id not in self.registries.profiles_by_id:
            raise ValueError(f"Unknown profile_id: {self.profile_id}")
        if self.profile_id not in IMPLEMENTED_PROFILE_IDS:
            raise NotImplementedError(
                f"{self.profile_id} does not yet have an implemented adapter"
            )
        self.profile = self.registries.profiles_by_id[self.profile_id]
        self.source_family = self.registries.sources_by_id[self.profile["source_id"]]
        if self.stage != "local" and (
            set(self.registries.profiles_by_id) != IMPLEMENTED_PROFILE_IDS
            or not GLOBAL_STREAM_IMPLEMENTED
            or not self.global_stream_run
        ):
            raise RuntimeError(
                "Validation/Final publication is disabled until all frozen Task_1 profiles "
                "have implemented adapters and the global cross-profile candidate stream "
                "coordinator is active"
            )
        if self.global_stream_run:
            if candidate_manifest_value is None:
                raise RuntimeError(
                    "Global stream generation requires a COMPLETE global "
                    "candidate manifest"
                )
            validate_candidate_manifest(
                Path(candidate_manifest_value),
                self.registries,
                Path(values.get("profile_registry", defaults.PROFILE_REGISTRY)),
                Path(values.get("source_registry", defaults.SOURCE_REGISTRY)),
            )
        elif self.stage != "local":
            raise RuntimeError(
                "Validation/Final publication requires the global stream "
                "coordinator"
            )

    def _publication_uri(self) -> str | None:
        if self.stage == "local":
            return None
        if self.stage == "validation":
            if not isinstance(self.pr_number, int) or self.pr_number < 1 or not self.head_sha:
                raise ValueError("validation stage requires a PR number and exact head SHA")
            return f"{defaults.VALIDATION_S3_URI}/pr-{self.pr_number}/{self.head_sha}/gate-b"
        if self.stage == "final":
            if not self.approved_merge_commit:
                raise ValueError("final stage requires the merged Gate-B commit")
            return defaults.FINAL_S3_URI
        raise ValueError(f"Unknown publication stage: {self.stage}")

    def _default_output_root(self) -> Path:
        if self.stage == "local":
            return defaults.LOCAL_OUTPUT_ROOT
        if self.stage == "validation":
            return defaults.VALIDATION_OUTPUT_ROOT / f"pr-{self.pr_number}" / str(self.head_sha) / "gate-b"
        return defaults.FINAL_OUTPUT_ROOT

    def cases(self) -> list[str]:
        parsed = urlparse(self._runtime_source_uri())
        prefix = f"{parsed.path.strip('/')}/Task03_Liver/imagesTr/"
        paginator = self.s3.get_paginator("list_objects_v2")
        names = []
        for page in paginator.paginate(Bucket=parsed.netloc, Prefix=prefix):
            names.extend(Path(item["Key"]).name for item in page.get("Contents", []) if item["Key"].endswith(".nii.gz"))
        names.sort(key=lambda name: int(name.removeprefix("liver_").removesuffix(".nii.gz")))
        return names[: int(self.max_cases)] if self.max_cases else names

    def download_raw_file(self, kind: str, filename: str) -> Path:
        if kind not in {"imagesTr", "labelsTr"}:
            raise ValueError(f"Unknown Raw object kind: {kind}")
        parsed = urlparse(self._runtime_source_uri())
        destination = self.raw_root / "Task03_Liver" / kind / filename
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            key = f"{parsed.path.strip('/')}/Task03_Liver/{kind}/{filename}"
            self.s3.download_file(parsed.netloc, key, str(destination))
        return destination

    def download_case(self, filename: str) -> tuple[Path, Path]:
        return (self.download_raw_file("imagesTr", filename),
                self.download_raw_file("labelsTr", filename))

    def audit_labels(self) -> dict:
        """Audit every Raw label value and describe deterministic candidate windows."""
        import nibabel as nib

        if self.profile_id != LITS_PROFILE_ID:
            raise ValueError("--audit-labels-only currently supports only M-028")
        filenames = self.cases()
        if not self.max_cases:
            expected = [f"liver_{index}.nii.gz" for index in range(131)]
            if filenames != expected:
                raise ValueError("Full label audit requires the complete numeric case set 0-130")
        aggregate = {value: 0 for value in (0, 1, 2)}
        windows = []
        sample_index = 0
        tumor_positive_cases = 0
        for filename in filenames:
            label_path = self.download_raw_file("labelsTr", filename)
            image = nib.load(str(label_path))
            if np.dtype(image.get_data_dtype()) != np.dtype(np.uint8):
                raise ValueError(f"{filename}: Raw labels must be uint8")
            labels = np.asanyarray(image.dataobj)
            if labels.ndim != 3:
                raise ValueError(f"{filename}: Raw labels must be three-dimensional")
            counts = label_value_counts(labels)
            if counts.get(1, 0) == 0:
                raise ValueError(f"{filename}: liver label 1 is missing")
            for value, count in counts.items():
                aggregate[value] += count
            case_has_tumor = counts.get(2, 0) > 0
            tumor_positive_cases += int(case_has_tumor)
            for start, end in window_bounds(labels.shape[2], self.window_size, self.stride):
                windows.append({
                    "sample_index": sample_index,
                    "sample_id": format_sample_id(sample_index),
                    "profile_id": LITS_PROFILE_ID,
                    "source_id": filename.removesuffix(".nii.gz"),
                    "start_frame": start,
                    "end_frame": end - 1,
                    "num_frames": end - start,
                    "has_tumor": bool(np.any(labels[:, :, start:end] == 2)),
                })
                sample_index += 1
            del labels
            gc.collect()
        observed = [value for value, count in aggregate.items() if count]
        if not self.max_cases and observed != [0, 1, 2]:
            raise ValueError(f"Full label audit must observe values 0, 1, and 2; found {observed}")
        full_window_count = sum(window["num_frames"] == self.window_size for window in windows)
        tail_window_count = len(windows) - full_window_count
        if not self.max_cases and (full_window_count, tail_window_count) != (918, 82):
            raise ValueError("Full label audit must derive 918 full windows and 82 valid tails")
        return {
            "status": "PASS",
            "case_count": len(filenames),
            "tumor_positive_case_count": tumor_positive_cases,
            "tumor_negative_case_count": len(filenames) - tumor_positive_cases,
            "candidate_count": len(windows),
            "full_window_count": full_window_count,
            "tail_window_count": tail_window_count,
            "tumor_positive_window_count": sum(window["has_tumor"] for window in windows),
            "tumor_negative_window_count": sum(not window["has_tumor"] for window in windows),
            "observed_values": observed,
            "voxel_counts": {str(value): aggregate[value] for value in observed},
            "windows": windows,
        }

    def _canonical_source_uri(self, relative_key: str) -> str:
        pointer_key = self.source_family.get("canonical_pointer_key")
        if self.source_family.get("copy_policy", "copy") == "reference_only":
            if not pointer_key:
                raise ValueError("reference-only source is missing canonical_pointer_key")
            return f"{defaults.RAW_S3_URI}/{pointer_key}"
        destination = self.source_family["destination_prefix"].strip("/")
        return f"{defaults.RAW_S3_URI}/{destination}/{relative_key.lstrip('/')}"

    def _runtime_source_uri(self) -> str:
        if (
            self.source_family.get("copy_policy", "copy") == "reference_only"
            or not self.use_canonical_raw
        ):
            return self.source_family["selected_source_uri"]
        destination = self.source_family["destination_prefix"].strip("/")
        return f"{defaults.RAW_S3_URI}/{destination}/"

    def _original_source_object_uri(self, relative_key: str) -> str:
        return (
            f"{self.source_family['selected_source_uri'].rstrip('/')}/"
            f"{relative_key.lstrip('/')}"
        )

    def _sample_id(self, profile_local_index: int) -> str:
        return format_sample_id(
            self.sample_index_offset + profile_local_index
        )

    def _write_rendered_sample(
        self,
        *,
        sample_index: int,
        source_frames: list[np.ndarray],
        target_frames: list[np.ndarray],
        source_sample_id: str,
        split: str,
        canonical_source_uri: str,
        source_object_uris: list[str],
        candidate_native_id: str,
        annotations: dict,
        fps: int,
    ) -> Path | None:
        if self.count_only:
            return None
        sample_id = self._sample_id(sample_index)
        if self.resume and self.publish_uri and sample_exists(
            sample_id, self.publish_uri, s3_client=self.s3
        ):
            print(f"[skip] {sample_id} already exists in {self.stage}")
            return None
        local_destination = self.output_root / sample_id
        if self.resume and local_destination.exists():
            validate_task_sample(local_destination)
            print(f"[skip] {sample_id} already exists locally")
            return None
        with tempfile.TemporaryDirectory(prefix=f"task1-{self.profile_id.lower()}-") as temporary:
            temporary = Path(temporary)
            input_path, target_path = temporary / "input.mp4", temporary / "target.mp4"
            input_media = write_video(source_frames, input_path, fps)
            target_media = write_video(target_frames, target_path, fps)
            candidate_metadata = {
                "native_id": candidate_native_id,
                "mode": self.profile["candidate_mode"],
            }
            if self.global_stream_run:
                candidate_metadata.update(
                    {
                        "profile_local_index": sample_index,
                        "global_index": self.sample_index_offset + sample_index,
                        "global_manifest_sha256": (
                            self.candidate_manifest_sha256
                        ),
                    }
                )
            metadata = {
                "schema_version": "1.1",
                "sample_id": sample_id,
                "task": {
                    "id": defaults.TASK_ID,
                    "name": defaults.TASK_NAME,
                    "modality": "v2v",
                },
                "source": {
                    "dataset": self.source_family["dataset_name"],
                    "split": split,
                    "sample_id": source_sample_id,
                    "uri": canonical_source_uri,
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": defaults.TASK_NAME,
                    "version": defaults.PIPELINE_VERSION,
                },
                "optional": {
                    "profile": {
                        "id": self.profile["profile_id"],
                        "name": self.profile["name"],
                    },
                    "provenance": {
                        "source_id": self.source_family["source_id"],
                        "source_object_uris": source_object_uris,
                    },
                    "candidate": candidate_metadata,
                    "annotations": annotations,
                },
            }
            metadata["identity"] = {
                "sample_fingerprint": compute_sample_fingerprint(metadata)
            }
            output = write_sample(
                TaskSample(
                    sample_id,
                    self.profile["prompt"],
                    input_path,
                    target_path,
                    metadata,
                ),
                self.output_root,
            )
            validate_task_sample(output)
            if self.publish_uri:
                publish_sample(output, self.publish_uri)
            return output

    def _run_cvc300(self) -> list[Path]:
        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        image_prefix = f"{root}/images/"
        mask_prefix = f"{root}/masks/"
        paginator = self.s3.get_paginator("list_objects_v2")
        images: dict[str, str] = {}
        masks: dict[str, str] = {}
        for prefix, destination in ((image_prefix, images), (mask_prefix, masks)):
            for page in paginator.paginate(Bucket=parsed.netloc, Prefix=prefix):
                for item in page.get("Contents", []):
                    if item["Key"].lower().endswith(".png"):
                        destination[Path(item["Key"]).name] = item["Key"]
        if set(images) != set(masks):
            raise ValueError("CVC-300 image/mask filename sets do not match")
        names = sorted(images, key=lambda name: int(Path(name).stem))
        if self.max_cases is not None:
            names = names[: int(self.max_cases)]
        if self.count_only:
            self.last_candidate_count = len(names)
            return []
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        for sample_index, filename in enumerate(names):
            if self.num_samples is not None and sample_index >= int(self.num_samples):
                break
            if self.sample_indices and sample_index > max(self.sample_indices):
                break
            if self.sample_indices and sample_index not in self.sample_indices:
                continue
            image_body = self.s3.get_object(
                Bucket=parsed.netloc, Key=images[filename]
            )["Body"].read()
            mask_body = self.s3.get_object(
                Bucket=parsed.netloc, Key=masks[filename]
            )["Body"].read()
            image = cv2.imdecode(np.frombuffer(image_body, np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(np.frombuffer(mask_body, np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None or image.shape[:2] != mask.shape:
                raise ValueError(f"CVC-300 invalid image/mask pair: {filename}")
            foreground = mask > 0
            target = image.copy()
            if foreground.any():
                layer = target.copy()
                layer[foreground] = (0, 200, 0)
                target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                contours, _ = cv2.findContours(
                    foreground.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(target, contours, -1, (0, 200, 0), 1)
            frame_count = int(
                self.registries.profile_registry["candidate_contract"][
                    "static_image_video"
                ]["frames"]
            )
            fps = int(
                self.registries.profile_registry["candidate_contract"][
                    "static_image_video"
                ]["fps"]
            )
            image_uri = self._original_source_object_uri(
                f"images/{filename}"
            )
            mask_uri = self._original_source_object_uri(
                f"masks/{filename}"
            )
            output = self._write_rendered_sample(
                sample_index=sample_index,
                source_frames=[image.copy() for _ in range(frame_count)],
                target_frames=[target.copy() for _ in range(frame_count)],
                source_sample_id=Path(filename).stem,
                split="all",
                canonical_source_uri=self._canonical_source_uri(
                    f"images/{filename}"
                ),
                source_object_uris=[image_uri, mask_uri],
                candidate_native_id=Path(filename).stem,
                annotations={
                    "labels": {
                        "polyp": {
                            "color_rgb": [0, 200, 0],
                        }
                    },
                    "present_labels": ["polyp"] if foreground.any() else [],
                },
                fps=fps,
            )
            if output is not None:
                outputs.append(output)
        if self.sample_indices and names and max(self.sample_indices) >= len(names):
            raise ValueError(
                f"Requested sample index exceeds the {len(names)} available candidates"
            )
        self.last_candidate_count = len(names)
        return outputs

    def _run_ctc_sparse(self) -> list[Path]:
        if self.profile_id not in {HELA_PROFILE_ID, U373_PROFILE_ID}:
            raise AssertionError("CTC sparse adapter called for a non-CTC profile")
        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        paginator = self.s3.get_paginator("list_objects_v2")
        objects: list[str] = []
        for page in paginator.paginate(Bucket=parsed.netloc, Prefix=root_prefix):
            objects.extend(
                item["Key"]
                for item in page.get("Contents", [])
                if item["Key"].lower().endswith((".tif", ".tiff"))
            )
        images: dict[tuple[str, str], str] = {}
        labels: dict[tuple[str, str], str] = {}
        for key in objects:
            relative = key.removeprefix(root_prefix)
            if self.profile_id == HELA_PROFILE_ID:
                image_match = re.fullmatch(
                    r"Fluo-N2DL-HeLa/(01|02)/t(\d+)\.tif", relative
                )
                label_match = re.fullmatch(
                    r"Fluo-N2DL-HeLa/(01|02)_GT/SEG/man_seg(\d+)\.tif",
                    relative,
                )
            else:
                image_match = re.fullmatch(r"images/(01|02)/t(\d+)\.tif", relative)
                label_match = re.fullmatch(
                    r"labels/gt_seg/(01|02)/man_seg(\d+)\.tif", relative
                )
            if image_match:
                images[image_match.groups()] = key
            if label_match:
                labels[label_match.groups()] = key
        labeled_frames = sorted(
            set(images) & set(labels),
            key=lambda token: (int(token[0]), int(token[1])),
        )
        expected = 36 if self.profile_id == HELA_PROFILE_ID else 34
        if len(labeled_frames) != expected or set(labels) - set(images):
            raise ValueError(
                f"{self.profile_id}: expected {expected} paired GT frames, "
                f"found {len(labeled_frames)}"
            )
        if self.max_cases is not None:
            labeled_frames = labeled_frames[: int(self.max_cases)]
        if self.count_only:
            self.last_candidate_count = len(labeled_frames)
            return []
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        static_contract = self.registries.profile_registry["candidate_contract"][
            "static_image_video"
        ]
        frame_count = int(static_contract["frames"])
        fps = int(static_contract["fps"])
        label_name = self.profile["labels"][0]["name"]
        color_rgb = self.profile["labels"][0]["color_rgb"]
        color_bgr = tuple(reversed(color_rgb))
        for sample_index, token in enumerate(labeled_frames):
            if self.num_samples is not None and sample_index >= int(self.num_samples):
                break
            if self.sample_indices and sample_index > max(self.sample_indices):
                break
            if self.sample_indices and sample_index not in self.sample_indices:
                continue
            image_key = images[token]
            label_key = labels[token]
            image_body = self.s3.get_object(
                Bucket=parsed.netloc, Key=image_key
            )["Body"].read()
            label_body = self.s3.get_object(
                Bucket=parsed.netloc, Key=label_key
            )["Body"].read()
            image_raw = cv2.imdecode(
                np.frombuffer(image_body, np.uint8), cv2.IMREAD_UNCHANGED
            )
            mask = cv2.imdecode(
                np.frombuffer(label_body, np.uint8), cv2.IMREAD_UNCHANGED
            )
            if image_raw is None or mask is None:
                raise ValueError(f"{self.profile_id}: unreadable TIFF pair {token}")
            if image_raw.ndim == 3:
                image_raw = image_raw[:, :, 0]
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            if image_raw.shape != mask.shape:
                raise ValueError(f"{self.profile_id}: geometry mismatch for {token}")
            minimum = float(image_raw.min())
            maximum = float(image_raw.max())
            if maximum > minimum:
                gray = (
                    (image_raw.astype(np.float64) - minimum)
                    / (maximum - minimum)
                    * 255
                ).astype(np.uint8)
            else:
                gray = np.zeros_like(image_raw, dtype=np.uint8)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            foreground = mask > 0
            if not foreground.any():
                raise ValueError(f"{self.profile_id}: GT frame {token} is empty")
            layer = image.copy()
            layer[foreground] = color_bgr
            target = cv2.addWeighted(layer, 0.5, image, 0.5, 0)
            contours, _ = cv2.findContours(
                foreground.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(target, contours, -1, color_bgr, 1)
            sequence, frame = token
            output = self._write_rendered_sample(
                sample_index=sample_index,
                source_frames=[image.copy() for _ in range(frame_count)],
                target_frames=[target.copy() for _ in range(frame_count)],
                source_sample_id=f"{sequence}:{frame}",
                split="train",
                canonical_source_uri=self._canonical_source_uri(
                    image_key.removeprefix(root_prefix)
                ),
                source_object_uris=[
                    self._original_source_object_uri(
                        image_key.removeprefix(root_prefix)
                    ),
                    self._original_source_object_uri(
                        label_key.removeprefix(root_prefix)
                    ),
                ],
                candidate_native_id=f"{sequence}:frame={frame}",
                annotations={
                    "labels": {
                        label_name: {
                            "color_rgb": color_rgb,
                        }
                    },
                    "present_labels": [label_name],
                    "instance_count": int(len(np.unique(mask[foreground]))),
                },
                fps=fps,
            )
            if output is not None:
                outputs.append(output)
        if (
            self.sample_indices
            and labeled_frames
            and max(self.sample_indices) >= len(labeled_frames)
        ):
            raise ValueError(
                f"Requested sample index exceeds the {len(labeled_frames)} "
                "available candidates"
            )
        self.last_candidate_count = len(labeled_frames)
        return outputs

    @staticmethod
    def _png_case_and_slice(filename: str) -> tuple[str, int]:
        match = re.fullmatch(r"(.+)_(\d+)\.png", filename)
        if not match:
            raise ValueError(f"Cannot parse PNG case/slice filename: {filename}")
        return match.group(1), int(match.group(2))

    @staticmethod
    def _normalize_grayscale_image(image_raw: np.ndarray) -> np.ndarray:
        if image_raw.ndim == 3:
            if image_raw.shape[2] == 3:
                return image_raw.astype(np.uint8, copy=False)
            image_raw = image_raw[:, :, 0]
        if image_raw.dtype == np.uint8:
            gray = image_raw
        else:
            minimum = float(image_raw.min())
            maximum = float(image_raw.max())
            if maximum > minimum:
                gray = (
                    (image_raw.astype(np.float64) - minimum)
                    / (maximum - minimum)
                    * 255
                ).astype(np.uint8)
            else:
                gray = np.zeros_like(image_raw, dtype=np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _run_png_stack(self) -> list[Path]:
        if self.profile_id not in PNG_STACK_PROFILE_IDS:
            raise AssertionError("PNG stack adapter called for unsupported profile")
        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        paginator = self.s3.get_paginator("list_objects_v2")
        images: dict[str, str] = {}
        labels: dict[str, str] = {}
        for folder, destination in (("images", images), ("labels", labels)):
            prefix = f"{root_prefix}{folder}/"
            for page in paginator.paginate(Bucket=parsed.netloc, Prefix=prefix):
                for item in page.get("Contents", []):
                    if item["Key"].lower().endswith(".png"):
                        destination[Path(item["Key"]).name] = item["Key"]
        if set(images) != set(labels):
            raise ValueError(f"{self.profile_id}: PNG image/label filename sets differ")
        cases: dict[str, list[tuple[int, str]]] = {}
        for filename in images:
            case_id, slice_index = self._png_case_and_slice(filename)
            cases.setdefault(case_id, []).append((slice_index, filename))
        case_ids = sorted(cases)
        if self.max_cases is not None:
            case_ids = case_ids[: int(self.max_cases)]
        candidates: list[tuple[str, list[tuple[int, str]], int, int]] = []
        stack_contract = self.registries.profile_registry["candidate_contract"][
            "case_slice_stack_window"
        ]
        for case_id in case_ids:
            slices = sorted(cases[case_id])
            observed_indices = [index for index, _ in slices]
            if len(observed_indices) != len(set(observed_indices)):
                raise ValueError(f"{self.profile_id}/{case_id}: duplicate slice index")
            for start, end in window_bounds(
                len(slices),
                int(stack_contract["max_frames"]),
                int(stack_contract["stride"]),
                int(stack_contract["minimum_tail_frames"]),
            ):
                candidates.append((case_id, slices, start, end))
        if self.count_only:
            self.last_candidate_count = len(candidates)
            return []
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        declared_labels = {
            int(label["source"]): label for label in self.profile["labels"]
        }
        annotation_labels = {
            label["name"]: {"color_rgb": label["color_rgb"]}
            for label in self.profile["labels"]
        }
        for sample_index, (case_id, slices, start, end) in enumerate(candidates):
            if self.num_samples is not None and sample_index >= int(self.num_samples):
                break
            if self.sample_indices and sample_index > max(self.sample_indices):
                break
            if self.sample_indices and sample_index not in self.sample_indices:
                continue
            source_frames: list[np.ndarray] = []
            target_frames: list[np.ndarray] = []
            present_labels: set[str] = set()
            source_object_uris: list[str] = []
            geometry: dict[str, int] | None = None
            selected = slices[start:end]
            for _, filename in selected:
                image_key = images[filename]
                label_key = labels[filename]
                image_body = self.s3.get_object(
                    Bucket=parsed.netloc, Key=image_key
                )["Body"].read()
                label_body = self.s3.get_object(
                    Bucket=parsed.netloc, Key=label_key
                )["Body"].read()
                image_raw = cv2.imdecode(
                    np.frombuffer(image_body, np.uint8), cv2.IMREAD_UNCHANGED
                )
                mask = cv2.imdecode(
                    np.frombuffer(label_body, np.uint8), cv2.IMREAD_UNCHANGED
                )
                if image_raw is None or mask is None:
                    raise ValueError(
                        f"{self.profile_id}: unreadable PNG pair {filename}"
                    )
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                source = self._normalize_grayscale_image(image_raw)
                if source.shape[:2] != mask.shape:
                    raise ValueError(
                        f"{self.profile_id}: geometry mismatch for {filename}"
                    )
                source_height, source_width = mask.shape
                pad_bottom = source_height % 2
                pad_right = source_width % 2
                current_geometry = {
                    "source_width": source_width,
                    "source_height": source_height,
                    "pad_right": pad_right,
                    "pad_bottom": pad_bottom,
                }
                if geometry is None:
                    geometry = current_geometry
                elif geometry != current_geometry:
                    raise ValueError(
                        f"{self.profile_id}/{case_id}: slice geometry drifts "
                        "within one case"
                    )
                if pad_bottom or pad_right:
                    source = cv2.copyMakeBorder(
                        source,
                        0,
                        pad_bottom,
                        0,
                        pad_right,
                        cv2.BORDER_CONSTANT,
                        value=(0, 0, 0),
                    )
                    mask = cv2.copyMakeBorder(
                        mask,
                        0,
                        pad_bottom,
                        0,
                        pad_right,
                        cv2.BORDER_CONSTANT,
                        value=0,
                    )
                observed = {int(value) for value in np.unique(mask)}
                unexpected = observed - {0, *declared_labels}
                if unexpected:
                    raise ValueError(
                        f"{self.profile_id}/{filename}: unexpected labels "
                        f"{sorted(unexpected)}"
                    )
                target = source.copy()
                for value, label in declared_labels.items():
                    foreground = mask == value
                    if not foreground.any():
                        continue
                    present_labels.add(label["name"])
                    color_bgr = tuple(reversed(label["color_rgb"]))
                    layer = target.copy()
                    layer[foreground] = color_bgr
                    target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                    contours, _ = cv2.findContours(
                        foreground.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    cv2.drawContours(target, contours, -1, color_bgr, 1)
                source_frames.append(source)
                target_frames.append(target)
                source_object_uris.extend(
                    [
                        self._original_source_object_uri(
                            image_key.removeprefix(root_prefix)
                        ),
                        self._original_source_object_uri(
                            label_key.removeprefix(root_prefix)
                        ),
                    ]
                )
            first_filename = selected[0][1]
            first_native_slice = selected[0][0]
            last_native_slice = selected[-1][0]
            output = self._write_rendered_sample(
                sample_index=sample_index,
                source_frames=source_frames,
                target_frames=target_frames,
                source_sample_id=case_id,
                split="all",
                canonical_source_uri=self._canonical_source_uri(
                    f"images/{first_filename}"
                ),
                source_object_uris=source_object_uris,
                candidate_native_id=(
                    f"{case_id}:slices={first_native_slice}-{last_native_slice}"
                ),
                annotations={
                    "labels": annotation_labels,
                    "present_labels": sorted(present_labels),
                    "window": {
                        "start_frame": start,
                        "end_frame": end - 1,
                        "num_frames": end - start,
                        "first_native_slice": first_native_slice,
                        "last_native_slice": last_native_slice,
                    },
                    "geometry": geometry,
                },
                fps=defaults.FPS,
            )
            if output is not None:
                outputs.append(output)
        if self.sample_indices and candidates and max(self.sample_indices) >= len(
            candidates
        ):
            raise ValueError(
                f"Requested sample index exceeds the {len(candidates)} "
                "available candidates"
            )
        self.last_candidate_count = len(candidates)
        return outputs

    @staticmethod
    def _npy_case_and_slice(filename: str) -> tuple[str, int]:
        for pattern in (
            r"(.+?)--x_(\d+)\.npy",
            r"(.+?)_sliceid_(\d+)\.npy",
            r"(.+?)_frame(\d+)\.npy",
        ):
            match = re.fullmatch(pattern, filename)
            if match:
                return match.group(1), int(match.group(2))
        raise ValueError(f"Cannot parse NPY case/slice filename: {filename}")

    def _run_npy_stack(self) -> list[Path]:
        if self.profile_id not in NPY_STACK_PROFILE_IDS:
            raise AssertionError("NPY stack adapter called for unsupported profile")
        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        paginator = self.s3.get_paginator("list_objects_v2")
        image_keys: dict[tuple[str, str], str] = {}
        label_keys: dict[tuple[str, str], str] = {}
        allowed_subtasks = NPY_SUBTASK_LABELS[self.profile_id]
        for page in paginator.paginate(Bucket=parsed.netloc, Prefix=root_prefix):
            for item in page.get("Contents", []):
                relative = item["Key"].removeprefix(root_prefix)
                if not relative.endswith(".npy"):
                    continue
                if "/npy_imgs/" in relative:
                    subtask, filename = relative.split("/npy_imgs/", 1)
                    if subtask in allowed_subtasks:
                        image_keys[(subtask, filename)] = item["Key"]
                elif "/npy_gts/" in relative:
                    subtask, filename = relative.split("/npy_gts/", 1)
                    if subtask in allowed_subtasks:
                        label_keys[(subtask, filename)] = item["Key"]
        if set(image_keys) != set(label_keys):
            raise ValueError(f"{self.profile_id}: NPY image/label pairs differ")

        cases: dict[
            tuple[str, str],
            dict[int, dict[str, list[tuple[str, str, str]]]],
        ] = {}
        for (subtask, filename), image_key in image_keys.items():
            case_id, slice_index = self._npy_case_and_slice(filename)
            parts = subtask.split("/")
            modality = parts[1] if self.profile_id == "M-096" else ""
            label_name = allowed_subtasks[subtask]
            case_slices = cases.setdefault((modality, case_id), {})
            slice_labels = case_slices.setdefault(slice_index, {})
            slice_labels.setdefault(label_name, []).append(
                (image_key, label_keys[(subtask, filename)], subtask)
            )
        case_keys = sorted(cases, key=lambda key: (key[0], key[1]))
        if self.max_cases is not None:
            case_keys = case_keys[: int(self.max_cases)]
        stack_contract = self.registries.profile_registry["candidate_contract"][
            "case_slice_stack_window"
        ]
        candidates: list[
            tuple[
                tuple[str, str],
                list[tuple[int, dict[str, list[tuple[str, str, str]]]]],
                int,
                int,
            ]
        ] = []
        for case_key in case_keys:
            slices = sorted(cases[case_key].items())
            for start, end in window_bounds(
                len(slices),
                int(stack_contract["max_frames"]),
                int(stack_contract["stride"]),
                int(stack_contract["minimum_tail_frames"]),
            ):
                candidates.append((case_key, slices, start, end))
        if self.count_only:
            self.last_candidate_count = len(candidates)
            return []

        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        labels_by_name = {label["name"]: label for label in self.profile["labels"]}
        annotation_labels = {
            name: {"color_rgb": label["color_rgb"]}
            for name, label in labels_by_name.items()
        }
        for sample_index, (case_key, slices, start, end) in enumerate(candidates):
            if self.num_samples is not None and sample_index >= int(self.num_samples):
                break
            if self.sample_indices and sample_index > max(self.sample_indices):
                break
            if self.sample_indices and sample_index not in self.sample_indices:
                continue
            modality, case_id = case_key
            selected = slices[start:end]
            source_frames: list[np.ndarray] = []
            target_frames: list[np.ndarray] = []
            present_labels: set[str] = set()
            source_object_uris: list[str] = []
            first_image_key: str | None = None
            geometry: tuple[int, int] | None = None
            for slice_index, slice_labels in selected:
                decoded_images: list[np.ndarray] = []
                decoded_masks: dict[str, np.ndarray] = {}
                for label_name in labels_by_name:
                    pairs = slice_labels.get(label_name, [])
                    for image_key, label_key, _subtask in pairs:
                        image_body = self.s3.get_object(
                            Bucket=parsed.netloc, Key=image_key
                        )["Body"].read()
                        label_body = self.s3.get_object(
                            Bucket=parsed.netloc, Key=label_key
                        )["Body"].read()
                        image_array = np.load(
                            io.BytesIO(image_body), allow_pickle=False
                        )
                        mask_array = np.load(
                            io.BytesIO(label_body), allow_pickle=False
                        )
                        if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
                            mask_array = mask_array[:, :, 0]
                        if mask_array.ndim != 2:
                            raise ValueError(
                                f"{self.profile_id}: mask is not 2D at "
                                f"{case_id}/{slice_index}"
                            )
                        observed = {int(value) for value in np.unique(mask_array)}
                        if not observed <= {0, 1}:
                            raise ValueError(
                                f"{self.profile_id}: binary subtask has values "
                                f"{sorted(observed)}"
                            )
                        decoded_images.append(image_array)
                        previous = decoded_masks.get(label_name)
                        binary = mask_array > 0
                        decoded_masks[label_name] = (
                            binary
                            if previous is None
                            else np.logical_or(previous, binary)
                        )
                        if first_image_key is None:
                            first_image_key = image_key
                        source_object_uris.extend(
                            [
                                self._original_source_object_uri(
                                    image_key.removeprefix(root_prefix)
                                ),
                                self._original_source_object_uri(
                                    label_key.removeprefix(root_prefix)
                                ),
                            ]
                        )
                if not decoded_images:
                    raise ValueError(
                        f"{self.profile_id}: no selected subtask at "
                        f"{case_id}/{slice_index}"
                    )
                reference_image = decoded_images[0]
                if any(
                    image.shape != reference_image.shape
                    or not np.array_equal(image, reference_image)
                    for image in decoded_images[1:]
                ):
                    raise ValueError(
                        f"{self.profile_id}: merged subtask images differ at "
                        f"{case_id}/{slice_index}"
                    )
                source = self._normalize_grayscale_image(reference_image)
                if geometry is None:
                    geometry = source.shape[:2]
                elif geometry != source.shape[:2]:
                    raise ValueError(
                        f"{self.profile_id}/{case_id}: source geometry drifts"
                    )
                target = source.copy()
                for label_name, label in labels_by_name.items():
                    foreground = decoded_masks.get(label_name)
                    if foreground is None or not foreground.any():
                        continue
                    if foreground.shape != source.shape[:2]:
                        raise ValueError(
                            f"{self.profile_id}: image/mask geometry mismatch"
                        )
                    present_labels.add(label_name)
                    color_bgr = tuple(reversed(label["color_rgb"]))
                    layer = target.copy()
                    layer[foreground] = color_bgr
                    target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                    contours, _ = cv2.findContours(
                        foreground.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    cv2.drawContours(target, contours, -1, color_bgr, 1)
                source_frames.append(source)
                target_frames.append(target)
            if first_image_key is None:
                raise AssertionError("NPY candidate has no source image")
            first_native_slice = selected[0][0]
            last_native_slice = selected[-1][0]
            display_case_id = f"{modality}:{case_id}" if modality else case_id
            output = self._write_rendered_sample(
                sample_index=sample_index,
                source_frames=source_frames,
                target_frames=target_frames,
                source_sample_id=display_case_id,
                split="all",
                canonical_source_uri=self._canonical_source_uri(
                    first_image_key.removeprefix(root_prefix)
                ),
                source_object_uris=source_object_uris,
                candidate_native_id=(
                    f"{display_case_id}:slices={first_native_slice}-"
                    f"{last_native_slice}"
                ),
                annotations={
                    "labels": annotation_labels,
                    "present_labels": sorted(present_labels),
                    "imaging_variant": modality or None,
                    "window": {
                        "start_frame": start,
                        "end_frame": end - 1,
                        "num_frames": end - start,
                        "first_native_slice": first_native_slice,
                        "last_native_slice": last_native_slice,
                    },
                },
                fps=defaults.FPS,
            )
            if output is not None:
                outputs.append(output)
        if self.sample_indices and candidates and max(self.sample_indices) >= len(
            candidates
        ):
            raise ValueError(
                f"Requested sample index exceeds the {len(candidates)} "
                "available candidates"
            )
        self.last_candidate_count = len(candidates)
        return outputs

    def _download_source_object(
        self,
        bucket: str,
        key: str,
        relative_key: str,
    ) -> Path:
        destination = (
            self.raw_root / "sources" / self.source_family["source_id"] / relative_key
        )
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(bucket, key, str(destination))
        return destination

    @staticmethod
    def _label_source_values(source: int | str) -> set[int]:
        if isinstance(source, int) and not isinstance(source, bool):
            return {source}
        if isinstance(source, str) and re.fullmatch(r"\d+(?:\|\d+)*", source):
            return {int(value) for value in source.split("|")}
        raise ValueError(f"Numeric NIfTI profile has invalid label source: {source!r}")

    @staticmethod
    def _normalize_volume_frame(frame: np.ndarray, modality: str) -> np.ndarray:
        values = frame.astype(np.float32)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError("volume frame has no finite intensity")
        if modality in {"abdominal_ct", "contrast_enhanced_ct", "ct"}:
            low, high = -160.0, 240.0
        else:
            low, high = np.percentile(finite, [1.0, 99.0])
            if high <= low:
                low, high = float(finite.min()), float(finite.max())
            if high <= low:
                return np.zeros((*frame.shape, 3), dtype=np.uint8)
        gray = (
            (np.clip(values, low, high) - low) / (high - low) * 255
        ).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _nifti_pairs(
        self,
        bucket: str,
        root_prefix: str,
    ) -> list[tuple[str, str, str, str, str]]:
        paginator = self.s3.get_paginator("list_objects_v2")
        relative_keys = []
        for page in paginator.paginate(Bucket=bucket, Prefix=root_prefix):
            relative_keys.extend(
                item["Key"].removeprefix(root_prefix)
                for item in page.get("Contents", [])
                if item["Key"].endswith(".nii.gz")
            )
        key_set = set(relative_keys)
        pairs: list[tuple[str, str, str, str, str]] = []
        if self.profile_id == "M-037":
            for split, image_folder, label_folder in (
                ("train", "imagesTr", "labelsTr"),
                ("validation", "imagesVa", "labelsVa"),
            ):
                for image_relative in sorted(
                    key for key in key_set if key.startswith(f"{image_folder}/")
                ):
                    filename = Path(image_relative).name
                    label_relative = f"{label_folder}/{filename}"
                    if label_relative not in key_set:
                        raise ValueError(f"AMOS missing label for {image_relative}")
                    case_id = filename.removesuffix(".nii.gz")
                    pairs.append(
                        (split, case_id, image_relative, label_relative, image_relative)
                    )
            expected = 360
        elif self.profile_id == "M-061":
            for label_relative in sorted(
                key for key in key_set if key.endswith("_seg.nii.gz")
            ):
                case_id = label_relative.split("/")[0]
                image_relative = f"{case_id}/{case_id}_flair.nii.gz"
                if image_relative not in key_set:
                    if case_id == "BraTS2021_00026":
                        continue
                    raise ValueError(f"BraTS missing FLAIR for {case_id}")
                pairs.append(
                    ("train", case_id, image_relative, label_relative, image_relative)
                )
            expected = 1250
        elif self.profile_id == "M-110":
            for image_relative in sorted(
                key for key in key_set if key.startswith("KiTS23/Images/")
            ):
                filename = Path(image_relative).name
                label_relative = f"KiTS23/Masks/{filename}"
                if label_relative not in key_set:
                    raise ValueError(f"KiTS23 missing mask for {filename}")
                pairs.append(
                    (
                        "all",
                        filename.removesuffix(".nii.gz"),
                        image_relative,
                        label_relative,
                        image_relative,
                    )
                )
            expected = 489
        elif self.profile_id == "M-111":
            for image_relative in sorted(
                key
                for key in key_set
                if key.startswith("FLARE22Train/images/")
            ):
                filename = Path(image_relative).name
                label_filename = filename.replace("_0000.nii.gz", ".nii.gz")
                label_relative = f"FLARE22Train/labels/{label_filename}"
                if label_relative not in key_set:
                    raise ValueError(f"FLARE22 missing label for {filename}")
                pairs.append(
                    (
                        "train",
                        label_filename.removesuffix(".nii.gz"),
                        image_relative,
                        label_relative,
                        image_relative,
                    )
                )
            expected = 50
        else:
            raise AssertionError("NIfTI pair mapping called for unsupported profile")
        if len(pairs) != expected:
            raise ValueError(
                f"{self.profile_id}: expected {expected} NIfTI pairs, found {len(pairs)}"
            )
        return pairs

    def _run_nifti_pairs(self) -> list[Path]:
        if self.profile_id not in NIFTI_PAIR_PROFILE_IDS:
            raise AssertionError("NIfTI pair adapter called for unsupported profile")
        import nibabel as nib

        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        pairs = self._nifti_pairs(parsed.netloc, root_prefix)
        if self.max_cases is not None:
            pairs = pairs[: int(self.max_cases)]
        if self.count_only:
            candidate_count = 0
            for _split, case_id, image_relative, label_relative, _ in pairs:
                image_path = self._download_source_object(
                    parsed.netloc,
                    f"{root_prefix}{image_relative}",
                    image_relative,
                )
                label_path = self._download_source_object(
                    parsed.netloc,
                    f"{root_prefix}{label_relative}",
                    label_relative,
                )
                image_object = nib.load(str(image_path))
                label_object = nib.load(str(label_path))
                if (
                    len(image_object.shape) != 3
                    or image_object.shape != label_object.shape
                ):
                    raise ValueError(
                        f"{self.profile_id}/{case_id}: "
                        "NIfTI image/label geometry mismatch"
                    )
                candidate_count += len(
                    window_bounds(
                        image_object.shape[2], self.window_size, self.stride
                    )
                )
            self.last_candidate_count = candidate_count
            return []
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        labels_by_name = {label["name"]: label for label in self.profile["labels"]}
        values_by_name = {
            name: self._label_source_values(label["source"])
            for name, label in labels_by_name.items()
        }
        allowed_values = {0}
        for values in values_by_name.values():
            allowed_values.update(values)
        annotation_labels = {
            name: {
                "source_values": sorted(values_by_name[name]),
                "color_rgb": label["color_rgb"],
            }
            for name, label in labels_by_name.items()
        }
        candidate_index = 0
        stop = False
        for split, case_id, image_relative, label_relative, _ in pairs:
            image_key = f"{root_prefix}{image_relative}"
            label_key = f"{root_prefix}{label_relative}"
            image_path = self._download_source_object(
                parsed.netloc, image_key, image_relative
            )
            label_path = self._download_source_object(
                parsed.netloc, label_key, label_relative
            )
            image_object = nib.load(str(image_path))
            label_object = nib.load(str(label_path))
            images_native = np.asanyarray(image_object.dataobj)
            labels_native = np.asanyarray(label_object.dataobj)
            if (
                images_native.ndim != 3
                or labels_native.ndim != 3
                or images_native.shape != labels_native.shape
            ):
                raise ValueError(
                    f"{self.profile_id}/{case_id}: NIfTI image/label geometry mismatch"
                )
            observed = {int(value) for value in np.unique(labels_native)}
            if observed - allowed_values:
                raise ValueError(
                    f"{self.profile_id}/{case_id}: unexpected labels "
                    f"{sorted(observed - allowed_values)}"
                )
            images = np.transpose(images_native, (2, 1, 0))
            labels = np.transpose(labels_native, (2, 1, 0))
            for start, end in window_bounds(
                len(images), self.window_size, self.stride
            ):
                if self.num_samples is not None and candidate_index >= int(
                    self.num_samples
                ):
                    stop = True
                    break
                if self.sample_indices and candidate_index > max(
                    self.sample_indices
                ):
                    stop = True
                    break
                selected_index = candidate_index
                candidate_index += 1
                if self.sample_indices and selected_index not in self.sample_indices:
                    continue
                source_frames: list[np.ndarray] = []
                target_frames: list[np.ndarray] = []
                present_labels: set[str] = set()
                source_geometry = {
                    "source_width": int(images.shape[2]),
                    "source_height": int(images.shape[1]),
                    "pad_right": int(images.shape[2] % 2),
                    "pad_bottom": int(images.shape[1] % 2),
                }
                for frame_index in range(start, end):
                    source = self._normalize_volume_frame(
                        images[frame_index], self.profile["modality"]
                    )
                    mask_frame = labels[frame_index]
                    if source_geometry["pad_bottom"] or source_geometry["pad_right"]:
                        source = cv2.copyMakeBorder(
                            source,
                            0,
                            source_geometry["pad_bottom"],
                            0,
                            source_geometry["pad_right"],
                            cv2.BORDER_CONSTANT,
                            value=(0, 0, 0),
                        )
                        mask_frame = cv2.copyMakeBorder(
                            mask_frame,
                            0,
                            source_geometry["pad_bottom"],
                            0,
                            source_geometry["pad_right"],
                            cv2.BORDER_CONSTANT,
                            value=0,
                        )
                    target = source.copy()
                    for name, label in labels_by_name.items():
                        foreground = np.isin(
                            mask_frame, list(values_by_name[name])
                        )
                        if not foreground.any():
                            continue
                        present_labels.add(name)
                        color_bgr = tuple(reversed(label["color_rgb"]))
                        layer = target.copy()
                        layer[foreground] = color_bgr
                        target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                        contours, _ = cv2.findContours(
                            foreground.astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        cv2.drawContours(target, contours, -1, color_bgr, 1)
                    source_frames.append(source)
                    target_frames.append(target)
                output = self._write_rendered_sample(
                    sample_index=selected_index,
                    source_frames=source_frames,
                    target_frames=target_frames,
                    source_sample_id=case_id,
                    split=split,
                    canonical_source_uri=self._canonical_source_uri(
                        image_relative
                    ),
                    source_object_uris=[
                        self._original_source_object_uri(image_relative),
                        self._original_source_object_uri(label_relative),
                    ],
                    candidate_native_id=f"{case_id}:frames={start}-{end - 1}",
                    annotations={
                        "labels": annotation_labels,
                        "present_labels": sorted(present_labels),
                        "window": {
                            "start_frame": start,
                            "end_frame": end - 1,
                            "num_frames": end - start,
                        },
                        "geometry": source_geometry,
                    },
                    fps=defaults.FPS,
                )
                if output is not None:
                    outputs.append(output)
            del images_native, labels_native, images, labels
            gc.collect()
            if stop:
                break
        if self.sample_indices and candidate_index <= max(self.sample_indices):
            raise ValueError(
                f"Requested sample index exceeds the {candidate_index} "
                "available candidates"
            )
        self.last_candidate_count = candidate_index
        return outputs

    @staticmethod
    def _totalseg_mask_names(
        source: str,
        available_names: set[str],
    ) -> list[str]:
        if not isinstance(source, str):
            raise ValueError("TotalSegmentator label source must be a filename pattern")
        patterns = source.split("|")
        selected = sorted(
            name
            for name in available_names
            if any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
        )
        if not selected:
            raise ValueError(f"TotalSegmentator pattern matches no masks: {source}")
        return selected

    def _run_totalseg(self) -> list[Path]:
        if self.profile_id not in TOTALSEG_PROFILE_IDS:
            raise AssertionError("TotalSegmentator adapter called for unsupported profile")
        import nibabel as nib

        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        paginator = self.s3.get_paginator("list_objects_v2")
        relative_keys: set[str] = set()
        for page in paginator.paginate(Bucket=parsed.netloc, Prefix=root_prefix):
            relative_keys.update(
                item["Key"].removeprefix(root_prefix)
                for item in page.get("Contents", [])
                if item["Key"].endswith(".nii.gz")
            )
        case_ids = sorted(
            key.removesuffix("/ct.nii.gz")
            for key in relative_keys
            if key.endswith("/ct.nii.gz")
        )
        if len(case_ids) != 1228:
            raise ValueError(
                f"TotalSegmentator expected 1228 CT cases, found {len(case_ids)}"
            )
        if self.max_cases is not None:
            case_ids = case_ids[: int(self.max_cases)]
        if self.count_only:
            candidate_count = 0
            for case_id in case_ids:
                image_relative = f"{case_id}/ct.nii.gz"
                image_path = self._download_source_object(
                    parsed.netloc,
                    f"{root_prefix}{image_relative}",
                    image_relative,
                )
                image_object = nib.load(str(image_path))
                if len(image_object.shape) != 3:
                    raise ValueError(f"TotalSegmentator/{case_id}: CT is not 3D")
                candidate_count += len(
                    window_bounds(
                        image_object.shape[2], self.window_size, self.stride
                    )
                )
            self.last_candidate_count = candidate_count
            return []
        labels_by_name = {label["name"]: label for label in self.profile["labels"]}
        annotation_labels = {
            name: {
                "source_masks": [],
                "color_rgb": label["color_rgb"],
            }
            for name, label in labels_by_name.items()
        }
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        candidate_index = 0
        stop = False
        for case_id in case_ids:
            available_names = {
                Path(key).name
                for key in relative_keys
                if key.startswith(f"{case_id}/segmentations/")
            }
            if len(available_names) != 117:
                raise ValueError(
                    f"TotalSegmentator/{case_id}: expected 117 masks, "
                    f"found {len(available_names)}"
                )
            masks_by_label = {
                name: self._totalseg_mask_names(label["source"], available_names)
                for name, label in labels_by_name.items()
            }
            case_annotation_labels = {
                name: {
                    **annotation_labels[name],
                    "source_masks": masks_by_label[name],
                }
                for name in labels_by_name
            }
            image_relative = f"{case_id}/ct.nii.gz"
            image_key = f"{root_prefix}{image_relative}"
            image_path = self._download_source_object(
                parsed.netloc, image_key, image_relative
            )
            image_object = nib.load(str(image_path))
            images_native = np.asanyarray(image_object.dataobj)
            if images_native.ndim != 3:
                raise ValueError(f"TotalSegmentator/{case_id}: CT is not 3D")
            images = np.transpose(images_native, (2, 1, 0))
            for start, end in window_bounds(
                len(images), self.window_size, self.stride
            ):
                if self.num_samples is not None and candidate_index >= int(
                    self.num_samples
                ):
                    stop = True
                    break
                if self.sample_indices and candidate_index > max(
                    self.sample_indices
                ):
                    stop = True
                    break
                selected_index = candidate_index
                candidate_index += 1
                if self.sample_indices and selected_index not in self.sample_indices:
                    continue
                group_masks: dict[str, np.ndarray] = {}
                source_object_uris = [
                    self._original_source_object_uri(image_relative)
                ]
                for name, mask_names in masks_by_label.items():
                    combined: np.ndarray | None = None
                    for mask_name in mask_names:
                        mask_relative = (
                            f"{case_id}/segmentations/{mask_name}"
                        )
                        mask_key = f"{root_prefix}{mask_relative}"
                        mask_path = self._download_source_object(
                            parsed.netloc, mask_key, mask_relative
                        )
                        mask_object = nib.load(str(mask_path))
                        if mask_object.shape != image_object.shape:
                            raise ValueError(
                                f"TotalSegmentator/{case_id}/{mask_name}: "
                                "geometry mismatch"
                            )
                        mask_native = np.asanyarray(mask_object.dataobj)
                        mask_window = np.transpose(
                            mask_native[:, :, start:end], (2, 1, 0)
                        ) > 0
                        combined = (
                            mask_window
                            if combined is None
                            else np.logical_or(combined, mask_window)
                        )
                        source_object_uris.append(
                            self._original_source_object_uri(mask_relative)
                        )
                    if combined is None:
                        raise AssertionError("TotalSegmentator empty mask group")
                    group_masks[name] = combined
                source_frames: list[np.ndarray] = []
                target_frames: list[np.ndarray] = []
                present_labels: set[str] = set()
                source_geometry = {
                    "source_width": int(images.shape[2]),
                    "source_height": int(images.shape[1]),
                    "pad_right": int(images.shape[2] % 2),
                    "pad_bottom": int(images.shape[1] % 2),
                }
                for offset, frame_index in enumerate(range(start, end)):
                    source = self._normalize_volume_frame(
                        images[frame_index], "ct"
                    )
                    masks_for_frame = {
                        name: mask[offset] for name, mask in group_masks.items()
                    }
                    if source_geometry["pad_bottom"] or source_geometry["pad_right"]:
                        source = cv2.copyMakeBorder(
                            source,
                            0,
                            source_geometry["pad_bottom"],
                            0,
                            source_geometry["pad_right"],
                            cv2.BORDER_CONSTANT,
                            value=(0, 0, 0),
                        )
                        masks_for_frame = {
                            name: cv2.copyMakeBorder(
                                mask.astype(np.uint8),
                                0,
                                source_geometry["pad_bottom"],
                                0,
                                source_geometry["pad_right"],
                                cv2.BORDER_CONSTANT,
                                value=0,
                            ).astype(bool)
                            for name, mask in masks_for_frame.items()
                        }
                    target = source.copy()
                    for name, label in labels_by_name.items():
                        foreground = masks_for_frame[name]
                        if not foreground.any():
                            continue
                        present_labels.add(name)
                        color_bgr = tuple(reversed(label["color_rgb"]))
                        layer = target.copy()
                        layer[foreground] = color_bgr
                        target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                        contours, _ = cv2.findContours(
                            foreground.astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        cv2.drawContours(target, contours, -1, color_bgr, 1)
                    source_frames.append(source)
                    target_frames.append(target)
                output = self._write_rendered_sample(
                    sample_index=selected_index,
                    source_frames=source_frames,
                    target_frames=target_frames,
                    source_sample_id=case_id,
                    split="all",
                    canonical_source_uri=self._canonical_source_uri(
                        image_relative
                    ),
                    source_object_uris=source_object_uris,
                    candidate_native_id=f"{case_id}:frames={start}-{end - 1}",
                    annotations={
                        "labels": case_annotation_labels,
                        "present_labels": sorted(present_labels),
                        "window": {
                            "start_frame": start,
                            "end_frame": end - 1,
                            "num_frames": end - start,
                        },
                        "geometry": source_geometry,
                    },
                    fps=defaults.FPS,
                )
                if output is not None:
                    outputs.append(output)
                del group_masks
                gc.collect()
            del images_native, images
            gc.collect()
            if stop:
                break
        if self.sample_indices and candidate_index <= max(self.sample_indices):
            raise ValueError(
                f"Requested sample index exceeds the {candidate_index} "
                "available candidates"
            )
        self.last_candidate_count = candidate_index
        return outputs

    def _run_camus(self) -> list[Path]:
        if self.profile_id != CAMUS_PROFILE_ID:
            raise AssertionError("CAMUS adapter called for unsupported profile")
        import nibabel as nib

        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        paginator = self.s3.get_paginator("list_objects_v2")
        relative_keys: set[str] = set()
        for page in paginator.paginate(Bucket=parsed.netloc, Prefix=root_prefix):
            relative_keys.update(
                item["Key"].removeprefix(root_prefix)
                for item in page.get("Contents", [])
                if item["Key"].endswith(".nii.gz")
            )
        image_pattern = re.compile(
            r"^(patient\d{4})/\1_(2CH|4CH)_(ED|ES)\.nii\.gz$"
        )
        pairs: list[tuple[str, str, str, str, str]] = []
        for image_relative in sorted(relative_keys):
            match = image_pattern.fullmatch(image_relative)
            if not match:
                continue
            patient_id, view, phase = match.groups()
            label_relative = image_relative.replace(
                ".nii.gz", "_gt.nii.gz"
            )
            if label_relative not in relative_keys:
                raise ValueError(f"CAMUS missing label for {image_relative}")
            pairs.append(
                (patient_id, view, phase, image_relative, label_relative)
            )
        if len(pairs) != 2000:
            raise ValueError(
                f"CAMUS expected 2000 ED/ES image-label pairs, found {len(pairs)}"
            )
        if self.max_cases is not None:
            pairs = pairs[: int(self.max_cases)]
        if self.count_only:
            self.last_candidate_count = len(pairs)
            return []
        labels_by_name = {label["name"]: label for label in self.profile["labels"]}
        values_by_name = {
            name: self._label_source_values(label["source"])
            for name, label in labels_by_name.items()
        }
        allowed_values = {0}
        for values in values_by_name.values():
            allowed_values.update(values)
        annotation_labels = {
            name: {
                "source_values": sorted(values_by_name[name]),
                "color_rgb": label["color_rgb"],
            }
            for name, label in labels_by_name.items()
        }
        static_contract = self.registries.profile_registry["candidate_contract"][
            "static_image_video"
        ]
        frame_count = int(static_contract["frames"])
        fps = int(static_contract["fps"])
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        candidate_index = 0
        for patient_id, view, phase, image_relative, label_relative in pairs:
            if self.num_samples is not None and candidate_index >= int(
                self.num_samples
            ):
                break
            if self.sample_indices and candidate_index > max(self.sample_indices):
                break
            selected_index = candidate_index
            candidate_index += 1
            if self.sample_indices and selected_index not in self.sample_indices:
                continue
            image_key = f"{root_prefix}{image_relative}"
            label_key = f"{root_prefix}{label_relative}"
            image_path = self._download_source_object(
                parsed.netloc, image_key, image_relative
            )
            label_path = self._download_source_object(
                parsed.netloc, label_key, label_relative
            )
            image_native = np.squeeze(
                np.asanyarray(nib.load(str(image_path)).dataobj)
            )
            label_native = np.squeeze(
                np.asanyarray(nib.load(str(label_path)).dataobj)
            )
            if (
                image_native.ndim != 2
                or label_native.ndim != 2
                or image_native.shape != label_native.shape
            ):
                raise ValueError(
                    f"CAMUS/{patient_id}/{view}/{phase}: "
                    "NIfTI image/label geometry mismatch"
                )
            if not np.array_equal(label_native, np.rint(label_native)):
                raise ValueError(
                    f"CAMUS/{patient_id}/{view}/{phase}: non-integer label values"
                )
            label_frame = label_native.astype(np.uint8).T
            observed = {int(value) for value in np.unique(label_frame)}
            if observed - allowed_values:
                raise ValueError(
                    f"CAMUS/{patient_id}/{view}/{phase}: unexpected labels "
                    f"{sorted(observed - allowed_values)}"
                )
            image_frame = image_native.T
            finite = image_frame[np.isfinite(image_frame)]
            if finite.size == 0:
                raise ValueError(
                    f"CAMUS/{patient_id}/{view}/{phase}: no finite intensity"
                )
            low, high = float(finite.min()), float(finite.max())
            if high <= low:
                gray = np.zeros(image_frame.shape, dtype=np.uint8)
            else:
                gray = (
                    (np.clip(image_frame, low, high) - low)
                    / (high - low)
                    * 255
                ).astype(np.uint8)
            source = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            geometry = {
                "source_width": int(source.shape[1]),
                "source_height": int(source.shape[0]),
                "pad_right": int(source.shape[1] % 2),
                "pad_bottom": int(source.shape[0] % 2),
                "orientation_transform": "transpose_xy",
            }
            if geometry["pad_bottom"] or geometry["pad_right"]:
                source = cv2.copyMakeBorder(
                    source,
                    0,
                    geometry["pad_bottom"],
                    0,
                    geometry["pad_right"],
                    cv2.BORDER_CONSTANT,
                    value=(0, 0, 0),
                )
                label_frame = cv2.copyMakeBorder(
                    label_frame,
                    0,
                    geometry["pad_bottom"],
                    0,
                    geometry["pad_right"],
                    cv2.BORDER_CONSTANT,
                    value=0,
                )
            target = source.copy()
            present_labels: set[str] = set()
            for name, label in labels_by_name.items():
                foreground = np.isin(label_frame, list(values_by_name[name]))
                if not foreground.any():
                    continue
                present_labels.add(name)
                color_bgr = tuple(reversed(label["color_rgb"]))
                layer = target.copy()
                layer[foreground] = color_bgr
                target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                contours, _ = cv2.findContours(
                    foreground.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(target, contours, -1, color_bgr, 1)
            native_id = f"{patient_id}:{view}:{phase}"
            output = self._write_rendered_sample(
                sample_index=selected_index,
                source_frames=[source.copy() for _ in range(frame_count)],
                target_frames=[target.copy() for _ in range(frame_count)],
                source_sample_id=native_id,
                split="all",
                canonical_source_uri=self._canonical_source_uri(image_relative),
                source_object_uris=[
                    self._original_source_object_uri(image_relative),
                    self._original_source_object_uri(label_relative),
                ],
                candidate_native_id=native_id,
                annotations={
                    "labels": annotation_labels,
                    "present_labels": sorted(present_labels),
                    "view": view,
                    "phase": phase,
                    "geometry": geometry,
                },
                fps=fps,
            )
            if output is not None:
                outputs.append(output)
        if self.sample_indices and candidate_index <= max(self.sample_indices):
            raise ValueError(
                f"Requested sample index exceeds the {candidate_index} "
                "available candidates"
            )
        self.last_candidate_count = candidate_index
        return outputs

    @staticmethod
    def _hcc_first_dicom(
        archive_path: Path,
        *,
        stop_before_pixels: bool,
    ):
        import pydicom

        with zipfile.ZipFile(archive_path) as archive:
            names = sorted(
                name
                for name in archive.namelist()
                if name.lower().endswith(".dcm")
            )
            if not names:
                raise ValueError(f"HCC archive contains no DICOM: {archive_path.name}")
            return pydicom.dcmread(
                io.BytesIO(archive.read(names[0])),
                stop_before_pixels=stop_before_pixels,
            )

    @staticmethod
    def _hcc_referenced_series(dataset) -> str | None:
        sequence = getattr(dataset, "ReferencedSeriesSequence", None)
        if not sequence:
            return None
        return str(sequence[0].SeriesInstanceUID)

    @staticmethod
    def _hcc_declared_segments(dataset) -> dict[int, str]:
        declared = {
            int(segment.SegmentNumber): str(segment.SegmentLabel)
            for segment in dataset.SegmentSequence
        }
        if (
            not declared
            or any(number < 1 or not label for number, label in declared.items())
            or len(set(declared.values())) != len(declared)
        ):
            raise ValueError("HCC SEG has invalid or duplicate segment declarations")
        return declared

    @staticmethod
    def _hcc_segment_values(
        declared_segments: dict[int, str],
        labels_by_name: dict[str, dict],
    ) -> dict[str, set[int]]:
        values_by_name: dict[str, set[int]] = {}
        for name, label in labels_by_name.items():
            source = label.get("source")
            if (
                not isinstance(source, dict)
                or set(source) != {"dicom_segment_label"}
                or not isinstance(source["dicom_segment_label"], str)
                or not source["dicom_segment_label"]
            ):
                raise ValueError(
                    f"HCC profile label {name} requires dicom_segment_label"
                )
            expected_label = source["dicom_segment_label"]
            matches = {
                number
                for number, declared_label in declared_segments.items()
                if declared_label == expected_label
            }
            if len(matches) != 1:
                raise ValueError(
                    f"HCC SEG expected exactly one {expected_label!r} segment; "
                    f"found {len(matches)}"
                )
            values_by_name[name] = matches
        return values_by_name

    @staticmethod
    def _hcc_seg_z_positions(dataset) -> list[float]:
        positions = sorted(
            {
                round(
                    float(
                        functional_group.PlanePositionSequence[
                            0
                        ].ImagePositionPatient[2]
                    ),
                    6,
                )
                for functional_group in dataset.PerFrameFunctionalGroupsSequence
            }
        )
        if not positions:
            raise ValueError("HCC SEG has no frame z positions")
        return positions

    @staticmethod
    def _hcc_ct_geometry(archive_path: Path) -> tuple[str, list[float]]:
        import pydicom

        series_ids: set[str] = set()
        z_positions: list[float] = []
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith(".dcm"):
                    continue
                dataset = pydicom.dcmread(
                    io.BytesIO(archive.read(name)),
                    stop_before_pixels=True,
                )
                if getattr(dataset, "Modality", None) != "CT":
                    continue
                series_ids.add(str(dataset.SeriesInstanceUID))
                z_positions.append(
                    round(float(dataset.ImagePositionPatient[2]), 6)
                )
        if len(series_ids) != 1 or not z_positions:
            raise ValueError(
                f"HCC CT archive must contain exactly one CT series: "
                f"{archive_path.name}"
            )
        return next(iter(series_ids)), sorted(z_positions)

    def _hcc_select_image_archive(
        self,
        *,
        bucket: str,
        root_prefix: str,
        image_relatives: list[str],
        referenced_series: str | None,
        seg_z_positions: list[float],
    ) -> tuple[str, Path, str, str]:
        matches: list[tuple[str, Path, str]] = []
        for image_relative in image_relatives:
            image_path = self._download_source_object(
                bucket,
                f"{root_prefix}{image_relative}",
                image_relative,
            )
            series_id, ct_z_positions = self._hcc_ct_geometry(image_path)
            if referenced_series is not None:
                if series_id == referenced_series:
                    return (
                        image_relative,
                        image_path,
                        series_id,
                        "ReferencedSeriesSequence",
                    )
                continue
            if ct_z_positions == seg_z_positions:
                matches.append((image_relative, image_path, series_id))
        if referenced_series is not None:
            raise ValueError("HCC referenced CT series is missing")
        if len(matches) != 1:
            raise ValueError(
                "HCC SEG without a referenced series must have exactly one "
                f"exact-z CT match; found {len(matches)}"
            )
        image_relative, image_path, series_id = matches[0]
        return (
            image_relative,
            image_path,
            series_id,
            "exact_z_geometry_fallback",
        )

    def _hcc_case_archives(
        self,
        bucket: str,
        root_prefix: str,
    ) -> list[tuple[str, list[str], str]]:
        paginator = self.s3.get_paginator("list_objects_v2")
        relative_keys: list[str] = []
        for page in paginator.paginate(Bucket=bucket, Prefix=root_prefix):
            relative_keys.extend(
                item["Key"].removeprefix(root_prefix)
                for item in page.get("Contents", [])
                if item["Key"].lower().endswith(".zip")
            )
        image_archives: dict[str, list[str]] = {}
        label_archives: dict[str, list[str]] = {}
        for relative in relative_keys:
            match = re.fullmatch(r"(images|labels)/(HCC_\d{3})/[^/]+\.zip", relative)
            if not match:
                raise ValueError(f"HCC unexpected ZIP layout: {relative}")
            kind, case_id = match.groups()
            destination = (
                image_archives if kind == "images" else label_archives
            )
            destination.setdefault(case_id, []).append(relative)
        if (
            len(image_archives) != 105
            or len(label_archives) != 105
            or set(image_archives) != set(label_archives)
        ):
            raise ValueError(
                "HCC expected matching image/label archives for 105 cases"
            )
        cases: list[tuple[str, list[str], str]] = []
        for case_id in sorted(
            label_archives, key=lambda value: int(value.split("_")[1])
        ):
            labels = sorted(label_archives[case_id])
            images = sorted(image_archives[case_id])
            if len(labels) != 1 or not images:
                raise ValueError(
                    f"HCC/{case_id}: expected one SEG and at least one image archive"
                )
            cases.append((case_id, images, labels[0]))
        return cases

    def _hcc_segmentation(
        self,
        archive_path: Path,
    ) -> tuple[
        str | None,
        dict[str, dict[int, np.ndarray]],
        dict[float, dict[int, np.ndarray]],
        int,
        dict[int, str],
    ]:
        dataset = self._hcc_first_dicom(
            archive_path, stop_before_pixels=False
        )
        if getattr(dataset, "Modality", None) != "SEG":
            raise ValueError(f"HCC label archive is not DICOM SEG: {archive_path.name}")
        referenced_series = self._hcc_referenced_series(dataset)
        declared_segments = self._hcc_declared_segments(dataset)
        masks = dataset.pixel_array
        if len(masks) != len(dataset.PerFrameFunctionalGroupsSequence):
            raise ValueError("HCC SEG pixel/frame metadata count mismatch")
        by_sop: dict[str, dict[int, np.ndarray]] = {}
        by_z: dict[float, dict[int, np.ndarray]] = {}
        frames_without_source_reference = 0
        for index, functional_group in enumerate(
            dataset.PerFrameFunctionalGroupsSequence
        ):
            segment_id = int(
                functional_group.SegmentIdentificationSequence[
                    0
                ].ReferencedSegmentNumber
            )
            z_position = round(
                float(
                    functional_group.PlanePositionSequence[
                        0
                    ].ImagePositionPatient[2]
                ),
                6,
            )
            mask = masks[index].astype(bool)
            by_z.setdefault(z_position, {})[segment_id] = mask
            source_uids: list[str] = []
            try:
                source_images = (
                    functional_group.DerivationImageSequence[
                        0
                    ].SourceImageSequence
                )
                source_uids = [
                    str(source_image.ReferencedSOPInstanceUID)
                    for source_image in source_images
                ]
            except (AttributeError, IndexError):
                source_uids = []
            if not source_uids:
                frames_without_source_reference += 1
            for source_uid in source_uids:
                by_sop.setdefault(source_uid, {})[segment_id] = mask
        return (
            referenced_series,
            by_sop,
            by_z,
            frames_without_source_reference,
            declared_segments,
        )

    @staticmethod
    def _hcc_ct_slices(archive_path: Path, referenced_series: str) -> list[dict]:
        import pydicom

        slices: list[dict] = []
        with zipfile.ZipFile(archive_path) as archive:
            names = sorted(
                name
                for name in archive.namelist()
                if name.lower().endswith(".dcm")
            )
            for name in names:
                dataset = pydicom.dcmread(io.BytesIO(archive.read(name)))
                if (
                    getattr(dataset, "Modality", None) != "CT"
                    or str(dataset.SeriesInstanceUID) != referenced_series
                ):
                    continue
                pixels = dataset.pixel_array.astype(np.float32)
                slope = float(getattr(dataset, "RescaleSlope", 1.0))
                intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
                hu = pixels * slope + intercept
                gray = (
                    (np.clip(hu, -160.0, 240.0) + 160.0) / 400.0 * 255
                ).astype(np.uint8)
                slices.append(
                    {
                        "image": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                        "z": round(
                            float(dataset.ImagePositionPatient[2]), 6
                        ),
                        "sop_uid": str(dataset.SOPInstanceUID),
                    }
                )
        slices.sort(key=lambda item: (item["z"], item["sop_uid"]))
        if not slices:
            raise ValueError(f"HCC CT archive has no referenced slices: {archive_path.name}")
        if len({item["sop_uid"] for item in slices}) != len(slices):
            raise ValueError(f"HCC CT archive has duplicate SOPInstanceUID: {archive_path.name}")
        return slices

    @staticmethod
    def _hcc_ct_slice_count(
        archive_path: Path,
        referenced_series: str,
    ) -> int:
        import pydicom

        count = 0
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                if not name.lower().endswith(".dcm"):
                    continue
                dataset = pydicom.dcmread(
                    io.BytesIO(archive.read(name)),
                    stop_before_pixels=True,
                )
                if (
                    getattr(dataset, "Modality", None) == "CT"
                    and str(dataset.SeriesInstanceUID) == referenced_series
                ):
                    count += 1
        if count == 0:
            raise ValueError(
                f"HCC CT archive has no referenced slices: {archive_path.name}"
            )
        return count

    def _run_hcc(self) -> list[Path]:
        if self.profile_id not in HCC_PROFILE_IDS:
            raise AssertionError("HCC adapter called for unsupported profile")

        parsed = urlparse(self._runtime_source_uri())
        root = parsed.path.strip("/")
        root_prefix = f"{root}/" if root else ""
        cases = self._hcc_case_archives(parsed.netloc, root_prefix)
        if self.max_cases is not None:
            cases = cases[: int(self.max_cases)]
        labels_by_name = {
            label["name"]: label for label in self.profile["labels"]
        }
        if self.count_only:
            candidate_count = 0
            for case_id, image_relatives, label_relative in cases:
                label_path = self._download_source_object(
                    parsed.netloc,
                    f"{root_prefix}{label_relative}",
                    label_relative,
                )
                label_header = self._hcc_first_dicom(
                    label_path, stop_before_pixels=True
                )
                if getattr(label_header, "Modality", None) != "SEG":
                    raise ValueError(f"HCC/{case_id}: invalid SEG archive")
                self._hcc_segment_values(
                    self._hcc_declared_segments(label_header),
                    labels_by_name,
                )
                referenced_series = self._hcc_referenced_series(label_header)
                (
                    _,
                    selected_image_path,
                    referenced_series,
                    _,
                ) = self._hcc_select_image_archive(
                    bucket=parsed.netloc,
                    root_prefix=root_prefix,
                    image_relatives=image_relatives,
                    referenced_series=referenced_series,
                    seg_z_positions=self._hcc_seg_z_positions(label_header),
                )
                slice_count = self._hcc_ct_slice_count(
                    selected_image_path, referenced_series
                )
                candidate_count += len(
                    window_bounds(
                        slice_count, self.window_size, self.stride
                    )
                )
            self.last_candidate_count = candidate_count
            return []
        outputs: list[Path] = []
        self.output_root.mkdir(parents=True, exist_ok=True)
        candidate_index = 0
        stop = False
        for case_id, image_relatives, label_relative in cases:
            label_key = f"{root_prefix}{label_relative}"
            label_path = self._download_source_object(
                parsed.netloc, label_key, label_relative
            )
            (
                referenced_series,
                masks_by_sop,
                masks_by_z,
                frames_without_source_reference,
                declared_segments,
            ) = self._hcc_segmentation(label_path)
            values_by_name = self._hcc_segment_values(
                declared_segments,
                labels_by_name,
            )
            annotation_labels = {
                name: {
                    "source_segment_label": label["source"][
                        "dicom_segment_label"
                    ],
                    "source_values": sorted(values_by_name[name]),
                    "color_rgb": label["color_rgb"],
                }
                for name, label in labels_by_name.items()
            }
            (
                selected_image_relative,
                selected_image_path,
                referenced_series,
                series_match_mode,
            ) = self._hcc_select_image_archive(
                bucket=parsed.netloc,
                root_prefix=root_prefix,
                image_relatives=image_relatives,
                referenced_series=referenced_series,
                seg_z_positions=sorted(masks_by_z),
            )
            slices = self._hcc_ct_slices(
                selected_image_path, referenced_series
            )
            matched_slice_count = 0
            slice_masks: list[dict[int, np.ndarray]] = []
            for item in slices:
                masks_for_slice = masks_by_sop.get(item["sop_uid"])
                if masks_for_slice is None:
                    masks_for_slice = masks_by_z.get(item["z"], {})
                if masks_for_slice:
                    matched_slice_count += 1
                slice_masks.append(masks_for_slice)
            unmatched_seg_positions = len(
                set(masks_by_z)
                - {item["z"] for item in slices}
            )
            for start, end in window_bounds(
                len(slices), self.window_size, self.stride
            ):
                if self.num_samples is not None and candidate_index >= int(
                    self.num_samples
                ):
                    stop = True
                    break
                if self.sample_indices and candidate_index > max(
                    self.sample_indices
                ):
                    stop = True
                    break
                selected_index = candidate_index
                candidate_index += 1
                if self.sample_indices and selected_index not in self.sample_indices:
                    continue
                source_frames: list[np.ndarray] = []
                target_frames: list[np.ndarray] = []
                present_labels: set[str] = set()
                for frame_index in range(start, end):
                    source = slices[frame_index]["image"]
                    target = source.copy()
                    masks_for_slice = slice_masks[frame_index]
                    for name, label in labels_by_name.items():
                        foreground = np.zeros(source.shape[:2], dtype=bool)
                        for source_value in values_by_name[name]:
                            mask = masks_for_slice.get(source_value)
                            if mask is not None:
                                if mask.shape != source.shape[:2]:
                                    raise ValueError(
                                        f"HCC/{case_id}: SEG/CT geometry mismatch"
                                    )
                                foreground |= mask
                        if not foreground.any():
                            continue
                        present_labels.add(name)
                        color_bgr = tuple(reversed(label["color_rgb"]))
                        layer = target.copy()
                        layer[foreground] = color_bgr
                        target = cv2.addWeighted(layer, 0.5, target, 0.5, 0)
                        contours, _ = cv2.findContours(
                            foreground.astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        cv2.drawContours(target, contours, -1, color_bgr, 1)
                    source_frames.append(source)
                    target_frames.append(target)
                image_key = f"{root_prefix}{selected_image_relative}"
                output = self._write_rendered_sample(
                    sample_index=selected_index,
                    source_frames=source_frames,
                    target_frames=target_frames,
                    source_sample_id=case_id,
                    split="all",
                    canonical_source_uri=self._canonical_source_uri(
                        selected_image_relative
                    ),
                    source_object_uris=[
                        self._original_source_object_uri(
                            selected_image_relative
                        ),
                        self._original_source_object_uri(label_relative),
                    ],
                    candidate_native_id=(
                        f"{case_id}:{Path(selected_image_relative).stem}:"
                        f"frames={start}-{end - 1}"
                    ),
                    annotations={
                        "labels": annotation_labels,
                        "present_labels": sorted(present_labels),
                        "window": {
                            "start_frame": start,
                            "end_frame": end - 1,
                            "num_frames": end - start,
                        },
                        "alignment": {
                            "ct_slice_count": len(slices),
                            "matched_ct_slice_count": matched_slice_count,
                            "seg_positions_without_ct": unmatched_seg_positions,
                            "seg_frames_without_source_reference": (
                                frames_without_source_reference
                            ),
                            "series_match_mode": series_match_mode,
                            "method": "ReferencedSOPInstanceUID_then_exact_z",
                        },
                    },
                    fps=defaults.FPS,
                )
                if output is not None:
                    outputs.append(output)
            del slices, slice_masks, masks_by_sop, masks_by_z
            gc.collect()
            if stop:
                break
        if self.sample_indices and candidate_index <= max(self.sample_indices):
            raise ValueError(
                f"Requested sample index exceeds the {candidate_index} "
                "available candidates"
            )
        self.last_candidate_count = candidate_index
        return outputs

    def _run_lits(self) -> list[Path]:
        outputs: list[Path] = []
        sample_index = 0
        self.output_root.mkdir(parents=True, exist_ok=True)
        if self.count_only:
            for filename in self.cases():
                image_path, label_path = self.download_case(filename)
                import nibabel as nib

                image_object = nib.load(str(image_path))
                label_object = nib.load(str(label_path))
                if (
                    len(image_object.shape) != 3
                    or image_object.shape != label_object.shape
                ):
                    raise ValueError(
                        f"LiTS/{filename}: NIfTI image/label geometry mismatch"
                    )
                sample_index += len(
                    window_bounds(
                        image_object.shape[2], self.window_size, self.stride
                    )
                )
            self.last_candidate_count = sample_index
            return []
        for filename in self.cases():
            image_path, label_path = self.download_case(filename)
            images, labels = load_volume(image_path), load_volume(label_path)
            case_id = filename.removesuffix(".nii.gz")
            for start, end in window_bounds(len(images), self.window_size, self.stride):
                if self.num_samples is not None and sample_index >= int(self.num_samples):
                    self.last_candidate_count = sample_index
                    return outputs
                if self.sample_indices and sample_index > max(self.sample_indices):
                    self.last_candidate_count = sample_index
                    return outputs
                candidate_index = sample_index
                sample_index += 1
                if self.sample_indices and candidate_index not in self.sample_indices:
                    continue
                source_frames, target_frames = zip(*(render_slice(images[z], labels[z]) for z in range(start, end)))
                present_labels = []
                if np.any(labels[start:end] == 1):
                    present_labels.append("liver")
                if np.any(labels[start:end] == 2):
                    present_labels.append("tumor")
                output = self._write_rendered_sample(
                    sample_index=candidate_index,
                    source_frames=list(source_frames),
                    target_frames=list(target_frames),
                    source_sample_id=case_id,
                    split="train",
                    canonical_source_uri=self._canonical_source_uri(
                        f"Task03_Liver/imagesTr/{filename}"
                    ),
                    source_object_uris=[
                        self._original_source_object_uri(
                            f"Task03_Liver/imagesTr/{filename}"
                        ),
                        self._original_source_object_uri(
                            f"Task03_Liver/labelsTr/{filename}"
                        ),
                    ],
                    candidate_native_id=f"{case_id}:frames={start}-{end - 1}",
                    annotations={
                        "labels": {
                            "liver": {"color_rgb": [0, 200, 0]},
                            "tumor": {"color_rgb": [255, 0, 0]},
                        },
                        "present_labels": present_labels,
                        "has_tumor": "tumor" in present_labels,
                        "window": {
                            "start_frame": start,
                            "end_frame": end - 1,
                            "num_frames": end - start,
                        },
                    },
                    fps=defaults.FPS,
                )
                if output is not None:
                    outputs.append(output)
            del images, labels
            gc.collect()
        if self.sample_indices and sample_index <= max(self.sample_indices):
            raise ValueError(
                f"Requested sample index exceeds the {sample_index} available candidates"
            )
        self.last_candidate_count = sample_index
        return outputs

    def run(self) -> list[Path]:
        if self.profile_id == CVC300_PROFILE_ID:
            return self._run_cvc300()
        if self.profile_id in {HELA_PROFILE_ID, U373_PROFILE_ID}:
            return self._run_ctc_sparse()
        if self.profile_id in PNG_STACK_PROFILE_IDS:
            return self._run_png_stack()
        if self.profile_id in NPY_STACK_PROFILE_IDS:
            return self._run_npy_stack()
        if self.profile_id in NIFTI_PAIR_PROFILE_IDS:
            return self._run_nifti_pairs()
        if self.profile_id in TOTALSEG_PROFILE_IDS:
            return self._run_totalseg()
        if self.profile_id == CAMUS_PROFILE_ID:
            return self._run_camus()
        if self.profile_id in HCC_PROFILE_IDS:
            return self._run_hcc()
        if self.profile_id == LITS_PROFILE_ID:
            return self._run_lits()
        raise AssertionError(f"Implemented profile has no run dispatch: {self.profile_id}")
