"""Deterministic access to the retained MOVi-A TFDS package."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import EXPECTED_SPLIT_COUNTS, FRAME_COUNT, HEIGHT, WIDTH


@dataclass(frozen=True)
class SourceExample:
    split: str
    dataset_index: int
    video_name: str
    visibility: np.ndarray
    segmentations: np.ndarray
    video: np.ndarray | None = None
    image_positions: np.ndarray | None = None
    collision_frames: np.ndarray | None = None
    collision_instances: np.ndarray | None = None


def decode_video_name(value: object) -> str:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    name = str(value)
    if not name:
        raise ValueError("empty metadata.video_name")
    return name


class MoviAReader:
    def __init__(self, dataset_root: Path):
        import tensorflow_datasets as tfds

        self.tfds = tfds
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.builder = tfds.builder_from_directory(str(self.dataset_root))
        observed = {
            split: int(self.builder.info.splits[split].num_examples)
            for split in EXPECTED_SPLIT_COUNTS
        }
        if observed != EXPECTED_SPLIT_COUNTS:
            raise ValueError(
                f"MOVi-A split counts differ from contract: "
                f"expected={EXPECTED_SPLIT_COUNTS}, observed={observed}"
            )
        shape = tuple(self.builder.info.features["video"].shape)
        if shape != (FRAME_COUNT, HEIGHT, WIDTH, 3):
            raise ValueError(f"MOVi-A video shape differs from contract: {shape}")

    def iter_examples(self, split: str, include_video: bool) -> Iterator[SourceExample]:
        if split not in EXPECTED_SPLIT_COUNTS:
            raise ValueError(f"unsupported split: {split}")
        dataset = self.builder.as_dataset(split=split, shuffle_files=False)

        def select(example):
            selected = {
                "video_name": example["metadata"]["video_name"],
                "visibility": example["instances"]["visibility"],
                "image_positions": example["instances"]["image_positions"],
                "segmentations": example["segmentations"],
                "collision_frames": example["events"]["collisions"]["frame"],
                "collision_instances": example["events"]["collisions"]["instances"],
            }
            if include_video:
                selected["video"] = example["video"]
            return selected

        dataset = dataset.map(select, num_parallel_calls=1)
        for dataset_index, example in enumerate(self.tfds.as_numpy(dataset)):
            segmentations = np.asarray(example["segmentations"])
            if segmentations.ndim == 4 and segmentations.shape[-1] == 1:
                segmentations = segmentations[..., 0]
            yield SourceExample(
                split=split,
                dataset_index=dataset_index,
                video_name=decode_video_name(example["video_name"]),
                visibility=np.asarray(example["visibility"]),
                segmentations=segmentations,
                video=np.asarray(example["video"]) if include_video else None,
                image_positions=np.asarray(example["image_positions"]),
                collision_frames=np.asarray(example["collision_frames"]),
                collision_instances=np.asarray(example["collision_instances"]),
            )
