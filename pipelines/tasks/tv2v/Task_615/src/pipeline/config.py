"""Frozen Task 615 identity, source, selection, and encoding configuration."""

from __future__ import annotations

from dataclasses import dataclass

TASK_ID = "Task_615"
TASK_NAME = "video_gamma_transfer_mismatch_correction"
TASK_ROOT_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "0.3.0"

DATASET_NAME = "OpenVid-1M stock subset"
DATASET_REPOSITORY = "nkp37/OpenVid-1M"
DATASET_REVISION = "d8a63bd22989c80b5734ec2bb989f4e1b61a5807"
DATASET_CARD_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPOSITORY}/tree/{DATASET_REVISION}"
)
CSV_RELATIVE_PATH = "data/train/OpenVid-1M.csv"
CSV_BYTES = 856_907_992
CSV_SHA256 = "b7d3176c32fac18989c05a428fc5e466ee5cb511d4afd916b06fd995930f7c6e"

ARCHIVES = {
    "OpenVid_part1.zip": {
        "bytes": 41_413_097_792,
        "sha256": "216ebbfa5f8d234af4c58cf809c1c1d33825a6ac3be27df00947ac3884b25a17",
        "mp4_count": 12_844,
    },
    "OpenVid_part2.zip": {
        "bytes": 43_336_945_504,
        "sha256": "9a2435b5ded79b07f6a5853f1328132cfda017763cb4dc096128158c5f5a07e6",
        "mp4_count": 12_844,
    },
}
SOURCE_OBJECTS = {
    CSV_RELATIVE_PATH: {"bytes": CSV_BYTES, "sha256": CSV_SHA256},
    **ARCHIVES,
}
SOURCE_OBJECT_KEYS = tuple(SOURCE_OBJECTS)

# The immutable OpenVid source objects were staged before the Task 615 behavior
# redefinition. Raw datasets may serve multiple final tasks, so the new task
# keeps the exact version-bound source namespace rather than duplicating 85+ GB.
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_615_video_luma_range_mismatch_correction_data-pipeline/"
)
VALIDATION_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/"
FINAL_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}/"
OWNER_GITHUB = "human-reviewer"
AWS_REGION = "us-east-2"

PROMPTS = {
    "encoded_as_linear": (
        "Correct the video's gamma/transfer-function mismatch that makes "
        "midtones and shadows unnaturally dark. Restore natural tones and colors "
        "while preserving all scene content, motion, timing, framing, resolution, "
        "and audio state."
    ),
    "double_encoded": (
        "Correct the video's gamma/transfer-function mismatch that makes "
        "midtones unnaturally bright and washed out. Restore natural tones and "
        "colors while preserving all scene content, motion, timing, framing, "
        "resolution, and audio state."
    ),
}

VARIANTS = tuple(PROMPTS)
SOURCE_COLLECTIONS = ("mixkit", "pexels", "pixabay")
CENSUS_SCHEMA = "task-615-gamma-candidate-census/2"
SELECTION_RULE = "openvid-stock-aesthetic6-temporal099-sha256-gamma18-backfill-v2"
MINIMUM_INPUT_TARGET_RGB_MAE = 18.0

# Filled from the complete merged-v0.2.0 primary diagnostic and exact reserve
# diagnostic. Each pair maps one unchanged output/sample ordinal to a distinct
# source rank from the frozen reserve interval. The source assignment changes;
# the sample ID, split, and transform variant do not.
PRIMARY_SOURCE_REPLACEMENTS: tuple[tuple[int, int], ...] = (
    (6, 6000),
    (348, 6001),
    (424, 6002),
    (724, 6003),
    (976, 6004),
    (1290, 6005),
    (1716, 6006),
    (1976, 6007),
    (2272, 6008),
    (2359, 6009),
    (2614, 6010),
    (2928, 6011),
    (3896, 6012),
    (4065, 6013),
    (4216, 6014),
    (4252, 6015),
    (4368, 6016),
    (4408, 6017),
    (4792, 6018),
    (4822, 6019),
)
GATE_B_ORDINALS = (724, 1976, 2272, 2644, 2359, 1609, 1313, 4257)


def prompt_for_variant(variant: str) -> str:
    try:
        return PROMPTS[variant]
    except KeyError as exc:
        raise ValueError(f"unknown gamma mismatch variant: {variant}") from exc


@dataclass(frozen=True)
class PipelineConfig:
    width: int = 512
    height: int = 512
    fps: int = 24
    frame_count: int = 64
    duration_seconds: float = 64 / 24
    minimum_aesthetic_score: float = 6.0
    minimum_temporal_consistency: float = 0.99
    expected_archive_members: int = 25_688
    expected_eligible_candidates: int = 6_787
    primary_count: int = 6_000
    reserve_count: int = 787
    train_count: int = 4_800
    validation_count: int = 600
    test_count: int = 600
    gate_b_count: int = 8
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_crf: int = 18
    video_preset: str = "medium"
    video_threads: int = 1

    def validate(self) -> None:
        if (TASK_ID, TASK_NAME) != (
            "Task_615",
            "video_gamma_transfer_mismatch_correction",
        ):
            raise ValueError("Task 615 identity changed")
        if self.width != self.height or self.width % 2:
            raise ValueError("Task 615 geometry must be square and even")
        if self.frame_count != 64 or self.fps != 24:
            raise ValueError("Task 615 temporal contract changed")
        if abs(self.duration_seconds - self.frame_count / self.fps) > 1e-12:
            raise ValueError("duration must equal frame_count / fps")
        if (
            self.primary_count
            != self.train_count + self.validation_count + self.test_count
        ):
            raise ValueError("primary split counts do not sum")
        if self.expected_eligible_candidates != self.primary_count + self.reserve_count:
            raise ValueError("primary plus reserve does not match eligible census")
        replacement_slots = [slot for slot, _ in PRIMARY_SOURCE_REPLACEMENTS]
        replacement_ranks = [rank for _, rank in PRIMARY_SOURCE_REPLACEMENTS]
        if (
            replacement_slots != sorted(replacement_slots)
            or len(set(replacement_slots)) != len(replacement_slots)
            or len(set(replacement_ranks)) != len(replacement_ranks)
            or any(not 0 <= slot < self.primary_count for slot in replacement_slots)
            or any(
                not self.primary_count <= rank < self.expected_eligible_candidates
                for rank in replacement_ranks
            )
        ):
            raise ValueError("Task 615 primary source replacement map is invalid")
        if self.primary_count <= 3_000 or self.gate_b_count not in range(6, 9):
            raise ValueError("Task 615 workflow sample-count contract changed")
        if (
            len(GATE_B_ORDINALS) != self.gate_b_count
            or len(set(GATE_B_ORDINALS)) != self.gate_b_count
            or not all(0 <= value < self.primary_count for value in GATE_B_ORDINALS)
        ):
            raise ValueError("Task 615 Gate B selection changed or is invalid")
        if (self.video_codec, self.video_pixel_format, self.video_crf) != (
            "libx264",
            "yuv420p",
            18,
        ):
            raise ValueError("Task 615 encoding contract changed")

    @property
    def sample_prefix(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}"

    def sample_id(self, ordinal: int) -> str:
        if not isinstance(ordinal, int) or not 0 <= ordinal < self.primary_count:
            raise ValueError("primary ordinal is out of range")
        return f"{self.sample_prefix}_{ordinal:09d}"

    def primary_source_ranks(self) -> tuple[int, ...]:
        ranks = list(range(self.primary_count))
        for sample_ordinal, source_rank in PRIMARY_SOURCE_REPLACEMENTS:
            ranks[sample_ordinal] = source_rank
        return tuple(ranks)

    def split_for(self, ordinal: int) -> str:
        if not 0 <= ordinal < self.primary_count:
            raise ValueError("primary ordinal is out of range")
        if ordinal < self.train_count:
            return "train"
        if ordinal < self.train_count + self.validation_count:
            return "validation"
        return "test"

    @staticmethod
    def variant_for(ordinal: int) -> str:
        if ordinal < 0:
            raise ValueError("ordinal must be non-negative")
        return VARIANTS[ordinal % len(VARIANTS)]


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
