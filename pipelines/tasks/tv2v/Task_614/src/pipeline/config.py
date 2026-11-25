"""Frozen Task 614 identity, rendering, selection, and storage constants."""

from __future__ import annotations

from dataclasses import dataclass


TASK_ID = "Task_614"
TASK_NAME = "human_motion_to_ground_reaction_force_visualization"
TASK_ROOT_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "0.3.1"
DATASET_NAME = "AddBiomechanics Core Dataset 1.0"
DATASET_VERSION = "1.0"
DATASET_ARCHIVE_URL = "http://archive.simtk.org/addbiomechanics/addbiomechanics.zip"
DATASET_ARCHIVE_ETAG = '"613ecc9321-631d01550d044"'
DATASET_ARCHIVE_BYTES = 417_665_422_113
NO_ARM_MEMBER_COUNT = 674
NO_ARM_NONEMPTY_MEMBER_COUNT = 630
NO_ARM_UNCOMPRESSED_BYTES = 305_344_475_579
NO_ARM_COMPRESSED_BYTES = 222_665_656_435
NO_ARM_MANIFEST_SHA256 = "3392560d3682f3fd2ace07dfbdd0d8e9819dc8761fa9e4401dfdec7b04c20c11"
RAW_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ROOT_NAME}/"
VALIDATION_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/"
FINAL_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}/"

PROMPT = (
    "Preserve the subject's kinematics, frame order, camera, and timing. For each "
    "frame, visualize the measured ground-reaction force at the left and right foot "
    "centers of pressure. Use orange for the right foot and blue for the left foot; "
    "arrow direction represents the 3D force direction and arrow length represents "
    "force magnitude normalized by body weight. Show the current magnitude in BW and "
    "draw no arrow when a foot is not in contact. Return a frame-aligned 512x512 "
    "H.264/yuv420p video at 30 fps with exactly 60 frames."
)

JOINT_NAMES = (
    "ground_pelvis",
    "hip_r",
    "walker_knee_r",
    "ankle_r",
    "subtalar_r",
    "mtp_r",
    "hip_l",
    "walker_knee_l",
    "ankle_l",
    "subtalar_l",
    "mtp_l",
    "back",
)
CONTACT_BODIES = ("calcn_r", "calcn_l")
GATE_B_REQUIRED_SOURCE_RELPATHS = (
    "train/No_Arm/Hamner2013_Formatted_No_Arm/subject08/subject08.b3d",
    "train/No_Arm/Hamner2013_Formatted_No_Arm/subject11/subject11.b3d",
    "test/No_Arm/Uhlrich2023_Formatted_No_Arm/subject2/subject2.b3d",
)
GATE_B_REGRESSION_WINDOWS = (
    ("train/No_Arm/Moore2015_Formatted_No_Arm/subject13/subject13.b3d", 64, 0),
    ("train/No_Arm/Moore2015_Formatted_No_Arm/subject13/subject13.b3d", 79, 1005),
    ("train/No_Arm/Santos2017_Formatted_No_Arm/subject30/subject30.b3d", 9, 0),
    ("train/No_Arm/Santos2017_Formatted_No_Arm/subject30/subject30.b3d", 11, 0),
    ("train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d", 26, 1205),
    ("train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d", 26, 1446),
)
GATE_B_REGRESSION_FULL_ORDINALS = (1376, 1507, 1691, 1709, 2694, 2695)
GATE_B_DIVERSITY_WINDOWS = (
    ("train/No_Arm/Camargo2021_Formatted_No_Arm/AB07_split5/AB07_split5.b3d", 113, 802),
    ("test/No_Arm/Uhlrich2023_Formatted_No_Arm/subject7/subject7.b3d", 18, 402),
)
GATE_B_DIVERSITY_FULL_ORDINALS = (433, 3599)
SKELETON_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (0, 6), (6, 7), (7, 8), (8, 9), (9, 10), (0, 11),
)


@dataclass(frozen=True)
class PipelineConfig:
    width: int = 512
    height: int = 512
    fps: int = 30
    frame_count: int = 60
    duration_seconds: float = 2.0
    force_scale_metres_per_bw: float = 0.35
    force_display_cap_bw: float = 4.0
    contact_threshold_bw: float = 0.02
    gravity_m_s2: float = 9.81
    full_target_count: int = 3600
    gate_b_count: int = 8
    projection_azimuth_degrees: float = 35.0
    projection_vertical_scale: float = 155.0

    def validate(self) -> None:
        if self.width != self.height or self.width % 2:
            raise ValueError("Task 614 output must be square even geometry")
        if self.frame_count != round(self.duration_seconds * self.fps):
            raise ValueError("frame count must equal duration times FPS")
        if self.full_target_count < 3000 or self.gate_b_count != 8:
            raise ValueError("Task 614 scale contract changed")


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
