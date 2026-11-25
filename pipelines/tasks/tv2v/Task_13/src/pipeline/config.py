from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_13"
TASK_NAME = "novel_view_generation"
DATASET_NAME_ABO = "Amazon Berkeley Objects spins"
DATASET_NAME_GSO = "Google Scanned Objects"
PIPELINE_VERSION = "1.1.0"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_13_novel_view_generation"
VALIDATION_S3_URI = "s3://__OMNI_TV2V_BUCKET__/validation/Task_13_novel_view_generation"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_13_novel_view_generation"
LOCAL_OUTPUT_ROOT = Path("/tmp/task13-output")
PROMPT = (
    "Generate a smooth 360-degree turntable video of the same object. Preserve its identity, "
    "geometry, color, texture, camera elevation, and camera distance across every viewpoint."
)
APPROVED_GSO_CAMERA_RADIUS = 4.0
APPROVED_GSO_CAMERA_Z = 2.4


@dataclass(frozen=True)
class PipelineConfig:
    fps: int = 10
    resolution: int = 640
    repeat: int = 3
    target_frames: int = 36
    abo_source_frames: int = 72
    abo_arc_half_indices: int = 1
    abo_short_edge_min: int = 96
    abo_aspect_max: float = 5.0
    gso_arc_half_degrees: float = 6.0
    gso_target_start_degrees: float = 45.0
    gso_target_step_degrees: float = 10.0
    gso_blender_version: str = "4.3.2"
    gso_cycles_samples: int = 16
    gso_normalized_extent: float = 2.0
    gso_camera_radius: float = APPROVED_GSO_CAMERA_RADIUS
    gso_camera_z: float = APPROVED_GSO_CAMERA_Z
    gso_camera_lens_mm: float = 50.0
    gso_camera_sensor_width_mm: float = 36.0
    gso_clip_start: float = 0.01
    gso_clip_end: float = 100.0
    gso_frame_margin: float = 0.05

    def validate_n_views(self, n_views: int) -> None:
        if n_views not in (2, 3, 4, 5):
            raise ValueError("n_views must be one of 2, 3, 4, 5")

    def validate_gso_camera_contract(self) -> None:
        observed = (self.gso_camera_radius, self.gso_camera_z)
        approved = (APPROVED_GSO_CAMERA_RADIUS, APPROVED_GSO_CAMERA_Z)
        if observed != approved:
            raise ValueError(
                "gso_camera_contract_mismatch:"
                f"required_radius={approved[0]}:required_z={approved[1]}"
            )
