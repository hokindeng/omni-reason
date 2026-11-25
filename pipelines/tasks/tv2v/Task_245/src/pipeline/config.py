"""Frozen Task 245 task, The Well source, partition, and rendering configuration."""

from __future__ import annotations


TASK = {
    "id": "Task_245",
    "name": "fluid_vorticity_field_visualization",
    "modality": "v2v",
}
DATASET_NAME = "The Well turbulence_gravity_cooling"
DATASET_SLUG = "turbulence_gravity_cooling"
SOURCE_REPOSITORY = "polymathic-ai/turbulence_gravity_cooling"
SOURCE_REVISION = "0ba58e6bc59ab2a98ad36a62b69e6649d24789fa"
SOURCE_LICENSE = "CC-BY-4.0"
SOURCE_FILE_NAME = "turbulence_gravity_cooling_rho0_0.445_Z_0.1_T0_10.hdf5"
SOURCE_CONFIGURATION = "rho0=0.445,Z=0.1,T0=10"
PIPELINE_NAME = "task245-the-well-vorticity-field"
PIPELINE_VERSION = "0.2.0"

S3_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_245_fluid_vorticity_field_visualization_data-pipeline/"
    "runs/2026-08-18-the-well-v1-4f66e67b/raw"
)

# Pinned Hugging Face LFS identities at SOURCE_REVISION. The train shard contains
# 80 trajectories and valid/test contain 10 each.
SOURCE_SHARDS = (
    {
        "split": "train",
        "path": f"data/train/{SOURCE_FILE_NAME}",
        "sha256": "ab91350616d8dbb654f5b8878dd9caf9fa75290ff490c06acff52aefd4dab076",
        "bytes": 25_182_601_216,
        "trajectory_count": 80,
        "selected_trajectory_count": 40,
    },
    {
        "split": "validation",
        "hub_split": "valid",
        "path": f"data/valid/{SOURCE_FILE_NAME}",
        "sha256": "7f0361183f20e95ba3be0194cc029ff5cbdbc84fe7fb2e9223f6f15edf7d0411",
        "bytes": 3_179_282_432,
        "trajectory_count": 10,
        "selected_trajectory_count": 7,
    },
    {
        "split": "test",
        "path": f"data/test/{SOURCE_FILE_NAME}",
        "sha256": "0bdad827869481a1f81d3b58890f35fe134434b809afb26708a2b749d371ccaa",
        "bytes": 3_179_282_432,
        "trajectory_count": 10,
        "selected_trajectory_count": 7,
    },
)

GRID_SIZE = 64
DOMAIN_MIN = -1.0
DOMAIN_MAX = 1.0
GRID_SPACING = (DOMAIN_MAX - DOMAIN_MIN) / (GRID_SIZE - 1)
SOURCE_TIME_STEPS = 50
SOURCE_TIME_MIN = 0.0
SOURCE_TIME_MAX = 0.5
SOURCE_TIME_STEP = (SOURCE_TIME_MAX - SOURCE_TIME_MIN) / (SOURCE_TIME_STEPS - 1)

CUBE_SIZE = 16
TIME_FRAMES = 16
TIME_WINDOW_STARTS = (0, 16, 32)
CUBES_PER_AXIS = GRID_SIZE // CUBE_SIZE
SELECTED_TRAJECTORIES = sum(
    int(shard["selected_trajectory_count"]) for shard in SOURCE_SHARDS
)
EXPECTED_QUERIES = SELECTED_TRAJECTORIES
EXPECTED_CANDIDATES = (
    SELECTED_TRAJECTORIES
    * len(TIME_WINDOW_STARTS)
    * CUBES_PER_AXIS**3
)

# Frozen sorted-key JSONL identities. A mismatch is fatal.
QUERY_PLAN_SHA256 = "016cbdf74a17a0351360a56e9a508d61a141f64d44ea81fc77f37e697a5dc383"
CANDIDATE_MANIFEST_SHA256 = (
    "6478c0ecf7a49f11c235079b09c1c49f2fa30c3b7e596ee5bbf9b10b35262fa8"
)

WIDTH = 512
HEIGHT = 512
FPS = 8
ARROW_GRID = 5
PANEL_SIZE = 220

PROMPT = (
    "Transform the velocity-field visualization into a frame-aligned "
    "vorticity-field visualization for the same The Well simulation run, "
    "time window, and spatial cube. In each XY, XZ, and YZ slice, encode "
    "vorticity magnitude with the displayed 0-to-99th-percentile color "
    "scale and show local rotation direction with arrows. Color encodes "
    "magnitude, arrows encode projected direction; the Target is not a "
    "color copy of the Input but the curl(u) rotation feature computed from "
    "the same velocity field. Preserve the three-slice layout, frame timing, "
    "and exact Input/Target frame alignment."
)


def source_url(path: str) -> str:
    """Return the immutable public source URL without a token."""
    return (
        f"https://huggingface.co/datasets/{SOURCE_REPOSITORY}/resolve/"
        f"{SOURCE_REVISION}/{path}"
    )
