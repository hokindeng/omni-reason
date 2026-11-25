"""Frozen task contract for Task 545."""

TASK_ID = "Task_545"
TASK_NAME = "multi_person_sports_phase_coordination_visualization"
PIPELINE_NAME = "volleyball_phase_coordination_overlay"
PIPELINE_VERSION = "1.0.0"
DATASET = "VolleyballDataset"
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_545_multi_person_sports_phase_coordination_visualization_data-pipeline/"
MAIN_SOURCE_URI = RAW_PREFIX + "sources/volleyball/volleyball-kaggle-bundle.zip"
FPS = 10.0
WINDOW_OFFSETS = tuple(range(-5, 5))
PALETTE = (
    (78, 149, 254),
    (94, 207, 125),
    (247, 183, 90),
    (236, 107, 107),
    (185, 127, 247),
    (102, 196, 205),
)

PROMPT = """Given this continuous multi-person RGB volleyball clip, return the same clip with the original frame count, FPS, resolution, duration, scene, and time axis unchanged. Add only deterministic overlays: stable anonymous player identities, each player's annotated action, the group activity, a centered phase timeline for the ten-frame context window, per-player action time difference, and a synchronized movement curve. Use P01, P02, ... as stable identities within the clip; identities are deterministic visual track labels and are not claimed as source person IDs. The official VolleyballDataset action and group labels are center-frame annotation snapshots, so the labels are rendered as snapshot labels and are not treated as dense temporal ground truth. Do not add reference media, crop, trim, freeze, redraw, or alter the underlying RGB frames."""
