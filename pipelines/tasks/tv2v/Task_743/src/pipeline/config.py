TASK_ID = "Task_743"
TASK_NAME = "basketball_pose_track_visualization"
SOURCE_DATASET = "SHOT: Group Intention Forecasting Dataset"
SOURCE_REVISION = "5157809d63fabd2f061dc4466a4f947b01d80480"
SOURCE_INVENTORY_DIGEST = "aea54e9bb9b5aa06213e03dfa0ff027ae658a32a080e2d6edca7a58444be2e52"
SOURCE_COUNT = 1861
PIPELINE_VERSION = "0.1.0"
PROMPT = (
    "Overlay every visible basketball player with the released 2D pose skeleton and "
    "identity-aligned tracking box throughout the same clip."
)
COCO_EDGES = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
              (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
              (13, 15), (12, 14), (14, 16))
COLORS = ((255, 84, 84), (80, 220, 120), (80, 170, 255), (255, 210, 70),
          (200, 100, 255), (50, 230, 220), (255, 140, 60), (160, 255, 80),
          (255, 80, 190), (120, 180, 255))
