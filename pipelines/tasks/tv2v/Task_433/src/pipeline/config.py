"""Immutable Gate A contract constants for Task 433."""

TASK_ID = "Task_433"
TASK_NAME = "identity_aware_soccer_game_state_minimap_reconstruction"
TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
PIPELINE_NAME = "task433-soccernet-gsr-minimap"
PIPELINE_VERSION = "0.10.2-expanded-team-kits"

DATASET_NAME = "SoccerNet Game State Reconstruction"
OFFICIAL_TASK_SLUG = "gamestate-2024"
MIN_LABEL_VERSION = (1, 3)
SPLITS = ("train", "valid", "test")
SPLIT_RANK = {name: rank for rank, name in enumerate(SPLITS)}
EXPECTED_SEQUENCE_COUNTS = {"train": 57, "valid": 58, "test": 49}
EXPECTED_FRAMES_PER_SEQUENCE = 750
SOURCE_FPS = 25
VIDEO_SIZE = (1920, 1080)
WINDOW_FRAMES = 150
DEFAULT_STRIDE_FRAMES = 5
RELEASE_MIN_SAMPLES = 10_000
WINDOWS_PER_SEQUENCE = (EXPECTED_FRAMES_PER_SEQUENCE - WINDOW_FRAMES) // DEFAULT_STRIDE_FRAMES + 1
PLAYBACK_FPS = 25
PITCH_METERS = (105.0, 68.0)
PITCH_PIXELS_PER_METER = 14
PITCH_RECT_XYXY = (225, 64, 1695, 1016)
PEOPLE_ROLES = frozenset({"player", "goalkeeper", "referee", "other"})
TEAM_VALUES = frozenset({"left", "right", None})

# Visible Target semantics.  The upstream track_id is deliberately absent: it
# is an arbitrary source-database key, not something a model can infer from
# the Input pixels.  It may be used privately to join one official trajectory,
# but it must never choose a visible number, colour, glyph, z-order, or score.
ROLE_ORDER = ("player", "goalkeeper", "referee", "other")
TEAM_ORDER = ("left", "right", None)
DISPLAY_ID_MAX = 99
MARKER_RADIUS_PX = 12
MARKER_OUTLINE_PX = 2
BITMAP_FONT_SCALE = 2

CANVAS_BACKGROUND_RGB = (8, 18, 28)
PITCH_FILL_RGB = (32, 112, 64)
PITCH_LINE_RGB = (245, 245, 245)
TEAM_FILL_RGB = {
    "left": (37, 99, 235),
    "right": (220, 38, 38),
    None: (117, 117, 117),
}
MARKER_OUTLINE_RGB = (255, 255, 255)
MARKER_TEXT_RGB = (255, 255, 255)
JERSEY_TAG_BACKGROUND_RGB = (0, 0, 0)
JERSEY_TAG_TEXT_RGB = (255, 255, 255)

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_433_identity_aware_soccer_game_state_minimap_reconstruction_data-pipeline/"
)

# Exact existing Raw objects, verified 2026-09-17; test is shared with Task468.
RAW_ARCHIVES = {'train': {'uri': 's3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_433_identity_aware_soccer_game_state_minimap_reconstruction_data-pipeline/SoccerNet/gamestate-2024/train.zip',
           'version_id': 'l3fzYTv6jrzj3j4Wg1c7WXqXfFt4nJUm',
           'sha256': 'f216ebed0347f5af52ee7d975a9b5f6f33b5370bdbed75dd1aded9f8b5ae8316',
           'bytes': 9755097159},
 'valid': {'uri': 's3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_433_identity_aware_soccer_game_state_minimap_reconstruction_data-pipeline/SoccerNet/gamestate-2024/valid.zip',
           'version_id': '5.6oeUIlLlGG_XkLHZ55mw8C1c.whoar',
           'sha256': 'd60e517e0bfbce83d46a2805842d73bc98bbb65e84ba76be7b55af9bb3047a50',
           'bytes': 11169497921},
 'test': {'uri': 's3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_468_soccer_pitch_marking_semantic_video_reconstruction_data-pipeline/SoccerNet/gamestate-2024/test.zip',
          'version_id': '9RGBzJzTAAGdascSo85rUm5Wa6Rjs1.I',
          'sha256': 'ac40080fadaebf3474477889576662de7970cae0cb375d7cd22d96f49aeefbfd',
          'bytes': 8845186210}}

# Common suffix only. Every generated sample prepends its verified kit mapping.
PROMPT = "Keep the blue team's goal on the left, the red team's goal on the right, and the camera-side touchline at the bottom. Keep this view fixed as the broadcast camera moves, and match the input's timing and player movement."
