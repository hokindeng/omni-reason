"""Source-derived Task_531 parameters and sealed immutable source index."""
TASK_ID = 'Task_531'
TASK_NAME = 'synchronized_hand_object_novel_view_video_generation'
PIPELINE_NAME = TASK_ID + '_' + TASK_NAME + '_data-pipeline'
VERSION = '1.0.0'
CAMERA_A = 'brics-odroid-001_cam0'
CAMERA_B = ('brics-odroid-001_cam1', 'brics-odroid-002_cam0')
WIDTH, HEIGHT, FPS = 1280, 720, 30
WINDOW_FRAMES, MIN_FRAMES = 120, 60
TOLERANCE_US = 8000
RAW_PREFIX = 'raw/taxonomy/' + PIPELINE_NAME + '/'
# Formal generation requires a sealed default. No user-supplied unbound index is accepted.
INDEX = {'key': 'raw/taxonomy/Task_531_synchronized_hand_object_novel_view_video_generation_data-pipeline/source_assets/d0ad5dd3c5b20baaaa678a54a7e99a39805cf7ff1826a728b8e5717ff63d7c31/payload.json', 'version_id': 'VPUsQwFR6r8Rx_GM8kukai7SCkEOEBn2', 'sha256': 'd0ad5dd3c5b20baaaa678a54a7e99a39805cf7ff1826a728b8e5717ff63d7c31', 'bytes': 8496176}
