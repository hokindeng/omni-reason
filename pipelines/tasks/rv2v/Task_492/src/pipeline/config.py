"""Task constants. A behavioral change requires a new Gate B evidence cycle."""
from pathlib import Path
from .query_quality import QUALITY_CONTRACT
from .query_variants import VARIANT_CONTRACT

TASK_ID = 'Task_492'
TASK_NAME = 'synthetic_rgb_to_long_term_point_track_visualization'
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = '3.3.1'
DATASET = 'PointOdyssey v1.2'
DATASET_REVISION = '4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'
PROMPT = ('The reference image shows the first frame of the input video with sixteen colored query points on multiple different moving subjects. '
          'Track exactly those points through this short video. Keep the original scene, camera view, and timing. '
          'At each visible point, draw a dot in its reference color and a line showing its path over the latest '
          '12 frames (0.4 seconds), including the current frame. Do not add numbers or text. Hide a point and its trail while it is '
          'occluded or outside the image. If it reappears, use the same color and start a new trail; '
          'do not connect across the hidden interval. Do not introduce other tracked points.')
FRAME_COUNT = 81
STRIDE = 81
TRACK_COUNT = 16
LEGACY_TRACK_COUNT = 64
MIN_VISIBLE_FRAMES = 8
WIDTH, HEIGHT = 960, 540
FPS = 30
TRAIL_LENGTH = 12
POINT_RADIUS = 5
TRAIL_WIDTH = 3
SPLITS = ('train', 'val', 'test')
EXPECTED_SEQUENCES = {'train': 131, 'val': 15, 'test': 13}
SELECTION_VERSION = 'multi-object-moving-query-sets-v2'
OUTPUT_BUCKET = '__OMNI_RV2V_BUCKET__'
REFERENCE_PATH = 'reference/query_points.png'
QUERY_COLORS = ((255, 64, 64), (255, 155, 32), (255, 230, 32), (64, 230, 80), (32, 220, 235), (65, 115, 255), (225, 65, 240), (255, 255, 255), (255, 128, 192), (128, 255, 128), (128, 192, 255), (192, 128, 255), (255, 192, 128), (192, 255, 64), (64, 255, 192), (255, 64, 160))
RAW_BUCKET = '__OMNI_TV2V_BUCKET__'
RAW_PREFIX = 'raw/taxonomy/Task_492_synthetic_rgb_to_long_term_point_track_visualization_data-pipeline/'
TASK_ROOT = Path(__file__).resolve().parents[2]
BINDINGS_PATH = TASK_ROOT / 'source_bindings.json'
FFMPEG_SHA256 = '0f1a7a24ec686ec03381f49d0e75f1b842e3bd3054910b19f130fbce0fa9d85c'
FFPROBE_SHA256 = '8aa1b0af6fbf745aced087a75470dddb17fc17ebf79e127c31e1fc57a7e6bc11'
PYTHON_VERSION = (3, 9, 25)

RENDER_CONTRACT = {
    'dimension': 'publisher 2D only', 'frames': FRAME_COUNT, 'stride': STRIDE,
    'tracks': TRACK_COUNT, 'reference': REFERENCE_PATH, 'scored_frame_start': 1,
    'selection': SELECTION_VERSION, 'query_quality': QUALITY_CONTRACT, 'query_variants': VARIANT_CONTRACT, 'width': WIDTH, 'height': HEIGHT, 'fps': FPS,
    'resize': 'Pillow 10.4.0 Lanczos, RGB', 'point_radius': POINT_RADIUS,
    'trail_length': TRAIL_LENGTH, 'trail_width': TRAIL_WIDTH,
    'visibility': 'hide point and entire trail while invisible; visible trail stays within latest contiguous visible run',
    'palette': [list(color) for color in QUERY_COLORS], 'point_outline': 'one-pixel black',
    'query_selection_inputs': 'full publisher labels for offline quality curation; frame-zero positions only in Reference',
    'query_labels': 'none; publisher identity and color rank remain in metadata only',
    'source_scope': 'one or two distinct query sets per explicitly scoped manual first-frame subject-region clip; other legacy windows are outside the curated scope, not quality failures; see subject_regions.json and query_quality_scope.json',
    'codec': 'libx264', 'crf': 18, 'preset': 'medium', 'pixel_format': 'yuv420p',
    'threads': 1, 'faststart': True, 'audio': False,
    'color': 'BT.709, limited range', 'ffmpeg_sha256': FFMPEG_SHA256,
}
