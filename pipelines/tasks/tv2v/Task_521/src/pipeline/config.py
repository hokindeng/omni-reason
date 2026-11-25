"""Task-wide semantics. Inspect real encoded media before Gate B sealing."""
TASK_ID = 'Task_521'
TASK_NAME = 'synthetic_physics_rgb_to_metric_depth_video'
PIPELINE_NAME = TASK_ID + '_' + TASK_NAME + '_data-pipeline'
VERSION = '1.0.1'
WIDTH = HEIGHT = 288
FRAME_INDICES = tuple(range(1, 82))
PRESENTATION_FPS = 25
SOURCE_FPS = None
SOURCE_ARCHIVE_ORDER = ('train.4.tar.gz', 'train.1.tar.gz', 'train.2.tar.gz', 'train.3.tar.gz')
DEPTH_MM_KNOTS = (0, 1000, 2000, 4000, 8000, 16000, 32768, 65535)
RGB_KNOTS = ((68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142),
             (38, 130, 142), (53, 183, 121), (144, 215, 67), (253, 231, 37))
PROMPT = (
    'Convert this RGB clip into a temporally aligned depth visualization using '
    'the task\'s fixed metric depth scale and color mapping. Preserve every '
    'frame\'s scene, viewpoint, spatial alignment, and temporal order. Do not '
    'predict future frames or normalize the depth range separately for each frame. '
    'Use depth in millimeters over the fixed range 0 to 65535 mm. '
    'The color legend is depth_mm -> RGB(red, green, blue), with each RGB channel '
    'in 0 to 255: 0 -> (68, 1, 84), dark purple; '
    '1000 -> (72, 40, 120), purple; 2000 -> (62, 74, 137), blue-purple; '
    '4000 -> (49, 104, 142), blue; 8000 -> (38, 130, 142), teal; '
    '16000 -> (53, 183, 121), green; 32768 -> (144, 215, 67), yellow-green; '
    '65535 -> (253, 231, 37), yellow. Between adjacent depth anchors, linearly '
    'interpolate each RGB channel by depth and round to the nearest integer, '
    'with half values rounded up. RGB values define the exact colors; color '
    'names are descriptive. Yellow denotes the encoded upper endpoint '
    '65535 mm, not infinite or missing depth. Use this same mapping for all '
    'frames and scenes.\n'
)
RAW_PREFIX = 's3://__OMNI_TV2V_BUCKET__/raw/taxonomy/' + PIPELINE_NAME + '/'
FILES = ('input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json')
ENCODE_OPTIONS = ('-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '12',
                  '-pix_fmt', 'yuv420p', '-threads', '1', '-map_metadata', '-1',
                  '-fflags', '+bitexact', '-flags:v', '+bitexact', '-movflags', '+faststart')
