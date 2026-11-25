TASK_ID = 'Task_530'
TASK_NAME = 'query_cell_descendant_lineage_tracking_video'
PIPELINE_NAME = TASK_ID + '_' + TASK_NAME + '_data-pipeline'
VERSION = '0.1.0'
FPS = 6
RADIUS = 14
COLOR = (255, 255, 0)  # BGR: cyan #00ffff
ROOT = 'raw/M-78_ctc_2d/Fluo-N2DL-HeLa/train/Fluo-N2DL-HeLa/'
DATASET = 'Cell Tracking Challenge / Fluo-N2DL-HeLa'
PROMPT = (
    'The reference image is the first frame of the input video with one cell circled in cyan. '
    'Use that circle to identify the cell to track. Return the entire input video with a cyan '
    'circular outline centered on that cell in every frame, starting from the first frame. '
    "Whenever it divides, replace the mother's outline with one outline on each daughter, "
    'then continue marking all subsequent descendants in the same way. '
    'Do not mark unrelated cells. Use the same cyan color, circle size, and outline style '
    'as in the reference image throughout. Preserve the original scene, frame order, '
    'frame count, and playback timing. Do not prepend the reference image, add text or '
    'lineage-dependent colors, or invent new biological events.'
)
