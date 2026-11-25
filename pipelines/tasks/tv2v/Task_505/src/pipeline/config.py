"""Task-wide parameters for the Owner-approved region-annotation contract."""
TASK_ID = "Task_505"
TASK_NAME = "collision_event_causal_annotation"
VERSION = "0.2.0"
WIDTH, HEIGHT, FRAMES, FPS = 480, 320, 128, 25
PRE_FRAMES = 8
MIN_SCORE = 0.95
MIN_MASK_AREA = 16
OUTLINE_RADIUS = 2
EVENT_FILL_ALPHA = 0.28
CRF = 12
RGB_COLORS = ((255,70,70),(0,205,255),(255,210,30),(170,100,255),
              (0,230,150),(255,110,220),(255,140,30),(105,180,255))
