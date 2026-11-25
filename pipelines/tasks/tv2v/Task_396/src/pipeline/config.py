"""Frozen Task 396 Gate A contract."""

TASK_ID = "Task_396"
TASK_NAME = "multiview_rgb_to_lidar_range_video"
PIPELINE_NAME = "task396_multiview_rgb_to_lidar_range_video"
PIPELINE_VERSION = "0.1.1"
DATASET_REVISION = "388faf9c800568cfc6828fa47e063f8369397eb3"
FPS = 10.0
CLIP_FRAMES = 40
STRIDE = 20
CAMERAS = ("lcam_front", "lcam_right", "lcam_left", "lcam_back")
AZIMUTH_MIN_DEG = -180.0
AZIMUTH_MAX_DEG = 180.0
AZIMUTH_BINS = 1024
ELEVATION_FIRST_CENTER_DEG = -16.0
ELEVATION_LAST_CENTER_DEG = 15.0
ELEVATION_BINS = 32
RANGE_MIN_M = 0.0
RANGE_MAX_M = 100.0
PROMPT = (
    "From the synchronized 40-frame, 10-FPS RGB input (top-left: front; top-right: right; "
    "bottom-left: left; bottom-right: rear), generate the frame-aligned LiDAR range video. "
    "Measurements originate at the LiDAR sensor, not an image pixel; +x is forward, +y right, "
    "and +z down.\n\n"
    "Each target frame is a 32×1024 angular grid. Columns cover azimuth θ=atan2(y,x) in "
    "[−180°,180°), 0.3515625° per cell; column=floor((θ+180)/360×1024). Both edges are "
    "the rear seam, the central boundary is forward, one-quarter is left, and three-quarters "
    "is right. Rows use elevation φ=atan2(−z,sqrt(x²+y²)); row=floor(φ+16.5) for "
    "−16.5°≤φ<15.5°, and row 16 is horizontal.\n\n"
    "Each valid cell shows the nearest return with 0<d≤100 m. Encode "
    "q=clip(rint(254d/100)+1,1,255), then apply the fixed OpenCV TURBO lookup. Pure black "
    "means no valid return, not zero distance or free space."
)
