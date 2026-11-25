TASK_ID = "Task_411"
TASK_NAME = "temporal_road_text_spotting_tracking_and_transcription_visualization"
PIPELINE_NAME = "roadtext_track_overlay"
PIPELINE_VERSION = "1.0.0"
WINDOW_FRAMES = 81
STRIDE = 50
RAW_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_411_roadtext_video_text_spotting_data-pipeline/"
PROMPT = (
    "Detect and track visible road-text instances throughout the driving video. Draw a bounding box "
    "around each text instance and assign it a clip-local ID such as TXT-01, TXT-02, and so on. Keep "
    "the same ID and color for the same text instance across frames. Display the transcription when "
    "the text is legible; otherwise keep the ID without inventing a transcription. Stop displaying an "
    "annotation when the text instance is no longer visible. Preserve the original video content, frame "
    "order, timing, and camera motion."
)
