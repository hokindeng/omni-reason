"""Stable Task 243 identity and human-facing prompt."""

TASK_ID = "Task_243"
TASK_NAME = "walkthrough_to_floorplan_reconstruction"
PIPELINE_NAME = "task243-procedural-house-software-renderer"
PIPELINE_VERSION = "2.2.0"

PROMPT = """Reconstruct an online top-down floor plan from this indoor first-person walkthrough. This is an incremental spatial-mapping task: use only visual evidence available up to each video frame, and synchronously extend the map as new areas become observable. Show the observed portions of room floors together with their wall boundaries, doors, and windows; leave not-yet-observed space unknown. In the Target, all observed floor area uses one uniform muted-green fill, walls are thin near-white lines, doors are thick blue lines, and windows are thick yellow lines. The floor color does not encode room identity, semantics, or time. Keep the map in one stable top-down coordinate frame for the whole clip, preserve the walkthrough's left-right handedness, and never mirror the reconstructed layout. Output only the evolving floor-plan view: do not add a title, legend, labels, camera path, camera-trajectory visualization, depth map, surface-normal map, or the complete unseen layout in advance."""
