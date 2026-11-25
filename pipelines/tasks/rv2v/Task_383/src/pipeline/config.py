from pathlib import Path

TASK_ID = "Task_383"
TASK_NAME = "language_robot_video_matching_visualization"
TASK_PREFIX = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.2.0"
FPS = 15
FRAME_COUNT = 120
PANEL_WIDTH = 320
PANEL_HEIGHT = 180
WIDTH = 704
HEIGHT = 424
POSITIONS = ((24, 24), (360, 24), (24, 220), (360, 220))
PANEL_LABELS = "ABCD"
GREEN = (32, 210, 92)
CAMERA_KEY = "exterior_image_2_left"
LANGUAGE_KEYS = ("language_instruction", "language_instruction_2", "language_instruction_3")
FULL_CURRENT_TASK_TO_FAMILY = {
    "Move object into or out of container (ex: drawer, clothes hamper, plate, trashcan, washer)": "object_container_transfer",
    "Move object to a new position and orientation (ex: grasping, relocating, flipping)": "object_container_transfer",
    "Hang or unhang object (ex: towel on hook, clothes over chair)": "hang_or_unhang",
    "Fold, spread out, or clump object (ex: cloth, charging cord, clothes)": "reshape_flexible_object",
    "Move lid on or off of container (ex: pot, cup, pill bottle)": "lid_on_or_off",
    "Open or close hinged object (ex: hinged door, microwave, oven, book, dryer, toilet, box)": "open_or_close_hinged",
    "Press button (ex: light switch, elevators, microwave button)": "press_button",
    "Open or close slidable objects (ex: toaster, drawers, sliding doors, dressers)": "open_or_close_slidable",
    "Use cloth to clean something (ex: table, window, mirror, plate)": "clean_with_cloth",
    "Open or close curtain (ex: blanket on bed, shower curtain, shades)": "open_or_close_curtain",
    "Turn twistable object (ex: faucets, lamps, stove knobs)": "turn_twistable",
    "Use cup to pour something granular (ex: nuts, rice, dried pasta, coffee beans)": "pour_granular",
    "Use object to stir something (ex: almonds in a bowl, dried pasta in a pot)": "stir_with_object",
    "Use object to pick up something (ex: spoon + almonds, spatula + bread, fork + banana)": "pick_up_with_tool",
}
SOURCE_DATASET = "DROID droid_100/1.0.0 face-blurred RLDS"
SOURCE_ROOT_URI = "generator://droid_100/1.0.0"
VALIDATION_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/validation/"
    "Task_383_language_robot_video_matching_visualization/"
    "2026-09-01-gate-b-pr86-v2/"
)
PROMPT = (
    "Using the natural-language Reference, identify the single candidate video that "
    "correctly performs the specified robot instruction. Preserve all four candidates, "
    "their A-D arrangement, frame order, and duration; mark only the matching window "
    "with a green border and MATCH label."
)
ROOT = Path(__file__).resolve().parents[2]
SELECTION_PATH = ROOT / "design" / "2026-09-01_gate-b-selection.json"
INVENTORY_PATH = ROOT / "design" / "2026-09-01_droid-source-inventory.json"
