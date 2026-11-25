"""Immutable Task 275 continuation construction parameters."""

from pathlib import Path


TASK_ID = "Task_275"
TASK_NAME = "action_conditioned_bimanual_manipulation_video_continuation"
SOURCE_DATASET = "kelvin34501/OakInk-v2"
SOURCE_REVISION = "21705616140d726607027e70d58b7837f442ffd8"

# Task 275 reuses the already verified Raw intake. The legacy directory label is
# source identity, not the current Final task name; it must not be copied or
# renamed merely because the task registry was corrected.
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_275_contact-aware_bimanual_manipulation_video_generation_data-pipeline/"
)

FPS = 30
FRAMES_PER_SIDE = 81
TOTAL_WINDOW_FRAMES = 2 * FRAMES_PER_SIDE
PIPELINE_VERSION = "0.9.1"
ROTATION_MOTION_RADIUS_METERS = 0.05
MIN_TARGET_OBJECT_MOTION = 1e-6
DEFAULT_CAMERA_SERIAL = "104422070088"

VALIDATION_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_275_action_conditioned_bimanual_manipulation_video_continuation"
)
DEFAULT_CACHE_ROOT = Path(".cache/task275-continuation")
DEFAULT_OUTPUT_ROOT = Path("outputs/task275-continuation")

PROGRAM_KEY = (
    "raw/taxonomy/"
    "Task_275_contact-aware_bimanual_manipulation_video_generation_data-pipeline/"
    "payloads/program.tar"
)
PROGRAM_VERSION_ID = "gyXYO07s3HvOBwehuIigxqbpPGeH_kXR"
PROGRAM_SHA256 = "67d234e396e8392c95234db5dd84b33163469419aa68117bf1c355ee7319d500"
PROGRAM_BYTES = 3594240
OBJECT_REPAIR_KEY = (
    "raw/taxonomy/"
    "Task_275_contact-aware_bimanual_manipulation_video_generation_data-pipeline/"
    "payloads/object_repair.tar"
)
OBJECT_REPAIR_VERSION_ID = "2aSZAzdzvV0RGm1PjAq.spZQltPaVVtN"
OBJECT_REPAIR_SHA256 = "0c470e60bc229fa04ede1c33ef4994fb05c0e57cb0e2bab3f0adab0d9c18dab0"
OBJECT_REPAIR_BYTES = 139714560
UPSTREAM_MANIFEST_KEY = (
    "raw/taxonomy/"
    "Task_275_contact-aware_bimanual_manipulation_video_generation_data-pipeline/"
    "manifests/upstream_manifest.jsonl"
)
UPSTREAM_MANIFEST_VERSION_ID = "geThFCl7cUbGwFhY5l8W8Fzbq.qqoePe"
UPSTREAM_MANIFEST_SHA256 = "b1a70841ff19d003f23a54a2ed30abb4ef172d3cd98d95b57492f340ab4fb702"
UPSTREAM_MANIFEST_BYTES = 226523
SOURCE_INVENTORY_FILE = Path(__file__).with_name("source_inventory.json")

# Gate B is deliberately first in deterministic order. Every prompt is a
# manually curated, structured contract. The action, concrete objects,
# tool/target, and distinguishing attributes are repeated in metadata and are
# validated against the exact prompt bytes. Five windows/cameras were inspected
# in the informal 2.7-second demo; the pen-cap window remains deterministic but
# requires fresh formal media review with the rest of the cohort.
GATE_B_SELECTIONS = (
    {
        "sequence": "scene_01__A001++seq__7b59fe2ad75bfac282b2__2023-04-27-18-37-44",
        "primitive": "unscrew",
        "interaction_mode": "lh_main",
        "mocap_frame_range": (1246, 3487),
        "object_ids": ("O02@0015@00007", "O02@0015@00008"),
        "object_names": ("blue striped bottle cap", "blue striped bottle body"),
        "camera_serial": "104422070088",
        "window_start_frame_id": 2659,
        "stratum": "left-hand-unscrew-articulated-blue-bottle",
        "prompt_spec": {
            "action": "unscrew",
            "primary_object": "blue striped bottle cap",
            "tool_or_target": "blue striped bottle body",
            "attributes": ("left hand", "blue striped", "bottle cap", "bottle body"),
            "text": (
                "Continue the video as the person uses the left hand to unscrew "
                "the blue striped bottle cap from the blue striped bottle body."
            ),
        },
    },
    {
        "sequence": "scene_01__A007++seq__0b666c7b299d875e5f1e__2023-04-21-11-38-16",
        "primitive": "screw",
        "interaction_mode": "rh_main",
        "mocap_frame_range": (6100, 7457),
        "object_ids": ("O02@0015@00005", "O02@0015@00004"),
        "object_names": ("large white bottle body", "large white bottle cap"),
        "camera_serial": "104422070969",
        "window_start_frame_id": 6745,
        "stratum": "right-hand-screw-articulated-large-white-bottle",
        "prompt_spec": {
            "action": "screw",
            "primary_object": "large white bottle cap",
            "tool_or_target": "large white bottle body",
            "attributes": ("right hand", "large white", "bottle cap", "bottle body"),
            "text": (
                "Continue the video as the person uses the right hand to screw "
                "the large white bottle cap onto the large white bottle body."
            ),
        },
    },
    {
        "sequence": "scene_02__A007++seq__662b07567133f2490efc__2023-05-15-19-42-12",
        "primitive": "brush_whiteboard",
        "interaction_mode": "rh_main",
        "mocap_frame_range": (20642, 22095),
        "object_ids": ("O02@0054@00001", "O02@0055@00002"),
        "object_names": ("whiteboard", "whiteboard eraser"),
        "camera_serial": "104422070969",
        "window_start_frame_id": 20642,
        "stratum": "right-hand-tool-to-whiteboard-surface",
        "prompt_spec": {
            "action": "wipe",
            "primary_object": "whiteboard",
            "tool_or_target": "whiteboard eraser",
            "attributes": ("whiteboard", "whiteboard eraser"),
            "text": (
                "Continue the video as the person uses the whiteboard eraser to "
                "wipe the whiteboard."
            ),
        },
    },
    {
        "sequence": "scene_01__A005++seq__d74f8262735a1aaedccd__2023-04-15-15-06-01",
        "primitive": "cut",
        "interaction_mode": "rh_main",
        "mocap_frame_range": (458, 2644),
        "object_ids": ("O02@0092@00001", "O02@0092@00002", "O02@0020@00001"),
        "object_names": ("pear", "pear", "white fruit knife"),
        "camera_serial": "104422070088",
        "window_start_frame_id": 1795,
        "stratum": "right-hand-white-knife-two-pear-instances",
        "prompt_spec": {
            "action": "cut",
            "primary_object": "pear",
            "tool_or_target": "white fruit knife",
            "attributes": ("pear", "white fruit knife"),
            "text": (
                "Continue the video as the person uses the white fruit knife to "
                "cut the pear."
            ),
        },
    },
    {
        "sequence": "scene_02__A007++seq__82851505eab82005b6e2__2023-05-15-18-55-06",
        "primitive": "remove_the_pen_cap",
        "interaction_mode": "lh_main",
        "mocap_frame_range": (6233, 6898),
        "object_ids": ("O02@0029@00012", "O02@0029@00011"),
        "object_names": ("whiteboard pen cap", "whiteboard pen body"),
        "camera_serial": "104422070088",
        "window_start_frame_id": None,
        "stratum": "left-hand-whiteboard-pen-cap-boundary-length",
        "prompt_spec": {
            "action": "remove",
            "primary_object": "whiteboard pen cap",
            "tool_or_target": "whiteboard pen body",
            "attributes": ("left hand", "whiteboard pen cap", "whiteboard pen body"),
            "text": (
                "Continue the video as the person uses the left hand to remove "
                "the whiteboard pen cap from the whiteboard pen body."
            ),
        },
    },
    {
        "sequence": "scene_04__A007++seq__34a4767e23bc531475c4__2023-04-19-10-34-34",
        "primitive": "rearrange",
        "interaction_mode": "bh_main",
        "mocap_frame_range": (802, 2007),
        "object_ids": ("S10020", "O02@0025@00001"),
        "object_names": ("orange mug", "toothbrush"),
        "camera_serial": "104422070088",
        "window_start_frame_id": 1190,
        "stratum": "bimanual-orange-mug-and-toothbrush-repositioning",
        "prompt_spec": {
            "action": "reposition",
            "primary_object": "orange mug",
            "tool_or_target": "toothbrush",
            "attributes": ("both hands", "orange mug", "toothbrush"),
            "text": (
                "Continue the video as the person uses both hands to reposition "
                "the orange mug and the toothbrush relative to each other."
            ),
        },
    },
)
