"""Frozen source and task behavior for Task 447."""

TASK_ID = "Task_447"
TASK_NAME = "instruction_guided_vfx_editing"
SLUG = f"{TASK_ID}_{TASK_NAME}"
VERSION = "0.1.1"
REVISION = "156c2cff5e537a788f1c6aaccfe08235093aec66"
BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER = "task-owner"
KEY = f"raw/taxonomy/RefVideo6M/revision_{REVISION}/videos/501.zip"
VERSION_ID = "84010X_QdrJ2iRLnIE5jvYAqb1eVQIKS"
INVENTORY_SHA256 = "0c906f538c72d2cc4d83653034920490e2aa9e883048da95a436196db09428ef"
GATE_B_INDICES = (0, 1, 2, 50, 150, 300, 539, 578)


def sample_id(index):
    if not isinstance(index, int) or not 0 <= index < 605:
        raise ValueError("candidate index outside frozen inventory")
    return f"{SLUG}_{index:09d}"
