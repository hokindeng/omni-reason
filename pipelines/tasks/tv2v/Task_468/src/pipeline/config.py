"""Versioned identity and official local source identities; no invented Raw URI."""
TASK_ID = "Task_468"
TASK_NAME = "soccer_pitch_marking_semantic_video_reconstruction"
VERSION = "0.2.1"
SPLITS = ("train", "valid", "test")
SEQUENCE_COUNTS = {"train": 57, "valid": 58, "test": 49}
ARCHIVES = {
    "train": (9755097159, "f216ebed0347f5af52ee7d975a9b5f6f33b5370bdbed75dd1aded9f8b5ae8316"),
    "valid": (11169497921, "d60e517e0bfbce83d46a2805842d73bc98bbb65e84ba76be7b55af9bb3047a50"),
    "test": (8845186210, "ac40080fadaebf3474477889576662de7970cae0cb375d7cd22d96f49aeefbfd"),
}
SIDECAR = (20676, "ced194d0a75ee25fd2b3ba4dac2505c5edfc2365b507db1fb1e3abdff88db46e")
FRAMES_PER_SEQUENCE = 750
REQUIRED_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sample_id(ordinal):
    if type(ordinal) is not int or not 0 <= ordinal < 10**9:
        raise ValueError("ordinal must be a non-negative nine-digit integer")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
