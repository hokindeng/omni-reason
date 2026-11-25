"""Task-wide render contract. Official maps are never re-blurred."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

@dataclass(frozen=True)
class Config:
    task_id: str = "Task_504"
    task_name: str = "accident_driver_attention_prediction"
    version: str = "0.3.0"
    fps: int = 30
    pre_abnormal_frames: int = 90
    normal_gap_before_hazard_frames: int = 30
    width: int = 1584
    height: int = 660
    colormap: str = "transparent-yellow-red-v1"
    alpha_numerator: int = 55
    alpha_denominator: int = 100
    upstream_filter_size_px: int = 50
    attention_authority: str = "publisher-native-maps-no-additional-blur"
    crf: int = 18
    preset: str = "medium"
    threads: int = 1
    blank_frame_std_threshold: float = 1.0
    frozen_frame_limit: int = 30
    min_frame_psnr: float = 30.0
    max_frame_mean_error: float = 4.0

    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
                                        separators=(",", ":")).encode()).hexdigest()

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config/2026-09-09_frozen-task-config.json"
TASK_CONFIG = json.loads(CONFIG_PATH.read_text())
if set(TASK_CONFIG["render"]) != set(asdict(Config())):
    raise ValueError("frozen render config must declare every parameter exactly once")
CONFIG = Config(**TASK_CONFIG["render"])
