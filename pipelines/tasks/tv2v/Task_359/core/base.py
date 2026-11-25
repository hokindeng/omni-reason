from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path
from typing import Any

TASK_ID = "Task_359"
TASK_NAME = "joint_audio_visual_video_editing"

def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def fingerprint(metadata: dict[str, Any]) -> str:
    logical = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    return hashlib.sha256(canonical(logical).encode()).hexdigest()

def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    num, den = (int(x) for x in stream["avg_frame_rate"].split("/"))
    return {"file": path.name, "width": int(stream["width"]), "height": int(stream["height"]),
            "fps": num / den, "num_frames": int(stream["nb_frames"])}

def validate_metadata(metadata: dict[str, Any], sample_id: str, commit: str) -> None:
    if list(metadata) != ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]:
        raise ValueError("metadata top-level order/fields invalid")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise ValueError("metadata identity invalid")
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("metadata task invalid")
    if metadata["pipeline"]["commit"] != commit:
        raise ValueError("metadata producing commit mismatch")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if media["file"] != f"{role}_video.mp4" or min(media["width"], media["height"], media["fps"], media["num_frames"]) <= 0:
            raise ValueError(f"metadata media.{role} invalid")
        if media["width"] != 1280 or media["height"] != 720 or media["num_frames"] != 121 or abs(media["fps"] - 25.0) > 1e-6:
            raise ValueError(f"metadata media.{role} is outside JAVEdit contract")
    if metadata["identity"]["sample_fingerprint"] != fingerprint(metadata):
        raise ValueError("metadata fingerprint mismatch")
