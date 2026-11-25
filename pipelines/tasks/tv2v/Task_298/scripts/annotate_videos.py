#!/usr/bin/env python3
"""Create dense, video-grounded candidate annotations for later sealing.

This optional GPU tool never publishes samples.  It deliberately separates three
focused visual questions because one overloaded VLM response previously missed a
visible human hand and collapsed repeated motions into a vague task label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import torch
from decord import VideoReader, cpu
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.annotations import seal_record, validate_record  # noqa: E402


SCREEN_PROMPT = """Inspect the complete ordered robot video, not just the main action.
Return JSON only with these exact keys:
{"person_or_body_part_visible": boolean,
 "person_or_body_part_evidence": [integer frame-sample positions],
 "unrelated_nonrobot_motion_detected": boolean,
 "unrelated_motion_evidence": [integer frame-sample positions],
 "camera_motion_detected": boolean,
 "camera_motion_evidence": [integer frame-sample positions]}

Rules:
- A real person's hand, arm, face, body, or clothing at any edge counts as person/body-part
  visible. A robot gripper does not count as a human hand.
- Robot-arm motion and motion of objects it intentionally manipulates are allowed.
- Any independently moving person, clothing, loose item, second mechanism, or background object
  counts as unrelated motion.
- Camera shake, pan, tilt, or viewpoint displacement counts as camera motion.
- Inspect every supplied frame sample. If uncertain, return true so the video is rejected.
"""

EDGE_SCREEN_NOTE = """Each supplied image is an enlarged edge view of one original frame: the
left half shows the original frame's leftmost quarter and the right half shows its rightmost
quarter. Apply the same rules, with special attention to a person's hand, arm, body, or clothing
entering from either edge."""

ARM_PROMPT = """Inspect the complete ordered robot video and return JSON only:
{"robot_arm_visibility": "full" | "most" | "partial",
 "robot_arm_visible_action_fraction": number between 0 and 1,
 "visibility_evidence": [integer frame-sample positions]}

Use "partial" if only a small fragment, wrist, or gripper is visible during the task. Use "most"
only when the main robot arm is clearly identifiable and at least 75% of its task motion is visible.
Inspect every supplied frame sample and estimate conservatively.
"""

ACTION_PROMPT = """Describe only the concrete robot action visibly completed in this ordered video.
The source metadata label is a weak hint and may be vague or incomplete; do not copy it.
Return JSON only with these exact keys:
{"action_steps": [{"verb": string, "moving_entity": string,
 "source_location": string, "destination_location": string,
 "direction": "upward" | "downward" | "leftward" | "rightward" |
              "clockwise" | "counterclockwise" | null,
 "repetitions": integer 1 through 9}],
 "task_relevant_moving_entities": [string],
 "action_evidence": [integer frame-sample positions]}

Requirements:
- A step describes the manipulated entity's complete visible motion from a real physical start
  location to a real physical end location. Do not emit grasp, hold, carry, or release as separate
  mechanism steps, and never use the robot, gripper, or "held by the robot" as an entity or
  location.
- The verb field contains only the action verb (for example move, pour, wipe, rotate, insert,
  remove, open, or close). Do not repeat the entity or location in the verb field.
- Split consecutive relocations whenever the entity reaches a distinct stable intermediate
  location. Use repetitions greater than one only when the same motion is visibly repeated with
  the same source, destination, and direction.
- Count repeated movements exactly; never replace them with "etc." or an example list.
- Name each moved object by visible color/type and give concrete start and destination locations.
- For pouring, the moving entity is the visible substance or contents, the source is inside the
  named source container, and the destination is inside the named receiving container; do not
  claim that the source container itself moves into the destination.
- For each camera independently, left/right/up/down mean the current rendered image axes. Never
  infer monocular depth as forward/backward. Use null only when the concrete source and destination
  already identify the motion uniquely. Do not say merely "into", "out of", "new position",
  "object", "something", or another vague phrase.
- Do not mention camera changes. If an action is not visually resolvable, return an empty
  action_steps list so the candidate is rejected.
- task_relevant_moving_entities lists only entities that visibly move. Do not include a stationary
  source or receiving container merely because it participates in the task.
"""

INFERENCE_PROMPT_SHA256 = hashlib.sha256(
    "\n---\n".join((SCREEN_PROMPT, EDGE_SCREEN_NOTE, ARM_PROMPT, ACTION_PROMPT)).encode(
        "utf-8"
    )
).hexdigest()


def _extract_json(text: str) -> dict[str, Any]:
    candidate = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end < start:
        raise ValueError("vlm_json_object_missing")
    value = json.loads(candidate[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("vlm_json_not_object")
    return value


def _run_pass(
    model: Any,
    processor: Any,
    frame_paths: list[Path],
    prompt: str,
    *,
    max_new_tokens: int,
) -> tuple[dict[str, Any], str]:
    content = [
        {
            "type": "image",
            "image": str(frame_path),
            "max_pixels": 360 * 640,
        }
        for frame_path in frame_paths
    ]
    content.append({
        "type": "text",
        "text": (
            f"The {len(frame_paths)} images above are evenly sampled in chronological order "
            f"and numbered 0 through {len(frame_paths) - 1}.\n" + prompt
        ),
    })
    messages = [{
        "role": "user",
        "content": content,
    }]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[rendered],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [output[len(source) :] for source, output in zip(inputs.input_ids, generated)]
    text = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return _extract_json(text), text


def _sample_indices(frame_count: int, sample_count: int) -> list[int]:
    count = min(frame_count, sample_count)
    if count == 1:
        return [0]
    return sorted({round(index * (frame_count - 1) / (count - 1)) for index in range(count)})


def _resolve_video(item: dict[str, Any], cache_root: Path) -> Path:
    if "video_path" in item:
        return Path(item["video_path"])
    parsed = urlparse(item["video_s3_uri"])
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError("annotation_video_s3_uri_invalid")
    version_id = item["video_version_id"]
    digest = hashlib.sha256(
        f"{item['video_s3_uri']}?versionId={version_id}".encode("utf-8")
    ).hexdigest()
    destination = cache_root / f"{digest}.mp4"
    if destination.is_file():
        return destination
    cache_root.mkdir(parents=True, exist_ok=True)
    staging = destination.with_suffix(".tmp")
    boto3.client("s3", region_name="us-east-2").download_file(
        parsed.netloc,
        parsed.path.lstrip("/"),
        str(staging),
        ExtraArgs={"VersionId": version_id},
    )
    staging.replace(destination)
    return destination


def _combine_screens(full: dict[str, Any], edges: dict[str, Any]) -> dict[str, Any]:
    combined = {}
    for flag, evidence in (
        ("person_or_body_part_visible", "person_or_body_part_evidence"),
        ("unrelated_nonrobot_motion_detected", "unrelated_motion_evidence"),
        ("camera_motion_detected", "camera_motion_evidence"),
    ):
        combined[flag] = full.get(flag) is True or edges.get(flag) is True
        values = [*full.get(evidence, []), *edges.get(evidence, [])]
        combined[evidence] = sorted({value for value in values if isinstance(value, int)})
    return combined


def _record_from_passes(item: dict[str, Any], screen: dict[str, Any], arm: dict[str, Any],
                        action: dict[str, Any], evidence: list[int]) -> dict[str, Any]:
    frame_count = item["video_frame_count"]
    record = {
        "source_uuid": item["source_uuid"],
        "camera_role": item["camera_role"],
        "video_version_id": item["video_version_id"],
        "action_steps": action.get("action_steps", []),
        "quality": {
            "robot_arm_visibility": arm.get("robot_arm_visibility"),
            "robot_arm_visible_action_fraction": arm.get(
                "robot_arm_visible_action_fraction"
            ),
            "person_or_body_part_visible": screen.get("person_or_body_part_visible"),
            "unrelated_nonrobot_motion_detected": screen.get(
                "unrelated_nonrobot_motion_detected"
            ),
            "camera_motion_detected": screen.get("camera_motion_detected"),
            "task_relevant_moving_entities": action.get(
                "task_relevant_moving_entities", []
            ),
        },
        "video_frame_count": frame_count,
        "frame_evidence": evidence,
    }
    return seal_record(record)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sample-count", type=int, default=32)
    parser.add_argument("--gpu-memory-gib", type=int)
    parser.add_argument("--cache-root", type=Path, default=Path("/tmp/task298-annotation-cache"))
    args = parser.parse_args()
    if args.sample_count < 24:
        raise ValueError("sample_count_must_be_at_least_24")

    items = json.loads(args.input_json.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("annotation_inputs_missing")
    model_options: dict[str, Any] = {"torch_dtype": torch.float16, "device_map": "auto"}
    if args.gpu_memory_gib:
        if args.gpu_memory_gib < 8:
            raise ValueError("gpu_memory_gib_too_small")
        model_options["max_memory"] = {
            0: f"{args.gpu_memory_gib}GiB",
            "cpu": "12GiB",
        }
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, **model_options
    )
    processor = AutoProcessor.from_pretrained(args.model)
    results = []
    for item in items:
        video_path = _resolve_video(item, args.cache_root)
        raw: dict[str, Any] = {}
        result: dict[str, Any] = {
            "source_uuid": item["source_uuid"],
            "camera_role": item["camera_role"],
            "video_path": str(video_path),
        }
        try:
            reader = VideoReader(str(video_path), ctx=cpu(0))
            actual_frame_count = len(reader)
            if (
                "video_frame_count" in item
                and actual_frame_count != item["video_frame_count"]
            ):
                raise ValueError("annotation_input_frame_count_mismatch")
            item["video_frame_count"] = actual_frame_count
            evidence = _sample_indices(actual_frame_count, args.sample_count)
            with tempfile.TemporaryDirectory(prefix="task298-frames-") as directory:
                frames = reader.get_batch(evidence).asnumpy()
                frame_paths = []
                edge_paths = []
                for position, frame in enumerate(frames):
                    image = Image.fromarray(frame)
                    frame_path = Path(directory) / f"{position:03d}.jpg"
                    image.save(frame_path, quality=90)
                    frame_paths.append(frame_path)
                    width, height = image.size
                    left = image.crop((0, 0, width // 4, height)).resize((320, 360))
                    right = image.crop((3 * width // 4, 0, width, height)).resize(
                        (320, 360)
                    )
                    edges = Image.new("RGB", (640, 360))
                    edges.paste(left, (0, 0))
                    edges.paste(right, (320, 0))
                    edge_path = Path(directory) / f"{position:03d}-edges.jpg"
                    edges.save(edge_path, quality=90)
                    edge_paths.append(edge_path)
                raw["screen_full"], raw["screen_full_text"] = _run_pass(
                    model, processor, frame_paths, SCREEN_PROMPT, max_new_tokens=256
                )
                raw["screen_edges"], raw["screen_edges_text"] = _run_pass(
                    model,
                    processor,
                    edge_paths,
                    SCREEN_PROMPT + "\n" + EDGE_SCREEN_NOTE,
                    max_new_tokens=256,
                )
                raw["screen"] = _combine_screens(
                    raw["screen_full"], raw["screen_edges"]
                )
                raw["arm"], raw["arm_text"] = _run_pass(
                    model, processor, frame_paths, ARM_PROMPT, max_new_tokens=192
                )
                action_prompt = (
                    ACTION_PROMPT + "\nSource metadata label: " + item["source_task"]
                )
                raw["action"], raw["action_text"] = _run_pass(
                    model, processor, frame_paths, action_prompt, max_new_tokens=640
                )
            record = _record_from_passes(
                item, raw["screen"], raw["arm"], raw["action"], evidence
            )
            validate_record(record)
            result.update({"decision": "candidate_accept", "record": record})
        except Exception as error:  # fail closed and retain exact diagnostic output
            result.update({
                "decision": "reject",
                "reason": type(error).__name__,
                "detail": str(error),
            })
        result["raw_passes"] = raw
        results.append(result)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    accepted = sum(item["decision"] == "candidate_accept" for item in results)
    print(json.dumps({
        "total": len(results),
        "candidate_accept": accepted,
        "reject": len(results) - accepted,
        "inference_prompt_sha256": INFERENCE_PROMPT_SHA256,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
