"""Own-video teaching task: time reversal or reference-selected temporal direction.

Run through `python3 toolkit/run.py run CONFIG`; see the adjacent template guide.
"""
from pathlib import Path
from omni_data import media

TASK = {}
RECORDS = []
TV_PROMPT = "Reverse the temporal order of the video. Keep the contents of every frame unchanged."
RV_PROMPT = (
    "Order this video to start at the frame shown in the reference image. "
    "Use the original or reversed frame order; keep every frame's contents unchanged."
)


def configure(parameters, records):
    global TASK, RECORDS
    if set(parameters) != {"modality"} or parameters["modality"] not in {"tv2v", "rv2v"}:
        raise ValueError("parameters must contain only modality: tv2v or rv2v")
    if not records:
        raise ValueError("This example requires your own clips in input_manifest.")
    mode = parameters["modality"]
    if any(("reference" in row) != (mode == "rv2v") for row in records):
        raise ValueError("Declare one Reference for every RV2V record and none for TV2V.")
    TASK = {
        "id": "OwnVideoTV" if mode == "tv2v" else "OwnVideoRV",
        "name": "reverse-time" if mode == "tv2v" else "reference-start",
        "modality": mode,
        "description": "Reverse the frame order." if mode == "tv2v" else
                       "Choose forward or reversed frame order from an endpoint reference.",
    }
    if mode == "rv2v":
        TASK["reference_role"] = "An image of the first or last input frame selects the output's first frame."
    RECORDS = records


def _video(path):
    props = media.probe(path)
    width, height, count = props["width"], props["height"], props["num_frames"]
    if width % 2 or height % 2 or not (16 <= width <= 512 and 16 <= height <= 512):
        raise ValueError("Use clips with even dimensions between 16 and 512 pixels.")
    if not (2 <= count <= 120 and 0 < props["fps"] <= 60):
        raise ValueError("Use short clips with 2–120 frames and a positive rate at most 60 fps.")
    frames = media.decode(path, width, height)
    if len(frames) != count:
        raise ValueError("Decoded frame count disagrees with the declared video stream.")
    return props, frames


def _distance(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Compared frames must have the same RGB dimensions.")
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _reference(path, width, height):
    if path.suffix.lower() != ".png" or not path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The endpoint reference must be a PNG image.")
    props = media.probe(path)
    if props["width"] != width or props["height"] != height or props["num_frames"] != 1:
        raise ValueError("Reference must be one image with the input video's dimensions.")
    return media.decode(path, width, height)[0]


def _direction(frames, reference):
    first, last = _distance(reference, frames[0]), _distance(reference, frames[-1])
    # Exact endpoint exports are expected; tolerate the subsequent MP4 re-encoding.
    if min(first, last) > 5:
        raise ValueError("Reference does not match either endpoint (mean RGB error exceeds 5/255).")
    if abs(first - last) < 5:
        raise ValueError("Endpoints are ambiguous; choose a clip with visibly different first and last frames.")
    return "forward" if first < last else "reverse"


def build_sample(index, seed):
    row = RECORDS[index - 1]
    props, frames = _video(row["input"])
    references = {}
    direction = "reverse"
    if TASK["modality"] == "rv2v":
        path = row["reference"]
        ref = _reference(path, props["width"], props["height"])
        direction = _direction(frames, ref)
        references["reference/start.png"] = {
            "bytes": path.read_bytes(), "mime_type": "image/png",
            "properties": {"width": props["width"], "height": props["height"]},
        }
    return {
        "width": props["width"], "height": props["height"], "fps": props["fps"],
        "input": frames, "target": frames if direction == "forward" else frames[::-1],
        "reference": references, "prompt": TV_PROMPT if TASK["modality"] == "tv2v" else RV_PROMPT,
        "facts": {"direction": direction, "original_frame_count": len(frames)},
        "source_dataset": row["source"]["dataset"], "source_sample_id": row["id"],
        "source_uri": row["source"]["uri"], "asset_origin": row["source"]["asset_origin"],
    }


def check_semantics(sample_directory, metadata):
    """Derive the expected order from saved media, not the generator's facts."""
    sample = Path(sample_directory)
    try:
        ip, inputs = _video(sample / "input_video.mp4")
        tp, targets = _video(sample / "target_video.mp4")
        if ip != tp:
            return ["Input and Target dimensions, rate and frame count must agree."]
        mode = metadata["task"]["modality"]
        prompt = TV_PROMPT if mode == "tv2v" else RV_PROMPT
        if (sample / "prompt.txt").read_text().strip() != prompt:
            return ["The instruction differs from this task's definition."]
        direction = "reverse"
        if mode == "rv2v":
            ref = _reference(sample / "reference/start.png", ip["width"], ip["height"])
            direction = _direction(inputs, ref)
        failures = []
        for index, target in enumerate(targets):
            source_index = index if direction == "forward" else len(inputs) - index - 1
            error = _distance(inputs[source_index], target)
            if error > 5:
                failures.append(f"Frame {index}: incorrect temporal correspondence (RGB error {error:.2f}/255).")
        if metadata["optional"]["semantic_facts"].get("direction") != direction:
            failures.append("Recorded direction disagrees with the saved Input/Reference relation.")
        return failures
    except (ValueError, OSError, KeyError) as exc:
        return [str(exc)]
