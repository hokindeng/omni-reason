"""Independent condition windows, shared by CUDA and Trainium.

Starts are integer positions on the model's target-fps timeline. Omitting
window arguments preserves the original output-length conditioning behavior.
"""


def media_plan(frames, *, source_frames=None, reference_frames=None,
               source_start=0, reference_start=0):
    counts = (frames, frames if source_frames is None else source_frames,
              frames if reference_frames is None else reference_frames)
    if any(type(n) is not int or n < 1 or (n - 1) % 8 for n in counts):
        raise ValueError("Output, source and reference frame counts must be 8n+1")
    if any(type(n) is not int or n < 0 for n in (source_start, reference_start)):
        raise ValueError("Media start positions must be nonnegative target-fps frame indices")
    return {"source": {"num_frames": counts[1], "start": source_start},
            "reference": {"num_frames": counts[2], "start": reference_start}}


def case_plan(case):
    return media_plan(case["frames"], **{
        name: case[name] for name in
        ("source_frames", "reference_frames", "source_start", "reference_start")
        if name in case})
