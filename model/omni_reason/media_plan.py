"""Independent condition windows, shared by CUDA and Trainium.

Starts are integer positions on the model's target-fps timeline. Omitting
window arguments preserves the original output-length conditioning behavior.
"""
from pathlib import Path

WINDOW_KEYS = ("source_frames", "reference_frames", "source_start", "reference_start")
# Packing limits of the released model_index.json; the CUDA pipeline and both
# Trainium stages read the same keys. Kept torch-free so --dry-run can check a
# request; tests pin both constants to the vendored packer.
RELEASED_PACKING = {"null_ref": [8, 14], "pad_to": 0, "pad_to_buckets": [1008, 2704, 3696]}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
ROLE_POSITIONS = 4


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
    return media_plan(case["frames"], **{name: case[name] for name in WINDOW_KEYS if name in case})


def packed_tokens(frames, height, width, sources, references, *, null_ref=(8, 14), **windows):
    """Packed sequence length before padding, as the packer's natural_length counts it."""
    plan = media_plan(frames, **windows)
    per_frame = (height // 32) * (width // 32)
    latent = lambda n: (n - 1) // 8 + 1
    total = latent(frames) * per_frame + len(sources) * latent(plan["source"]["num_frames"]) * per_frame
    refs = [1 if Path(x).suffix.lower() in IMAGE_EXTENSIONS else latent(plan["reference"]["num_frames"])
            for x in references]
    if refs:
        return total + sum(refs) * per_frame
    return total + (null_ref[0] * null_ref[1] if null_ref else 0)


def check_capacity(frames, height, width, sources, references, config=None, **windows):
    """Reject a request the compiled sequence lengths cannot hold, before any model loads."""
    config = {**RELEASED_PACKING, **(config or {})}
    for role, items in (("inputs", sources), ("references", references)):
        if len(items) > ROLE_POSITIONS:
            raise ValueError(f"At most {ROLE_POSITIONS} {role} are supported; got {len(items)}")
    buckets = list(config["pad_to_buckets"] or [])
    limit = max(buckets) if buckets else (config["pad_to"] or None)
    tokens = packed_tokens(frames, height, width, sources, references,
                           null_ref=config["null_ref"] or None, **windows)
    if limit and tokens > limit:
        raise ValueError(
            f"This request packs {tokens} tokens; the model accepts at most {limit}. "
            "Use fewer frames (--frames, --source-frames, --reference-frames), "
            "fewer or image references, fewer inputs, or a smaller --bucket.")
    return tokens
