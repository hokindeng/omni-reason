"""Inference operations retained from the original model implementation."""

from __future__ import annotations
import functools
from pathlib import Path
import torch
from .media import _IMAGE_EXT, load_clip
from .packing import GEMMA_PAD_LEN

TEXT_FORMAT_KEY = "text_format"
TEXT_FORMAT_RAW = "raw"
TEXT_FORMAT_EXTRACTOR = "extractor"

def pad_to_len(
    ids: list[int], pad_len: int, pad_id: int = 0,
) -> tuple[list[int], list[float]]:
    """Right-pad (or truncate) token ids to ``pad_len``; {1,0} validity mask."""
    ids = ids[:pad_len]
    n = len(ids)
    return ids + [pad_id] * (pad_len - n), [1.0] * n + [0.0] * (pad_len - n)

def _clamped(fn):
    """Wrap a transformers mask builder so the additive bias at masked
    positions is GEMMA_MASK_VALUE (-1e4) instead of finfo.min (the "-1e4 fix":
    finfo(bf16).min = -3.39e38 rounds to -inf -> NaN in softmax). Boolean
    masks (some attention implementations) pass through untouched."""
    from omni_reason._vendor.reason.model.model import GEMMA_MASK_VALUE  # single source of truth

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        mask = fn(*args, **kwargs)
        if mask is not None and torch.is_tensor(mask) and mask.is_floating_point():
            mask = mask.clamp(min=GEMMA_MASK_VALUE)
        return mask

    wrapper._gemma_clamped = True
    return wrapper

def patch_gemma_mask_value() -> None:
    """Monkey-patch transformers' causal-mask builders with `_clamped`.
    Idempotent; persists for the process lifetime. Call BEFORE the first Gemma forward."""
    import transformers.masking_utils as mu  # noqa: PLC0415

    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        fn = getattr(mu, name, None)
        if fn is not None and not getattr(fn, "_gemma_clamped", False):
            setattr(mu, name, _clamped(fn))

class GemmaTextEncoder:
    @torch.inference_mode()
    def _hidden_states(self, caption: str):
        """Tokenize + run Gemma. Returns ``(model output, mask (1, L), padding_side)``."""
        if self.connector is not None:
            # Match the base checkpoint's tokenizer contract EXACTLY (the feature
            # extractor + connector were trained on this): max_length=GEMMA_PAD_LEN,
            # LEFT padding, padding="max_length", truncation. `pad_to_len` is
            # the no-connector fallback.
            self.tokenizer.padding_side = "left"
            enc = self.tokenizer(caption.strip(), padding="max_length",
                                 max_length=GEMMA_PAD_LEN, truncation=True,
                                 return_tensors="pt")
            ids_t = enc.input_ids.to(self.device)
            mask_t = enc.attention_mask.to(self.device)
        else:
            ids = self.tokenizer(caption, add_special_tokens=True)["input_ids"]
            ids, mask = pad_to_len(ids, GEMMA_PAD_LEN, self.pad_id)
            ids_t = torch.tensor([ids], device=self.device)
            mask_t = torch.tensor([mask], device=self.device)
        out = self.model(input_ids=ids_t, attention_mask=mask_t,
                         output_hidden_states=self.connector is not None)
        return out, mask_t, getattr(self.tokenizer, "padding_side", "left")

    def _raw(self, caption: str, out, mask_t) -> dict:
        return {
            "video_prompt_embeds": out.last_hidden_state[0].to(torch.bfloat16).cpu(),
            "prompt_attention_mask": mask_t[0].float().cpu(),
            TEXT_FORMAT_KEY: TEXT_FORMAT_RAW, "caption": caption,
        }

    @torch.inference_mode()
    def encode(self, caption: str) -> dict:
        """Stored training format: feature-extractor output + tokenizer mask
        (``"text_format": "extractor"``). The connector is applied per step by
        `model/text_refine.py`, not here."""
        out, mask_t, side = self._hidden_states(caption)
        if self.connector is None:
            return self._raw(caption, out, mask_t)
        feats, mask = self.connector.extract(out.hidden_states, mask_t, padding_side=side)
        return {"video_prompt_embeds": feats[0].to(torch.bfloat16).contiguous(),
                "prompt_attention_mask": mask[0].contiguous(),
                TEXT_FORMAT_KEY: TEXT_FORMAT_EXTRACTOR, "caption": caption}

def encode_media(
    vae, path: str | Path, num_frames: int, buckets: list[tuple[int, int]], *,
    fps: float = 24.0, start: int = 0, clip_loader=None,
) -> torch.Tensor:
    """One media file -> ``(C, F', H', W')`` float32 VAE latent. Still images
    are encoded as a single-frame clip (F=1 -> F'=1), matching the 1-latent-
    frame refs V1Dataset examples use. ``start`` is in TARGET-fps frames
    (`load_clip`); `encode_manifest` converts the manifest's seconds."""
    loader = clip_loader or load_clip
    f = 1 if Path(path).suffix.lower() in _IMAGE_EXT else num_frames
    clip = loader(str(path), f, buckets, fps=fps, start=start)
    return vae.encode(clip.unsqueeze(0)).squeeze(0)
