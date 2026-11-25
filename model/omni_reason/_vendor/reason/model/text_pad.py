"""Text-padding handling for the cross-attention context — INPUT-level, not mask-level.

Why this module exists: the Neuron compiler's backward for masked SDPA fabricates
gradients at additive-mask positions — an additive `-1e4` text-padding bias
silently corrupts training. The safe pattern (the one the base checkpoint's text
connector uses as well) is to CONSUME the {0,1} mask at the input layer — replace
padding rows with learnable content and attend everywhere — so no attention mask
ever reaches SDPA.

Interface (shared by every implementation):

    forward(context (B, L, Dctx), context_mask (B, L) {0,1} or None)
        -> (context (B, L, Dctx), context_mask_or_None)

Returning `None` as the mask means "consumed": the caller must NOT build an
attention bias from it.
"""

from __future__ import annotations

import torch
from torch import nn


class LearnablePadToken(nn.Module):
    """Replace padding rows with a SINGLE learnable vector `t` (the minimal
    register: the full text connector uses 128 distinct registers + refinement
    blocks; this is the `num_registers=1, num_layers=0` corner of that design
    space).

        context = m * context + (1 - m) * t

    The model learns `t`'s role (transparent filler or attention sink). Mask is
    consumed — returns None so cross-attention runs unmasked (ctx_bias=None),
    which is the only numerically-safe path on Neuron."""

    def __init__(self, caption_dim: int):
        super().__init__()
        # Small non-zero init so the pad vector is distinguishable from a zero
        # context at day 0. NOT for gradient reasons: the tag is additive, so
        # dL/dt = sum over padded rows of dL/dctx does not depend on t at all
        # (see model/structural_embedding.py, which zero-inits for that reason).
        self.token = nn.Parameter(torch.empty(caption_dim).normal_(0.0, 0.02))

    def forward(
        self, context: torch.Tensor, context_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if context_mask is None:
            return context, None          # nothing to consume (connector data)
        m = context_mask.to(context.dtype)[..., None]          # (B, L, 1)
        t = self.token.to(context.dtype)                        # (Dctx,)
        return m * context + (1.0 - m) * t, None


class TiledRegisters(nn.Module):
    """Text-padding alignment with the base checkpoint: 128 learnable registers,
    tiled.

    WHY THIS EXISTS
    ---------------
    The DiT's ``attn2.to_k/to_v`` were trained against the text context the base
    checkpoint's connector produces. That connector builds its context by
    replacing padded positions with **128 learnable registers, TILED** across
    the sequence: the (128, D) register table is repeated ``seq_len / 128``
    times along the sequence, every padded position takes the register at its
    own offset, and the additive attention mask is then zeroed because no
    position is padding any more.

    `LearnablePadToken` (above) is the ``num_registers=1`` degenerate corner of
    that: ONE constant vector, position-independent, learned from scratch.
    Feeding the pretrained cross-attention a padding scheme it never saw is a
    real train/warm-start mismatch.

    WHAT IS AND IS NOT ALIGNED BY THIS CLASS
    ----------------------------------------
    ALIGNED  : the register substitution (128 tiled, position-dependent) and the
               mask-consuming contract (returns None -> cross-attn unmasked).
    NOT HERE : the full connector also runs N ``_BasicTransformerBlock1D`` layers
               (self-attn + FFN + gate, SPLIT RoPE) and a final ``rms_norm``
               AFTER the substitution, applied per step. That stage is
               `model/text_refine.py` (`model.text_refine: frozen_connector`);
               when it is active this class is a pass-through. Without it the
               context is register-correct but NOT refinement-correct. The
               connector as shipped in the base checkpoint, in-place
               ``addcmul_`` SPLIT RoPE included, runs on a NeuronCore in eager
               and under torch.compile with backward.

    STORAGE IS UNAFFECTED. Stored conditions are already in the connector's
    input format (feature-extractor output at 1024 + the input mask). No corpus
    needs re-encoding.

    WEIGHTS: `registers` has no source tensor in the DiT weight conversion, so
    it is init-only and TRAINS FROM SCRATCH. Loading the base checkpoint's
    `video_embeddings_connector.learnable_registers` would be strictly better;
    the shape here (128, caption_dim) is chosen to make that a direct copy.
    """

    NUM_REGISTERS = 128          # register count of the base checkpoint's connector

    def __init__(self, caption_dim: int, num_registers: int = NUM_REGISTERS):
        super().__init__()
        self.num_registers = num_registers
        # Init: uniform in [-1, 1) (`torch.rand(...) * 2.0 - 1.0`), NOT the
        # normal_(0, 0.02) this repo uses elsewhere -- the regime the base
        # checkpoint's registers were initialised in, kept deliberately so a
        # from-scratch run starts where they started.
        self.registers = nn.Parameter(
            torch.rand(num_registers, caption_dim).mul_(2.0).sub_(1.0))

    def forward(
        self, context: torch.Tensor, context_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if context_mask is None:
            return context, None                      # already consumed
        seq_len = context.shape[1]
        # The base checkpoint's connector hard-asserts `seq_len % num_registers
        # == 0` because it only ever sees the 1024 contract. We TILE-AND-TRUNCATE
        # instead: for any seq_len % 128 == 0 this is BIT-IDENTICAL to that
        # substitution, and it degrades gracefully for the short synthetic
        # contexts the CPU smoke tests use (seq_len 4, 5, 9 ...), shapes that
        # never occur in real data.
        n = self.num_registers
        reps = -(-seq_len // n)                                       # ceil div
        regs = self.registers.to(context.dtype).repeat(reps, 1)[:seq_len]   # (S, D)
        m = context_mask.to(context.dtype)[..., None]                # (B, S, 1)
        return m * context + (1.0 - m) * regs, None


def build_text_padding(mode: str, caption_dim: int) -> nn.Module | None:
    """Factory keyed by `model.text_padding` in the config.

    - "mask"           : additive-mask path (None returned; the DiT builds
                         `_text_attn_bias`). UNSAFE for training on Neuron
                         (masked-SDPA backward) — kept for CPU parity checks /
                         inference.
    - "register_token" : LearnablePadToken — ONE learned vector. DIVERGES from
                         the padding scheme the pretrained cross-attention saw;
                         see TiledRegisters above.
    - "tiled_registers"  : the base checkpoint's 128 tiled registers (the
                         default). Bit-identical to the connector's substitution
                         when the context length is a multiple of 128 (the 1024
                         contract); other lengths tile-and-truncate.
    """
    if mode == "mask":
        return None
    if mode == "register_token":
        return LearnablePadToken(caption_dim)
    if mode == "tiled_registers":
        return TiledRegisters(caption_dim)
    raise ValueError(f"model.text_padding: unknown mode {mode!r} "
                     "(expected mask | register_token | tiled_registers)")
