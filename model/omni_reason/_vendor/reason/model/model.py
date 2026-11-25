"""Text-conditioned diffusion transformer (DiT) — the top-level model forward.

Assembles the transformer components (`model/transformer/`) into the full DiT:

    latent tokens (B,T,Cin)          text context (B,L,caption_dim)
      -> patchify_proj: Linear Cin -> D    -> consumed as-is by every block's
         + structural tags                   attn2.to_k/to_v (no projection to D)
      -> RoPE pe from positions; per-token AdaLN bundle from timesteps
      -> N x VideoBlock (self-attn + text cross-attn + FFN; shared pe/bundle/ctx)
      -> output head: LayerNorm(no affine) * (1+scale) + shift -> Linear D -> Cout
    flow-VELOCITY tokens (B,T,Cout)

The output is the flow **velocity** v = noise - x0, the parameterisation the
DiT weights were trained with: `training/train.py` regresses it against
`noise - x0` and
`inference/sample.py` Euler-steps `x + v*dt` and does CFG in velocity space.
Visual conditioning (refs, sources) enters through the packed token sequence +
positions; TEXT enters through cross-attention here (`context`).

Text contract: stored conditions are the text stack's feature-EXTRACTOR output
plus the input {0,1} mask (`data/encode.py`); the frozen 8-layer connector is
applied ONCE per step outside the DiT (`model/text_refine.py`, both training
and inference), returns `context_mask=None`, and this module consumes the
result directly at `caption_dim`.
"""

from __future__ import annotations

import os

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .structural_embedding import StructuralEmbedding
from .transformer.adaln import AdaLNSingle
from .transformer.rope import rope_freqs
from .transformer.transformer import VideoBlock

__all__ = ["VideoDiT"]


# Additive bias for padded text positions in the cross-attention mask. Must be
# FINITE in bf16 — finfo(bf16).min = -3.39e38 rounds to -inf -> NaN in softmax.
# `data/encode.py` applies the same value to Gemma's own causal masks.
GEMMA_MASK_VALUE = float(os.environ.get("GEMMA_MASK_VALUE", "-1e4"))


def _text_attn_bias(context_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Text padding mask (B, Tk) in {0,1} -> additive cross-attention bias
    (B, 1, 1, Tk): 0 where a token is attended, GEMMA_MASK_VALUE (-1e4, finite in
    bf16) where it is padding. Broadcasts over heads and all query positions."""
    return ((1.0 - context_mask.to(dtype)) * GEMMA_MASK_VALUE)[:, None, None, :]


class VideoDiT(nn.Module):
    def __init__(
        self, dim: int = 4096, layers: int = 48, heads: int = 32, head_dim: int = 128,
        in_channels: int = 128, out_channels: int = 128, ffn_mult: int = 4,
        eps: float = 1e-6, backend: str = "sdpa", caption_dim: int = 4096,
        # MUST stay in sync with configs.ModelConfig.text_padding — a mismatch
        # silently changes which params exist (text_pad.token vs
        # text_pad.registers) for any caller that builds VideoDiT without
        # passing the config.
        text_padding: str = "tiled_registers",
        ada_layout: str = "packed",   # see configs.ModelConfig.ada_layout
    ):
        super().__init__()
        # RoPE pairs dim i with i + head_dim/2 inside each head and the frequency
        # grid is built on the attention INNER dim (heads * head_dim), which the
        # base weights tie to the model width. Refuse anything else loudly here
        # instead of a broadcast error on the first forward.
        if head_dim % 2:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        if dim != heads * head_dim:
            raise ValueError(
                f"dim={dim} must equal heads*head_dim={heads}*{head_dim}="
                f"{heads * head_dim} (the base architecture; check model.heads / "
                "model.head_dim / model.dim in the config)")
        self.heads = heads
        self.ada_layout = ada_layout
        self.head_dim = head_dim
        self.inner = heads * head_dim
        self.dim = dim
        self.patchify_proj = nn.Linear(in_channels, dim)
        self.adaln = AdaLNSingle(dim, n_params=9)  # self | FFN | cross, shared across blocks
        # Prompt-AdaLN: a SECOND shared embedder of the scalar noise level (sigma)
        # that modulates the text cross-attention K/V (`prompt_adaln_single` in
        # the base checkpoint's parameter layout).
        # 2 params = (shift, scale) applied to the context before each block's
        # attn2.to_k/to_v; each block adds its own prompt_scale_shift_table offset.
        self.prompt_adaln = AdaLNSingle(caption_dim, n_params=2)
        # Text padding handling (model/text_pad.py): "register_token" replaces
        # padding rows with a learnable vector and CONSUMES the mask, so
        # cross-attention then runs unmasked (ctx_bias=None).
        from .text_pad import build_text_padding  # noqa: PLC0415
        self.text_pad = build_text_padding(text_padding, caption_dim)
        # Per-token structural conditioning (role / role_position / alignment /
        # modality), summed and added post-patchify. Zero-init -> day-0 no-op.
        self.structural = StructuralEmbedding(dim)
        # Text conditioning: attn2.to_k/to_v read the text context directly at
        # caption_dim (no in-DiT projection). With `text_refine: frozen_connector`
        # that context is the connector's per-step output (model/text_refine.py);
        # with `none` it is the stored extractor output padded by `text_pad`.
        self.blocks = nn.ModuleList(
            VideoBlock(dim, heads, head_dim, ffn_mult, eps, backend=backend,
                       context_dim=caption_dim)
            for _ in range(layers)
        )
        # Output head.
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.scale_shift_table = nn.Parameter(torch.randn(2, dim) / dim**0.5)
        self.proj_out = nn.Linear(dim, out_channels)
        self.grad_checkpoint = False

    def forward(
        self, tokens: torch.Tensor, timesteps: torch.Tensor, positions: torch.Tensor,
        mask: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        roles: torch.Tensor | None = None,
        role_position_ids: torch.Tensor | None = None,
        alignments: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
        bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """tokens (B,T,Cin) patchified latents; timesteps (B,T) per-token noise
        level (0 for clean condition tokens); positions (B,3,T,2) patch bounds;
        mask optional self-attention mask — bool (B,1,T,T) with True = attend
        (what data/packing emits) or an additive float bias; context
        (B,L,caption_dim) text context and context_mask (B,L) its {0,1} token
        padding mask (context=None -> text channel closed, CFG-unconditioned
        pass);
        roles/role_position_ids/alignments/modality_ids (B,T) the packed-sequence
        structural id axes (all None -> no structural conditioning); bounds
        (bound_min, bound_max) (B,T) per-query KV ranges — the packed mask in
        contiguous key ranges (PackedBatch.bound_min/_max;
        SDPA ignores them when a dense mask is present). Returns the flow
        VELOCITY prediction v = noise - x0, (B,T,Cout) (see module docstring)."""
        x = self.patchify_proj(tokens)
        # Structural conditioning (role / role_position / alignment / modality),
        # added once post-patchify. All-or-nothing on the four axes.
        if roles is not None:
            x = x + self.structural(
                roles, role_position_ids, alignments, modality_ids).to(x.dtype)
        pe = rope_freqs(positions, self.inner, self.heads, dtype=x.dtype)
        ada, t_emb = self.adaln(timesteps)

        # Training supplies the parallel context; ordinary inference is unchanged.
        if getattr(self, "_tp_world", 1) > 1:
            from omni_reason.parallel.tp import slice_rope_for_tp
            pe = slice_rope_for_tp(pe, self._tp_rank, self._tp_world)

        # Cross-attention context. A padding bias is built only when a mask
        # survives to this point: the per-step refiner (text_refine) and the
        # register/pad-token modes of `text_pad` both CONSUME the mask (return
        # None), so ctx_bias is non-None only in `text_padding: mask` mode.
        ctx = ctx_bias = prompt_ada = None
        if context is not None:
            if self.text_pad is not None:
                context, context_mask = self.text_pad(context, context_mask)
            ctx = context
            if context_mask is not None:
                ctx_bias = _text_attn_bias(context_mask, x.dtype)
            # KV-side prompt modulation: embed the scalar noise level (sigma, the
            # per-sample max over target tokens) once; each block applies it (with
            # its prompt_scale_shift_table) to the context before attn2. Stays
            # full-dim / unsharded (context is replicated under TP/SP).
            sigma = timesteps.amax(dim=1)                     # (B,) target sigma
            prompt_ada, _ = self.prompt_adaln(sigma)          # (B, 2*caption_dim)
            prompt_ada = prompt_ada.view(prompt_ada.shape[0], 1, -1)  # (B,1,2*caption_dim)

        _sp = getattr(self, "_sp_mesh", None)
        if _sp is not None:
            from omni_reason.parallel.sp import shard_sequence
            x = shard_sequence(x, _sp, 1)
            ada = shard_sequence(ada, _sp, 1)
            pe = (shard_sequence(pe[0], _sp, 2), shard_sequence(pe[1], _sp, 2))
            if mask is not None and mask.shape[-2] > 1:
                mask = shard_sequence(mask, _sp, mask.dim() - 2)
            if bounds is not None:
                bounds = (shard_sequence(bounds[0], _sp, 1),
                          shard_sequence(bounds[1], _sp, 1))

        if self.ada_layout == "split":
            # (B, T, 9*D) -> (9, B, T, D), one contiguous copy per forward, so each
            # block's shift/scale/gate is a contiguous (B, T, D) instead of a
            # strided view (see configs.ModelConfig.ada_layout).
            _b, _t, _nd = ada.shape
            ada = ada.view(_b, _t, self.adaln.out.out_features // self.inner, self.inner) \
                     .permute(2, 0, 1, 3).contiguous()
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(block, x, ada, pe, mask, ctx, ctx_bias, bounds,
                               prompt_ada, use_reentrant=False)
            else:
                x = block(x, ada, pe, mask, ctx, ctx_bias, bounds, prompt_ada)


        if _sp is not None:
            from omni_reason.parallel.sp import gather_sequence
            x = gather_sequence(x, _sp, 1)

        # Output head: per-token scale/shift from the block table + embedded timestep.
        shift, scale = (self.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        x = self.norm_out(x) * (1 + scale) + shift
        return self.proj_out(x)

    def set_gradient_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpoint = enable
