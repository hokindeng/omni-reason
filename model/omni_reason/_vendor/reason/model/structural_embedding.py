"""Structural embedding — per-token categorical conditioning.

Four orthogonal, zero-initialised embedding tables — one per structural axis
produced by `data/packing.py`:

    role         (TARGET / SOURCE / REF)
    role_position (per-role counter 0..N)
    alignment    (ALIGNED / UNALIGNED)
    modality     (VIDEO / MASK / NULL)

`modality=NULL` tags the blank-reference placeholder (`build_example(null_ref=)`),
whose latent is all zeros — so its learned `modality_embed` row IS the entire
"no reference present" signal the model sees. Same pattern as
`model/text_pad.LearnablePadToken`.

Each per-token id is looked up in its table and the four D-dim vectors are
SUMMED, giving one conditioning vector per token that is ADDED to the hidden
state right after `patchify_proj` (before the transformer blocks) — the same
additive-conditioning idea as a positional embedding, but for "what KIND of
token is this."  Every table is zero-init, so a fresh model is a day-0 no-op
(identical to a model with no structural conditioning); training opens each
channel.

Table sizes default to the `data/packing.py` enum sizes and must match them.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["N_ROLE_POSITIONS", "StructuralEmbedding"]

# Size of the role-position table: a row may carry at most this many conditions
# of ONE role (refs 0..3, sources 0..3). `data/packing.build_example` imports
# this to refuse a 5th ref at pack time instead of an out-of-range embedding
# lookup at the first forward (an IndexError on CPU; on Neuron an out-of-range
# gather is not guaranteed to raise).
N_ROLE_POSITIONS = 4


class StructuralEmbedding(nn.Module):
    """(roles, role_position_ids, alignments, modality_ids) each (B, T) long ->
    conditioning (B, T, dim). Sum of four zero-init table lookups."""

    def __init__(self, dim: int, n_roles: int = 3,
                 n_role_positions: int = N_ROLE_POSITIONS,
                 n_alignments: int = 2, n_modalities: int = 3):
        super().__init__()
        self.role_embed = nn.Embedding(n_roles, dim)
        self.role_pos_embed = nn.Embedding(n_role_positions, dim)
        self.align_embed = nn.Embedding(n_alignments, dim)
        self.modality_embed = nn.Embedding(n_modalities, dim)
        for emb in (self.role_embed, self.role_pos_embed,
                    self.align_embed, self.modality_embed):
            # ZERO init — the exact day-0 no-op (a fresh model equals one with no
            # structural conditioning).
            #
            # Not `normal_(std=0.02)`. That alternative is usually justified as
            # fixing "grad starvation": *"a near-zero tag has
            # near-zero effect, hence near-zero gradient."* That reasoning does not
            # hold for an ADDITIVE tag. With `x = x + E[ids]`,
            #     dL/dE[i] = sum over tokens carrying id i of dL/dx
            # which does not contain E at all — a zero table receives exactly the
            # same gradient as a random one. Measured: grad norm 40.8 (zero-init)
            # vs 37.5 (normal 0.02), 192/192 elements non-zero in both. Starvation
            # is a property of MULTIPLICATIVE gates (dL/dE ∝ g), not of this.
            #
            # The random init also bought very little: it lands at per-element std
            # 0.02 while the trained tables sit at ~0.10 (measured on a
            # checkpoint at step 1500), i.e. ~20% of the way — while perturbing every
            # token by ~3% of its hidden-state norm in front of a body warm-started
            # on the assumption that the perturbation is zero.
            #
            # If the tags are genuinely too slow to switch on, the lever is
            # `training.struct_lr_mult`, which controls exactly that and is
            # measurable — not the initialisation.
            nn.init.zeros_(emb.weight)

    def forward(self, roles: torch.Tensor, role_position_ids: torch.Tensor,
                alignments: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        return (
            self.role_embed(roles)
            + self.role_pos_embed(role_position_ids)
            + self.align_embed(alignments)
            + self.modality_embed(modality_ids)
        )
