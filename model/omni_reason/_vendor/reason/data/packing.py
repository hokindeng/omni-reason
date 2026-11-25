"""Example construction — packed-sequence builder.

This is the layer that *knows the composition of x*: it lays out reference and
source condition clips and the target into a single packed token sequence and
emits every aligned per-token signal the model / training / sampling consume,
plus the text context that rides alongside (cross-attention, not packed).

Four orthogonal categorical axes, a
per-role position counter, temporal-shifted RoPE for unaligned refs, and a
condition-vs-target self-attention mask.

Per-token tensors (one row per packed token), sequence order **[refs | sources
| target]**:

    tokens            (T, C)     patchified latents
    positions         (3, T, 2)  per-token (t,h,w) patch bounds — TEMPORALLY
                                  SHIFTED for unaligned refs (see below)
    denoise_mask      (T,)       0 = clean condition (kept pure), 1 = target
    roles             (T,)       RoleType: TARGET=0 / SOURCE=1 / REF=2
    role_position_ids (T,)       per-role counter (target 0; refs 0..; srcs 0..)
    alignments        (T,)       AlignmentType: ALIGNED=0 / UNALIGNED=1
    modality_ids      (T,)       ModalityType: VIDEO=0 / MASK=1
    attn_mask         (T, T)     bool, True = query attends key (see mask policy)

The four id axes are consumed by the model's structural embedding tables
(`model/structural_embedding.py`: role / role_position / alignment / modality),
each zero-init so a fresh model is a day-0 no-op. `attn_mask` is consumed via
`VideoDiT.forward(mask=)`.

Text (`text`, `text_mask`) does NOT join the packed sequence or the positions —
it is the cross-attention K/V context, kept separate.

Position policy:
  - ALIGNED condition (v2v source, aligned mask): shares the target's
    coordinates — no temporal offset, so a condition token sits at the same RoPE
    position as the target token it corresponds to (pixel-level correspondence).
  - UNALIGNED condition (identity / style / motion ref): pushed along the time
    axis by `ref_offset_sec + role_position * offset_step` seconds so it does
    not alias with target positions. Bounded by the RoPE time budget (< 20 s).

Self-attention mask policy, split at `mem_len` (all
condition tokens): condition->condition FULL (default) or STRICT (intra-segment
only); condition->target BLOCKED (conditions never see the noisy target);
target->condition and target->target ALLOWED.

With no conditions this degenerates to a pure all-target example (denoise_mask
all ones, full attention) — the base pretraining objective.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import IntEnum

import torch

from omni_reason._vendor.reason.model import structural_embedding as _structural
from omni_reason._vendor.reason.model.transformer.patchify import patch_coords, patchify

MAX_TEMPORAL = 20  # RoPE time bound (seconds); see rope.MAX_POS[0]

# Rows in `StructuralEmbedding.role_pos_embed`: the per-role counter
# (`role_position_ids`) must stay below it, so a row may carry at most this many
# refs and at most this many sources. Checked at pack time (`build_example`),
# where the row is still known by name, instead of as an index error inside the
# embedding lookup on device.
N_ROLE_POSITIONS = int(getattr(_structural, "N_ROLE_POSITIONS", 4))

# Fixed text-context length, deliberately a constant and not an env override.
#
# 1. CONNECTOR ALIGNMENT. Conditions are stored at 1024 (the base checkpoint's
#    tokenizer contract: max_length=1024, padding="max_length", LEFT pad — the
#    feature extractor was trained on exactly that), and the text connector
#    consumes that SAME 1024 without shortening it. A shorter consumption width
#    would hand the warm-started `attn2` a context length it never saw.
#
# 2. THE 128-REGISTER TILE REQUIRES IT. `model/text_pad.TiledRegisters`
#    tiles 128 registers over the sequence (the connector requires
#    `seq_len % num_learnable_registers == 0`). 1024 is 8 tiles and preserves
#    the position->register mapping (`p % 128` over the full stored sequence).
#
# 3. THE WIDTH IS PART OF THE ARCHITECTURE. The learned padding vector(s) are
#    learned AT this width, so it is baked into the trained weights; an env
#    override would let a stray variable silently change the model with no
#    error. A checkpoint trained at another width is a different architecture
#    and needs retraining, not a config tweak.
#
# `collate` below selects text rows by mask and compacts them to the front, so
# no caption content is ever dropped while it fits.
GEMMA_PAD_LEN = 1024

# ---------------------------------------------------------------------------
# ENVIRONMENT SWITCHES — the only two in the data path. Both are read ONCE, here,
# at import (a value changed later in the process has no effect), neither is a
# Config field, and neither is recorded in a checkpoint: set them identically for
# training and for every evaluation of that checkpoint.
#
# GEMMA_PAD_SIDE — how `collate` selects which text rows survive into the
# fixed-length context.
#   "compact"     (default, CORRECT) — take the rows the mask marks real and
#                 compact them to the front. Padding-side agnostic.
#   "legacy_head" (BROKEN) — head slice `t[:PAD_LEN]`.
#                 Gemma is decoder-only and its precomputed embeddings are
#                 LEFT-padded (real tokens at the TAIL), so this keeps ZERO real
#                 tokens and hands cross-attention an all-padding context; the
#                 sequence becomes [text 0 | learnable-pad L] instead of the
#                 intended [text N | learnable-pad L-N].
# Keep this ONLY to evaluate checkpoints that were trained under it, so they are
# evaluated in the conditions they actually saw. Never train with it. Any other
# value raises at import.
GEMMA_PAD_SIDE = os.environ.get("GEMMA_PAD_SIDE", "compact")
if GEMMA_PAD_SIDE not in ("compact", "legacy_head"):
    raise ValueError(f"GEMMA_PAD_SIDE: expected compact|legacy_head, "
                     f"got {GEMMA_PAD_SIDE!r}")

# TEXT_NO_MASK — exactly "1" turns it on; anything else (including unset) is off.
# On: after compaction `collate` zeroes the padded context rows and returns
# `context_mask=None`, so cross-attention attends every position (the model's
# `ctx_bias=None` path) and the zero rows act as fixed registers. Why: the
# masked-SDPA backward on Neuron corrupts gradients at masked key positions
# (garbage row-sums into to_k.bias / prompt-KV params). Side effect: with no
# mask `model.text_pad` becomes a pass-through, so its learnable padding is not
# trained. Under `model.text_refine: frozen_connector` the refiner consumes the
# mask anyway, so this switch changes only the zeroing of pad rows before it.
TEXT_NO_MASK = os.environ.get("TEXT_NO_MASK") == "1"


# ---------------------------------------------------------- structural axes
# IntEnum: the value IS the embedding-table ordinal.
class RoleType(IntEnum):
    TARGET = 0   # noisy target being denoised
    SOURCE = 1   # source video / conditioning content
    REF = 2      # reference (identity / style / mask annotation)


class AlignmentType(IntEnum):
    ALIGNED = 0     # shares target coordinates (no temporal offset)
    UNALIGNED = 1   # positionally separated on the time axis


class ModalityType(IntEnum):
    VIDEO = 0   # natural visual content (any frame count)
    MASK = 1    # sparse / annotated spatial pointing content
    NULL = 2    # the blank-reference placeholder (see `null_ref` in build_example):
                # a zero latent occupying a ref slot so ref-less and ref-bearing
                # examples pack to the SAME length. Carries no content — its whole
                # signal is this modality tag, whose (learnable) StructuralEmbedding
                # row tells the model "there is no reference here", exactly as
                # `model/text_pad.LearnablePadToken` does for text padding.


# self-attention condition->condition policy
CC_FULL, CC_STRICT = "full", "strict"


@dataclass
class Condition:
    """A clean condition clip. `latent` is (C, F, H, W).

    role/alignment/modality tag the segment on the three structural axes.
    Default: an unaligned video reference (the identity-ref case)."""
    latent: torch.Tensor
    role: RoleType = RoleType.REF
    alignment: AlignmentType = AlignmentType.UNALIGNED
    modality: ModalityType = ModalityType.VIDEO


@dataclass
class PackedExample:
    """One packed example (unbatched). See module docstring for field shapes."""
    tokens: torch.Tensor
    positions: torch.Tensor
    denoise_mask: torch.Tensor
    roles: torch.Tensor
    role_position_ids: torch.Tensor
    alignments: torch.Tensor
    modality_ids: torch.Tensor
    attn_mask: torch.Tensor
    segment_boundaries: list[tuple[int, int]]
    mem_len: int
    text: torch.Tensor | None = None
    text_mask: torch.Tensor | None = None
    text_key: str | None = None              # identity of the stored text file (refined-context cache key)
    bound_min: torch.Tensor | None = None    # (T,) per-query KV range start
    bound_max: torch.Tensor | None = None    # (T,) per-query KV range end (excl.)
    # Task-dispatched auxiliary loss (training/task_losses.py), set by the dataset ONLY when `training.task_loss` is on:
    target_shape: tuple[int, int, int] | None = None   # target latent (F, H, W); the target is the last F*H*W rows
    aux_kind: str | None = None                        # "bg_zero" | "line" | "temporal" | None (no extra for this row)
    aux_mask: torch.Tensor | None = None               # (T,) {0,1} over the PACKED sequence, zero outside the target


@dataclass
class PackedBatch:
    """A batch of stacked PackedExamples + the text cross-attention context."""
    tokens: torch.Tensor                       # (B, T, C)
    positions: torch.Tensor                    # (B, 3, T, 2)
    denoise_mask: torch.Tensor                 # (B, T)
    roles: torch.Tensor                        # (B, T) long
    role_position_ids: torch.Tensor            # (B, T) long
    alignments: torch.Tensor                   # (B, T) long
    modality_ids: torch.Tensor                 # (B, T) long
    attention_mask: torch.Tensor               # (B, 1, T, T) bool (True = attend)
    valid_token_mask: torch.Tensor             # (B, T) bool
    segment_boundaries: list[list[tuple[int, int]]]
    context: torch.Tensor | None = None        # (B, L, Dctx)
    context_mask: torch.Tensor | None = None   # (B, L)
    text_keys: list | None = None              # per-row text_key (see PackedExample); fit's refiner cache
    bound_min: torch.Tensor | None = None      # (B, T) per-query KV range start
    bound_max: torch.Tensor | None = None      # (B, T) per-query KV range end (excl.)
    # Task-dispatched auxiliary loss — all None unless `training.task_loss` is on (see PackedExample):
    target_shapes: list | None = None          # per row (F, H, W)
    aux_kinds: list | None = None              # per row str | None
    aux_mask: torch.Tensor | None = None       # (B, T) {0,1}, zero outside the target (all-zero rows for kinds without a mask)


def _tokens_coords(latent: torch.Tensor, fps: float):
    c, f, h, w = latent.shape
    tokens = patchify(latent.unsqueeze(0)).squeeze(0)                       # (T, C)
    coords = patch_coords(f, h, w, 1, fps=fps, device=latent.device).squeeze(0)  # (3, T, 2)
    return tokens, coords


def _ids(n: int, value: int, device) -> torch.Tensor:
    return torch.full((n,), int(value), dtype=torch.long, device=device)


def _self_attn_mask(seq_len: int, mem_len: int,
                    boundaries: list[tuple[int, int]], cc_policy: str) -> torch.Tensor:
    """Boolean (T, T), True = query (row) attends key (col). Condition rows never
    see the target; target rows see everything. Condition->condition follows
    `cc_policy` (FULL = all conditions; STRICT = own segment only)."""
    m = torch.zeros(seq_len, seq_len, dtype=torch.bool)
    m[mem_len:, :] = True                                    # target -> everything
    if cc_policy == CC_STRICT:
        for s, e in boundaries:
            if s >= mem_len:
                continue
            e = min(e, mem_len)
            m[s:e, s:e] = True                               # intra-segment only
    else:  # CC_FULL
        m[:mem_len, :mem_len] = True                         # all conditions
    return m


def attention_bounds(
    seq_len: int, mem_len: int, boundaries: list[tuple[int, int]], cc_policy: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query contiguous KV range [bound_min, bound_max) — the SAME mask as
    `_self_attn_mask`, in the form nki-library's `attention_cte` consumes
    natively (its sequence-packing `bound_min`/`bound_max` feature). Every row
    of our packed mask is a contiguous KV range: target rows attend [0, T);
    FULL condition rows [0, mem_len); STRICT condition rows their own segment.
    Returns two (T,) int64 tensors."""
    bmin = torch.zeros(seq_len, dtype=torch.int64)
    bmax = torch.full((seq_len,), seq_len, dtype=torch.int64)  # target -> everything
    if cc_policy == CC_STRICT:
        for s, e in boundaries:
            if s >= mem_len:
                continue
            bmin[s:min(e, mem_len)] = s
            bmax[s:min(e, mem_len)] = min(e, mem_len)          # intra-segment only
    else:  # CC_FULL
        bmax[:mem_len] = mem_len                               # all conditions
    return bmin, bmax


def natural_length(
    target: torch.Tensor, conditions: list[Condition] = (), *,
    null_ref: tuple[int, int] | None = None,
) -> int:
    """Packed token count BEFORE any `pad_to` padding — the row's real length.

    Exactly the quantity `build_example` computes to size its pad block, factored
    out so a bucket can be chosen from it without building the example twice
    (building it costs a `patchify` + a (T,T) bool mask, i.e. the expensive part).
    """
    n_cond = sum(int(c.latent.shape[1] * c.latent.shape[2] * c.latent.shape[3])
                 for c in conditions if c.role in (RoleType.REF, RoleType.SOURCE))
    n_tgt = int(target.shape[1] * target.shape[2] * target.shape[3])
    n_ref0 = (null_ref[0] * null_ref[1]) if (null_ref is not None and not any(
        c.role == RoleType.REF for c in conditions)) else 0
    return n_cond + n_ref0 + n_tgt


def pick_pad_bucket(n: int, buckets) -> int:
    """Smallest length bucket >= `n`. Raises when the row does not fit the
    largest one. (Resolution buckets are `data/media.py:pick_bucket`.)

    LENGTH BUCKETING. `pad_to` pays for one global length so that
    neuronx-cc compiles ONE shape; with a heterogeneous corpus that means most
    rows carry a large NULL block that is nevertheless fully attended
    (`build_example` deliberately uses no attention mask). Buckets trade a small
    number of extra compiled shapes -- one NEFF each, keyed independently in the
    NEFF cache so they COEXIST rather than thrash -- for less wasted work per row.

    Deliberately NOT a rounding rule (`ceil(n/128)*128`): that would emit as many
    shapes as the corpus has distinct lengths, which is the situation `pad_to`
    exists to prevent (one 15-row replay measured 12 distinct shapes). The
    bucket list is explicit and short, so the number of compiled shapes is a
    number someone chose.
    """
    b = sorted(int(x) for x in buckets)
    if not b:
        raise ValueError("pick_pad_bucket: empty bucket list")
    for x in b:
        if n <= x:
            return x
    raise ValueError(
        f"packed sequence {n} exceeds the largest data.pad_to_buckets entry "
        f"{b[-1]}. Add a larger bucket or drop the row -- silently truncating "
        f"would delete target tokens the loss is computed on.")


def build_example(
    target: torch.Tensor, conditions: list[Condition] = (), *,
    text: torch.Tensor | None = None, text_mask: torch.Tensor | None = None,
    text_key: str | None = None,
    modality: ModalityType = ModalityType.VIDEO,
    fps: float = 24.0, ref_offset_sec: float = 2.0, offset_step: float = 1.0,
    cc_policy: str = CC_FULL, null_ref: tuple[int, int] | None = None,
    pad_to: int | None = None, pad_to_buckets=None, row_id=None,
) -> PackedExample:
    """target (C, F, H, W) clean latent + optional conditions -> PackedExample.

    Conditions are assembled in the canonical order **[refs | sources | target]**
    regardless of input order; `role_position` counts within each role. Unaligned
    conditions are temporally shifted; the target's `modality` tags the target
    tokens. `text` (L, Dctx) rides alongside as the cross-attention context.

    `null_ref=(h, w)`: when the example carries NO reference, insert a single
    zero latent `(C, 1, h, w)` tagged `ModalityType.NULL` into the ref slot, so
    ref-less and ref-bearing examples pack to the SAME sequence length (one NEFF
    instead of two). Content is zero; the learnable NULL row of
    `StructuralEmbedding.modality_embed` is what the model actually reads. No
    attention mask is involved — the target simply attends the null tokens and
    learns they are empty, which keeps us off the masked-SDPA backward path
    (the Neuron compiler's masked-SDPA backward fabricates gradients at masked
    positions). Examples that already
    have a reference are untouched.

    `pad_to_buckets=[...]`: choose `pad_to` PER ROW as the smallest bucket that
    fits the row's natural length (`pick_pad_bucket`), instead of one global
    length. Takes precedence over `pad_to` when non-empty. Everything downstream
    is unchanged -- the pad is the same NULL-tagged blank-reference token, in the
    same condition region, with denoise_mask 0 -- so bucketing changes only HOW
    MUCH padding a row carries, never the mathematics. Each distinct bucket is a
    distinct compiled shape.

    `row_id` only names the row in error messages."""
    for role in (RoleType.REF, RoleType.SOURCE):
        n_role = sum(1 for c in conditions if c.role == role)
        if n_role > N_ROLE_POSITIONS:
            raise ValueError(
                f"row {row_id!r}: {n_role} {role.name} conditions exceed the "
                f"{N_ROLE_POSITIONS}-row role_position table "
                f"(model/structural_embedding.py); drop {n_role - N_ROLE_POSITIONS} "
                f"or enlarge n_role_positions.")
    n_natural = natural_length(target, conditions, null_ref=null_ref)
    if pad_to_buckets:
        pad_to = pick_pad_bucket(n_natural, pad_to_buckets)
    refs = [c for c in conditions if c.role == RoleType.REF]
    n_pad_extra = 0
    if pad_to is not None:
        n_pad_extra = pad_to - n_natural
        if n_pad_extra < 0:
            raise ValueError(f"row {row_id!r}: sequence {n_natural} exceeds pad_to={pad_to}")
    if null_ref is not None and not refs:
        h, w = null_ref
        refs = [Condition(
            torch.zeros(target.shape[0], 1, h, w,
                        dtype=target.dtype, device=target.device),
            role=RoleType.REF, alignment=AlignmentType.UNALIGNED,
            modality=ModalityType.NULL,
        )]
        conditions = list(conditions) + refs
    sources = [c for c in conditions if c.role == RoleType.SOURCE]
    ordered = refs + sources  # canonical order; role_position counts within role

    toks, poss, dmask = [], [], []
    roles, rpos, aligns, mods = [], [], [], []
    boundaries: list[tuple[int, int]] = []
    role_counter = {RoleType.REF: 0, RoleType.SOURCE: 0}
    cursor = 0

    for cond in ordered:
        t, p = _tokens_coords(cond.latent, fps)
        role_position = role_counter[cond.role]
        role_counter[cond.role] += 1
        if cond.alignment == AlignmentType.UNALIGNED:
            p = p.clone()
            p[0] += ref_offset_sec + role_position * offset_step   # shift on time axis
        n = t.shape[0]
        toks.append(t); poss.append(p)
        dmask.append(torch.zeros(n, device=t.device))
        roles.append(_ids(n, cond.role, t.device))
        rpos.append(_ids(n, role_position, t.device))
        aligns.append(_ids(n, cond.alignment, t.device))
        mods.append(_ids(n, cond.modality, t.device))
        boundaries.append((cursor, cursor + n))
        cursor += n
        if n_pad_extra and cond.modality == ModalityType.NULL:
            # THE PADDING IS THE BLANK REFERENCE, just longer: identical role /
            # role_position / alignment / modality / zero content / position, so
            # these tokens are indistinguishable from the null_ref tokens the
            # model learns to ignore. One contiguous NULL block.
            dev, dt = t.device, t.dtype
            toks.append(torch.zeros(n_pad_extra, t.shape[1], dtype=dt, device=dev))
            poss.append(p[:, :1].expand(-1, n_pad_extra, -1).clone())
            dmask.append(torch.zeros(n_pad_extra, device=dev))
            roles.append(_ids(n_pad_extra, cond.role, dev))
            rpos.append(_ids(n_pad_extra, role_position, dev))
            aligns.append(_ids(n_pad_extra, cond.alignment, dev))
            mods.append(_ids(n_pad_extra, ModalityType.NULL, dev))
            boundaries[-1] = (boundaries[-1][0], cursor + n_pad_extra)   # one segment
            cursor += n_pad_extra
            n_pad_extra = 0

    # --- NULL padding (pad_to) -------------------------------------------
    # Same mechanism as `null_ref`, generalised to fill a fixed
    # length: ZERO token content tagged ModalityType.NULL, sitting in the
    # CONDITION region so the target stays last and `_self_attn_mask` /
    # denoise_mask need no change. NO attention mask is involved — the target
    # simply attends these tokens, and the learnable NULL row of the structural
    # embedding is the entire "there is nothing here" signal, exactly as for the
    # blank reference. denoise_mask is 0 here, so padding never takes loss.
    if pad_to is not None and n_pad_extra:
        n_target = int(target.shape[1] * target.shape[2] * target.shape[3])
        n_pad = pad_to - (cursor + n_target)
        if n_pad < 0:
            raise ValueError(
                f"sequence {cursor + n_target} exceeds pad_to={pad_to}")
        if n_pad > 0:
            dev, dt = target.device, target.dtype
            toks.append(torch.zeros(n_pad, target.shape[0], dtype=dt, device=dev))
            # position: reuse the first condition's first-token coords so padding
            # introduces no new RoPE geometry (content is zero and NULL-tagged
            # regardless). A row with NO condition at all (plain T2V, null_ref
            # off) gets the coords a blank reference would have had: one latent
            # frame at the unaligned ref offset.
            if poss:
                p_pad = poss[0][:, :1]
            else:
                p_pad = patch_coords(1, 1, 1, 1, fps=fps, device=dev).squeeze(0)
                p_pad[0] += ref_offset_sec
            poss.append(p_pad.expand(-1, n_pad, -1).clone())
            dmask.append(torch.zeros(n_pad, device=dev))
            roles.append(_ids(n_pad, RoleType.REF, dev))
            rpos.append(_ids(n_pad, 0, dev))
            aligns.append(_ids(n_pad, AlignmentType.UNALIGNED, dev))
            mods.append(_ids(n_pad, ModalityType.NULL, dev))
            boundaries.append((cursor, cursor + n_pad))
            cursor += n_pad

    mem_len = cursor  # all condition tokens precede the target

    t, p = _tokens_coords(target, fps)
    n = t.shape[0]
    toks.append(t); poss.append(p)
    dmask.append(torch.ones(n, device=t.device))
    roles.append(_ids(n, RoleType.TARGET, t.device))
    rpos.append(_ids(n, 0, t.device))                     # target role_position = 0
    aligns.append(_ids(n, AlignmentType.ALIGNED, t.device))
    mods.append(_ids(n, modality, t.device))
    boundaries.append((cursor, cursor + n))

    positions = torch.cat(poss, dim=1)                    # (3, T_total, 2)
    max_t = positions[0].max().item()
    if max_t >= MAX_TEMPORAL:
        raise ValueError(
            f"temporal coord {max_t:.2f} >= max {MAX_TEMPORAL}; reduce "
            f"ref_offset_sec / offset_step"
        )

    seq_len = cursor + n
    attn_mask = _self_attn_mask(seq_len, mem_len, boundaries, cc_policy)
    bound_min, bound_max = attention_bounds(seq_len, mem_len, boundaries, cc_policy)
    return PackedExample(
        tokens=torch.cat(toks, 0), positions=positions,
        denoise_mask=torch.cat(dmask, 0),
        roles=torch.cat(roles, 0), role_position_ids=torch.cat(rpos, 0),
        alignments=torch.cat(aligns, 0), modality_ids=torch.cat(mods, 0),
        attn_mask=attn_mask, segment_boundaries=boundaries, mem_len=mem_len,
        text=text, text_mask=text_mask, text_key=text_key, bound_min=bound_min, bound_max=bound_max,
    )


def collate(examples: list[PackedExample]) -> PackedBatch:
    """Stack equal-length PackedExamples into a PackedBatch. Text is padded (or
    truncated) to a FIXED ``GEMMA_PAD_LEN`` (1024) with a {0,1} mask, so
    the DiT sees one text-context shape -> a single NEFF on Neuron. A batch is
    all-or-nothing on text (mixed raises — for classifier-free guidance pass
    context=None to the model). Variable-length visual packing (padding +
    valid_token_mask) is still a TODO; valid_token_mask is currently all-True.

    UNDER `pad_to_buckets` a batch must be single-bucket: `torch.stack` requires
    equal T, and the raw `RuntimeError` it would raise names only a tensor shape.
    Fail with the actual cause instead. At `batch_size: 1` this can never fire;
    it exists so a `batch_size > 1` run gets a diagnosis rather than a stack
    trace. Bucketing at B>1 needs a bucket-aware sampler."""
    _lens = {int(e.tokens.shape[0]) for e in examples}
    if len(_lens) > 1:
        raise ValueError(
            f"collate: mixed packed lengths {sorted(_lens)} in one batch. Under "
            f"data.pad_to_buckets a batch must draw rows from a SINGLE bucket "
            f"(torch.stack needs equal T). Use batch_size 1, or add a "
            f"bucket-grouping sampler.")
    tokens = torch.stack([e.tokens for e in examples])
    positions = torch.stack([e.positions for e in examples])
    denoise_mask = torch.stack([e.denoise_mask for e in examples])
    roles = torch.stack([e.roles for e in examples])
    role_position_ids = torch.stack([e.role_position_ids for e in examples])
    alignments = torch.stack([e.alignments for e in examples])
    modality_ids = torch.stack([e.modality_ids for e in examples])
    attention_mask = torch.stack([e.attn_mask for e in examples]).unsqueeze(1)  # (B,1,T,T)
    valid_token_mask = torch.ones_like(denoise_mask, dtype=torch.bool)
    boundaries = [e.segment_boundaries for e in examples]

    context = context_mask = None
    texts = [e.text for e in examples]
    if any(t is not None for t in texts):
        if any(t is None for t in texts):
            raise ValueError(
                "collate: mixed text / no-text examples in one batch. Keep a "
                "batch all-conditioned or all-unconditioned; for CFG, run a "
                "separate context=None pass through the model."
            )
        in_masks = [e.text_mask for e in examples]
        d_ctx, bsz = texts[0].shape[1], len(examples)
        context = texts[0].new_zeros(bsz, GEMMA_PAD_LEN, d_ctx)
        context_mask = texts[0].new_zeros(bsz, GEMMA_PAD_LEN)
        for i, t in enumerate(texts):
            m = in_masks[i]
            if GEMMA_PAD_SIDE == "legacy_head":
                length = min(t.shape[0], GEMMA_PAD_LEN)
                context[i, :length] = t[:length]
                context_mask[i, :length] = m[:length] if m is not None else 1.0
            elif m is not None:
                # COMPACT the real tokens to the front, do NOT slice t[:GEMMA_PAD_LEN].
                # Gemma is decoder-only and its precomputed embeddings are
                # LEFT-padded (real tokens occupy the TAIL, e.g. 943..1023 of
                # 1024). A head slice therefore
                # kept 0 real tokens on every row and handed cross-attention an
                # all-padding context with an all-zero mask, so `text_pad`
                # substituted the learnable token everywhere and the caption never
                # reached the model. Selecting by mask is padding-side agnostic.
                sel = m.to(torch.bool)
                n = min(int(sel.sum()), GEMMA_PAD_LEN)
                if n:
                    context[i, :n] = t[sel][:n]
                    context_mask[i, :n] = 1.0
            else:
                length = min(t.shape[0], GEMMA_PAD_LEN)  # truncate over-long captions
                context[i, :length] = t[:length]
                context_mask[i, :length] = 1.0
        if TEXT_NO_MASK:
            # Zero the padding rows and attend everywhere (ctx_bias=None path);
            # semantics at the module-top definition.
            context = context * context_mask[..., None]
            context_mask = None

    bound_min = bound_max = None
    if all(e.bound_min is not None for e in examples):
        bound_min = torch.stack([e.bound_min for e in examples])
        bound_max = torch.stack([e.bound_max for e in examples])
    # Task-dispatched auxiliary loss: present only when the dataset set `target_shape` (training.task_loss on).
    target_shapes = aux_kinds = aux_mask = None
    if any(getattr(e, "target_shape", None) is not None for e in examples):
        target_shapes = [e.target_shape for e in examples]
        aux_kinds = [e.aux_kind for e in examples]
        if any(e.aux_mask is not None for e in examples):
            aux_mask = torch.stack([e.aux_mask if e.aux_mask is not None else torch.zeros_like(denoise_mask[i])
                                    for i, e in enumerate(examples)])
    return PackedBatch(
        tokens=tokens, positions=positions, denoise_mask=denoise_mask,
        roles=roles, role_position_ids=role_position_ids, alignments=alignments,
        modality_ids=modality_ids, attention_mask=attention_mask,
        valid_token_mask=valid_token_mask, segment_boundaries=boundaries,
        context=context, context_mask=context_mask,
        text_keys=[getattr(e, "text_key", None) for e in examples],
        bound_min=bound_min, bound_max=bound_max,
        target_shapes=target_shapes, aux_kinds=aux_kinds, aux_mask=aux_mask,
    )
