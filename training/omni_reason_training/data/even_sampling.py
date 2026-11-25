"""Even task-family sampling — decouple the STEP mix from physical row counts.

**Self-contained by design.** Nothing in the core imports this module except the
one opt-in branch in `cli.py:_make_loader`. Delete this file and that branch and
the package is byte-identical to a run without it. Off unless
`training.per_task_sample_weight` is non-empty.

Why it exists
-------------
A merged corpus is never balanced. One five-family mix, for example::

    sam_rv2v 54.8% | style_ref 20.8% | style_named 20.8% | soccer_v2v 2.2%
    | sam_v2v 1.4%

so uniform shuffling spends >half its steps on reference-conditioned tracking
and ~1% on text-specified segmentation — sam_v2v is ~39x under-represented
against sam_rv2v.
`WeightedResumableSampler` draws WITH REPLACEMENT from per-row weights, so a
family's share of *training steps* is whatever you ask for, independent of how
many rows it physically has.

There is deliberately no bucketed variant. Its only purpose would be to keep
same-shape rows contiguous so one NEFF stays resident (~10 s/step vs ~100 s/step
on a shape switch). With `data.null_ref` on there is a single shape, so there is
nothing to chunk. If a corpus reintroduces multiple shapes, add a bucketed
sampler.

Distributed semantics
---------------------
Every rank builds the SAME weighted stream from ``seed + epoch``, then filters
by POSITION (``pos % world_size == rank``):

* pure TP / SP (``world_size=1`` here — `_make_loader` passes the dp degree):
  every rank yields the identical stream, which TP correctness requires — tp/sp
  ranks shard compute, not data;
* dp > 1: each dp replica takes a disjoint slice of the shared stream. The
  per-epoch stream is cut to a multiple of ``world_size`` (at most
  ``world_size - 1`` draws dropped), so every rank yields the SAME number of
  batches per epoch and all ranks roll over together.

Resume
------
``cursor`` counts SAMPLES consumed from the shared stream in the current epoch
(all ranks together — at dp=4, batch 1, one optimizer step with grad_accum 2
consumes 8). A cursor beyond one epoch wraps: ``cursor=num_samples*2 + 5`` means
epoch+2, position 5 — so ``step * dp * batch_size * grad_accum`` from a parent
run can be passed straight in and lands on the parent's exact row, epoch
redraws included. ``step(n)`` advances it; ``set_epoch(e)`` starts epoch ``e``
at 0; ``state_dict()``/``load_state_dict()`` carry ``{seed, epoch, cursor,
num_samples, world_size}`` (ints only) so a checkpoint resumes the exact stream
instead of reshuffling (which the stock `DistributedSampler` cannot do).

Usage
-----
    training:
      per_task_sample_weight: {sam_rv2v: 0.365, style_ref: 0.963,
                               style_named: 0.963, soccer_v2v: 8.993,
                               sam_v2v: 14.274}

or let `even_weights()` compute them::

    weights = even_weights(rows)          # flat mix over whatever families exist
"""

from __future__ import annotations

import collections
from typing import Any, Iterator

import torch
from torch.utils.data import Sampler

__all__ = [
    "family_of",
    "family_counts",
    "even_weights",
    "sample_weights",
    "WeightedResumableSampler",
]


# `domain_kind` values whose own name is too vague to be a family label; these
# fall back to the `mode`-derived names instead.
_VAGUE_DOMAINS = {"general", "", None}


def _domain(row: dict[str, Any]) -> str:
    """Task domain, preferring the manifest's own `domain_kind` tag."""
    d = row.get("domain_kind")
    if d not in _VAGUE_DOMAINS:
        return str(d)
    fam = row.get("_family") or ""
    for known in ("sam", "soccer", "styled"):
        if known in fam:
            return known
    return "unknown"


def family_of(row: dict[str, Any]) -> str:
    """Manifest row -> task-family label.

    The family axis is **(task domain, conditioning modality)** — NOT which prep
    directory a row came from. Prep directories are an artifact of how the data
    was chunked: two directories can hold the *same job* on the same source
    material, and a third can be that job again with the targets specified in
    text instead of shown in a reference frame. What actually changes the
    learning problem — and the packed sequence length — is whether a
    reference is present:

        (sam,    0 refs) -> ``sam_v2v``     "Segment the following targets ..."
        (sam,    1 ref)  -> ``sam_rv2v``    "Track the objects shown in the
                                             reference image ..."
        (soccer, 0 refs) -> ``soccer_v2v``
        (styled, 0 refs) -> ``style_named``  style named in the caption
        (styled, 1 ref)  -> ``style_ref``    style shown as an image

    STYLE keeps its own names because its `domain_kind` is the
    uninformative ``"general"``; everything else composes as
    ``<domain>_<v2v|rv2v>``. An explicit ``task_family`` field always wins.
    """
    if row.get("task_family"):
        return str(row["task_family"])
    mode = row.get("mode") or ""
    has_ref = bool(row.get("refs"))
    # STYLE's dual-row schema: same clips, two conditioning modalities.
    if mode == "v2v_styled_ref" or (_domain(row) == "styled" and has_ref):
        return "style_ref"
    if mode == "v2v_styled_named" or (_domain(row) == "styled" and not has_ref):
        return "style_named"
    return f"{_domain(row)}_{'rv2v' if has_ref else 'v2v'}"


def family_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Family -> physical row count (for logging / weight derivation)."""
    return dict(collections.Counter(family_of(r) for r in rows))


def even_weights(rows: list[dict[str, Any]], alpha: float = 1.0) -> dict[str, float]:
    """Per-family weights interpolating between natural and uniform mixes.

    ``w_f ∝ n_f**-alpha``, so a family's share of steps is ``∝ n_f**(1-alpha)``:

        alpha = 0   natural — share follows physical row counts
        alpha = 1   uniform — every family gets 1/F of the steps (the default)
        alpha = 0.5 temperature/sqrt mix

    The default stays 1.0, so existing callers are unaffected.

    Uniform stops being the right answer once the corpus is very unbalanced.
    With 5 families spanning 39x, alpha=1 costs little. With 19 families
    spanning **745x** (a 35,759-row family against a 48-row one), alpha=1 would
    replay each row of the small family ~143 times per pass — memorisation, not
    learning, and it buys almost nothing in return: expected corpus coverage
    over 160k draws is 70.5% at alpha=1 against 64.3% at alpha=0.5, because the
    extra steps go to the tiny families that were already saturated. alpha=0.5
    caps the worst repeat factor at ~20x while still giving the 48-row family
    0.6% of steps instead of the 0.04% it would get naturally.

    Weights are normalised so the mean per-row weight is 1.0 — this keeps the
    effective sample count (and hence the loss scale) comparable to an
    unweighted run.
    """
    counts = family_counts(rows)
    if not counts:
        return {}
    raw = {fam: c ** (-alpha) for fam, c in counts.items()}
    n = sum(counts.values())
    mass = sum(raw[fam] * c for fam, c in counts.items())
    return {fam: w * n / mass for fam, w in raw.items()}


def sample_weights(
    rows: list[dict[str, Any]], weight_dict: dict[str, float],
) -> list[float]:
    """One sampling weight per row, keyed by task family.

    An unrecognised family or a non-positive weight is a config bug, not
    something to paper over with a default — both raise, loudly, naming the
    offending row.
    """
    out: list[float] = []
    for i, row in enumerate(rows):
        fam = family_of(row)
        if fam not in weight_dict:
            raise KeyError(
                f"sample_weights: task family {fam!r} (row {i}) is not in "
                f"training.per_task_sample_weight. Known: {sorted(weight_dict)}. "
                f"Add it, or use even_weights() to derive the full mapping."
            )
        w = float(weight_dict[fam])
        if w <= 0:
            raise ValueError(
                f"sample_weights: weight for {fam!r} must be > 0, got {w}. "
                f"To exclude a family, filter it out of the manifest instead — "
                f"a zero weight silently drops rows that still cost dataset size."
            )
        out.append(w)
    return out


class WeightedResumableSampler(Sampler[int]):
    """Draw indices WITH REPLACEMENT, weighted per row; resumable; dp-aware.

    Each epoch draws ``num_samples`` indices via
    ``torch.multinomial(weights, replacement=True)`` seeded by ``seed + epoch``,
    so repeated iteration at the same epoch is bit-equal and a checkpoint can
    resume mid-stream through ``cursor`` (module docstring, "Resume").
    """

    def __init__(
        self, weights: list[float], *, seed: int = 0, epoch: int = 0,
        cursor: int = 0, world_size: int = 1, rank: int = 0,
        num_samples: int | None = None,
    ) -> None:
        if not weights:
            raise ValueError("WeightedResumableSampler: weights must be non-empty")
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        self.num_samples = int(num_samples if num_samples is not None else len(weights))
        if self.num_samples < world_size:
            raise ValueError(f"num_samples ({self.num_samples}) must be >= world_size "
                             f"({world_size}): every dp rank needs a sample per epoch")
        # double precision so a 0.365 vs 14.274 spread keeps its exact ratio
        self._weights = torch.tensor(weights, dtype=torch.double)
        self.seed = int(seed)
        self.world_size, self.rank = int(world_size), int(rank)
        self.epoch, self.cursor = int(epoch), 0
        self.seek(cursor)

    @property
    def epoch_len(self) -> int:
        """Samples consumed per epoch by ALL ranks together: ``num_samples``
        cut to a multiple of ``world_size`` so every rank gets the same count."""
        return self.num_samples - self.num_samples % self.world_size

    def seek(self, cursor: int) -> None:
        """Position the stream ``cursor`` samples into the CURRENT epoch; a
        value at or past the epoch end wraps into later epochs (``epoch_len``
        per epoch, the seed+epoch redraw happening at each boundary), so
        ``(epoch e, cursor epoch_len)`` and ``(epoch e+1, cursor 0)`` are the
        same position and always stored as the latter."""
        cursor = int(cursor)
        if cursor < 0:
            raise ValueError(f"cursor must be >= 0, got {cursor}")
        skip, self.cursor = divmod(cursor, self.epoch_len)
        self.epoch += skip

    def _draw(self) -> list[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        return torch.multinomial(
            self._weights, self.num_samples, replacement=True, generator=g,
        ).tolist()

    def _positions(self) -> range:
        """Global stream positions this rank yields from the current cursor."""
        first = self.cursor + (self.rank - self.cursor) % self.world_size
        return range(first, self.epoch_len, self.world_size)

    def __iter__(self) -> Iterator[int]:
        draw = self._draw()
        for pos in self._positions():
            yield int(draw[pos])

    def __len__(self) -> int:
        return len(self._positions())

    def step(self, n: int = 1) -> None:
        """Advance the cursor by ``n`` samples consumed GLOBALLY (all dp ranks:
        ``dp * batch_size`` per micro-step). Call from the MAIN process only —
        under ``num_workers>0`` each worker holds a copy. Reaching the epoch end
        wraps to ``(epoch + 1, 0)``, which is what the loop's ``set_epoch(epoch
        + 1)`` at the rollover sets as well (idempotent)."""
        self.seek(self.cursor + int(n))

    def set_epoch(self, epoch: int) -> None:
        """Start epoch ``epoch`` (absolute) at cursor 0 -> new draw."""
        self.epoch, self.cursor = int(epoch), 0

    def state_dict(self) -> dict[str, int]:
        return {"seed": self.seed, "epoch": self.epoch, "cursor": self.cursor,
                "num_samples": self.num_samples, "world_size": self.world_size}

    def load_state_dict(self, sd: dict[str, int]) -> None:
        for k in ("num_samples", "world_size"):
            if k in sd and int(sd[k]) != getattr(self, k):
                raise ValueError(
                    f"WeightedResumableSampler.load_state_dict: {k} {int(sd[k])} in "
                    f"the checkpoint vs {getattr(self, k)} here -- a different "
                    f"corpus or dp degree; the stream cannot be resumed.")
        self.seed, self.epoch = int(sd["seed"]), int(sd["epoch"])
        self.cursor = 0
        self.seek(sd["cursor"])
