"""Task-dispatched auxiliary loss (port of Super-Omni-2's `task_losses.py`), OFF by default.

    total = base + mean_i( lambda_kind(i) * extras_kind(i) )          base = the masked flow-matching MSE of `training_step`

`training.task_loss: false` (the default) never builds this object: `training_step` runs exactly the code it ran before,
so an A/B is one yaml key (`task_loss: true` vs `false`) on otherwise identical configs. A lambda of 0 switches one term off.

Four classes, one per row. Where the class comes from, highest priority first: the manifest row's own `loss_kind` field; the
`task_loss_map` JSON {task name: class}; the substring lists (`route_kind`, tried none -> bg_zero -> line -> temporal, `"*"` =
every task no earlier list claimed). A row that nothing classifies is treated as `none`.

  none      NO extra loss for this row: base flow-matching MSE only. The explicit way to say "leave this task alone".

  bg_zero   (Super-Omni-2 "sam": mask / matte outputs)   MSE on the target's BACKGROUND tokens only — the half of the tokens at
            or below the per-sample median of |x0|.mean(C). Keeps the model from drifting outside the mask.
  line      (Super-Omni-2 "soccer": thin drawn structures) L1 on the top `line_top_k_frac` target tokens by |x0_target - x0_source|
            (where the edit is). Needs a source that is frame-aligned AND has the target's token count; otherwise the row has
            no extra.
  temporal  (Super-Omni-2 "general")   temporal smoothness of the predicted clean signal x0_hat = x0 + sigma * (v_target - v_pred):
            mean squared difference between consecutive latent frames. NEVER of v_pred itself — v_target carries the i.i.d. noise
            difference between frames, so a correct v_pred is jittery by construction.
            `temporal_mode: residual` penalises (d x0_hat - d x0)^2 instead: zero value AND zero gradient at a perfect
            prediction, whereas the reference form (`x0_hat`, the default, faithful to Super-Omni-2) still pulls a perfect
            prediction towards a smoother-than-GT clip (its gradient there is -2*sigma*D^T D x0, not 0).

Division of labour (Neuron): everything that depends only on the CLEAN data — routing, the median split, the top-k — runs on
the CPU in the dataset worker (`row_aux`) and reaches the device as one {0,1} mask over the packed sequence; the device side is
elementwise ops, a view and a frame difference. No median / topk / boolean indexing on the device, no new compiled graph (only
`model` is compiled; this runs after it, like the base loss).

Invariants kept from the reference: extras are ADDITIVE (never scale the base); each extras function returns the un-scaled
per-sample value and the dispatcher alone applies lambda; per-sample values are combined with `torch.stack`.
These optional terms are disabled in the supported first-run recipe.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

KINDS = ("bg_zero", "line", "temporal")            # the three extras
NONE = "none"                                       # the fourth CLASS: this row gets NO extra loss (base only)
CLASSES = KINDS + (NONE,)                           # what a manifest row / a map file / the routing lists may say
TEMPORAL_MODES = ("x0_hat", "residual")


# ------------------------------------------------------------------ routing (CPU)
def route_kind(task: str | None, bg_zero_tasks, line_tasks, temporal_tasks, none_tasks=()) -> str | None:
    """Task name -> class, or None when no list matches (treated like `none`). Case-insensitive substring match; the lists
    are tried in the order none -> bg_zero -> line -> temporal, so `none_tasks` carves exceptions out of a later `"*"`."""
    if not task:
        return None
    t = task.lower()
    for kind, pats in zip((NONE,) + KINDS, (none_tasks, bg_zero_tasks, line_tasks, temporal_tasks)):
        for p in pats or ():
            if p == "*" or p.lower() in t:
                return kind
    return None


def row_class(row: dict) -> str | None:
    """A class written into the manifest row itself (`loss_kind`) — the highest-priority source. None = the row does not say."""
    k = row.get("loss_kind")
    if k is None:
        return None
    if k not in CLASSES:
        raise ValueError(f"manifest row {row.get('id', row.get('sample_id'))!r}: loss_kind={k!r}; accepted: {CLASSES}")
    return k


def row_task(row: dict) -> str | None:
    """The manifest keys that name a row's task, most specific first."""
    for k in ("canonical_task", "task", "delivery_task", "task_family"):
        if row.get(k):
            return str(row[k])
    return None


# ------------------------------------------------------- clean-data masks (CPU, dataset worker)
def bg_mask(target_tokens: torch.Tensor) -> torch.Tensor:
    """(T, C) clean target tokens -> (T,) {0,1}: tokens at or below the per-sample median luminance (`<=` keeps the whole
    constant-black cluster when more than half the tokens tie at the minimum)."""
    lum = target_tokens.float().abs().mean(-1)
    return (lum <= lum.median()).float()


def line_mask(target_tokens: torch.Tensor, source_tokens: torch.Tensor, top_k_frac: float) -> torch.Tensor:
    """(T, C) x 2 -> (T,) {0,1}: the top `top_k_frac` tokens by |target - source| (ties at the threshold are kept)."""
    delta = (target_tokens.float() - source_tokens.float()).abs().mean(-1)
    k = max(1, int(delta.numel() * top_k_frac))
    return (delta >= delta.topk(k).values[-1]).float()


def row_aux(kind: str | None, target_tokens: torch.Tensor, aligned_source_tokens: torch.Tensor | None,
            top_k_frac: float) -> tuple[str | None, torch.Tensor | None]:
    """(kind, target-length mask or None) for one row. `none` / unrouted -> (None, None); `line` without a usable source
    degrades to no extra."""
    if kind in (None, NONE):
        return None, None
    if kind == "bg_zero":
        return kind, bg_mask(target_tokens)
    if kind == "line":
        if aligned_source_tokens is None or aligned_source_tokens.shape != target_tokens.shape:
            return None, None
        return kind, line_mask(target_tokens, aligned_source_tokens, top_k_frac)
    return kind, None  # temporal needs no mask; None stays None


# ------------------------------------------------------------------ extras (device)
def masked_mse(v_pred, v_target, mask) -> torch.Tensor:
    """(T, C), (T, C), (T,) -> scalar: mean over masked tokens and channels of the squared error."""
    err = (v_pred.float() - v_target.float()).pow(2).mean(-1)
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


def masked_l1(v_pred, v_target, mask) -> torch.Tensor:
    err = (v_pred.float() - v_target.float()).abs().mean(-1)
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


def temporal_smoothness(v_pred, v_target, x0, sigma, shape, mode: str = "x0_hat") -> torch.Tensor:
    """Target rows (T, C) in (f, h, w) row-major order (`patchify`), `shape` = (F, H, W) latent. Scalar."""
    f, h, w = (int(d) for d in shape)
    if f * h * w != v_pred.shape[0]:
        raise ValueError(f"task_loss: target_shape {tuple(shape)} does not give {v_pred.shape[0]} target tokens")
    if f <= 1:
        return v_pred.new_zeros((), dtype=torch.float32)
    x0f = x0.float()
    x0_hat = (x0f + sigma.float() * (v_target.float() - v_pred.float())).reshape(f, h * w, -1)
    d = x0_hat[1:] - x0_hat[:-1]
    if mode == "residual":
        g = x0f.reshape(f, h * w, -1)
        d = d - (g[1:] - g[:-1])
    return d.pow(2).mean()


# ------------------------------------------------------------------ dispatcher
@dataclass
class TaskLoss:
    lambda_bg_zero: float = 0.5
    lambda_line: float = 0.5
    lambda_temporal: float = 0.3
    temporal_mode: str = "x0_hat"

    @classmethod
    def from_config(cls, tc) -> "TaskLoss | None":
        """`TrainingConfig` -> dispatcher, or None when the toggle is off (the caller then never enters this module)."""
        if not getattr(tc, "task_loss", False):
            return None
        return cls(float(tc.task_loss_lambda_bg_zero), float(tc.task_loss_lambda_line),
                   float(tc.task_loss_lambda_temporal), str(tc.task_loss_temporal_mode))

    def lam(self, kind: str) -> float:
        return {"bg_zero": self.lambda_bg_zero, "line": self.lambda_line, "temporal": self.lambda_temporal}[kind]

    def describe(self) -> str:
        return (f"task_loss ON: bg_zero x{self.lambda_bg_zero} line x{self.lambda_line} "
                f"temporal x{self.lambda_temporal} ({self.temporal_mode})")

    def extras(self, v_pred, v_target, x0, sigma, denoise_mask, aux_kinds, aux_mask, target_shapes) -> torch.Tensor:
        """Batch mean of lambda * extras, a scalar fp32 tensor on the inputs' device.

        v_pred / v_target / x0 (B, T, C); sigma (B,); denoise_mask (B, T) with 1 on the target rows; aux_kinds list[str|None];
        aux_mask (B, T) or None, zero outside the target; target_shapes list[(F, H, W)]. The target is the LAST n = F*H*W
        rows of the packed sequence (packing appends it after every condition and every pad), so it is a plain slice."""
        vals = []
        for i, kind in enumerate(aux_kinds or ()):
            lam = self.lam(kind) if kind in KINDS else 0.0
            if lam == 0.0:
                vals.append(v_pred.new_zeros((), dtype=torch.float32))
                continue
            f, h, w = target_shapes[i]
            n = int(f) * int(h) * int(w)
            vp, vt, xc = v_pred[i, -n:], v_target[i, -n:], x0[i, -n:]
            if kind == "temporal":
                e = temporal_smoothness(vp, vt, xc, sigma[i], (f, h, w), self.temporal_mode)
            else:
                m = aux_mask[i, -n:].float()
                e = masked_mse(vp, vt, m) if kind == "bg_zero" else masked_l1(vp, vt, m)
            vals.append(lam * e)
        if not vals:
            return v_pred.new_zeros((), dtype=torch.float32)
        return torch.stack(vals).mean()
