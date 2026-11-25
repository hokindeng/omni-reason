"""JSONL manifest -> packed training examples.

`V1Dataset` is the layer ABOVE `packing.build_example`: it reads a JSONL
manifest (one JSON object per line = one training example), loads the
pre-encoded VAE latents + Gemma text embeddings from disk (the `training/run.py encode`
output), builds the `[refs | sources | target]` `Condition` list with structural
tags, and returns a `PackedExample`. Pair with `packing.collate` in a DataLoader
to get `PackedBatch`es.

Manifest row schema (paths are relative to `data_root`):

    {
      "id":         "clip_0001",                 # optional, for logging / errors
      "video_path": "latents/clip_0001.pt",      # REQUIRED: target VAE latent
      "text_path":  "conditions/cap_….pt",       # optional text embeds; absent =
                                                  #   unconditioned example. Paths are
                                                  #   read AS WRITTEN — never derived.
      "modality":   "video",                     # target modality: video | mask
      "refs":    [{"path": "latents/face.pt",  "alignment": "unaligned",
                   "modality": "video"}],        # 0..N reference conditions (REF)
      "sources": [{"path": "latents/canny.pt", "alignment": "aligned"}]  # 0..N (SOURCE)
    }

On-disk formats:
  - latent `.pt`: a `(C, F, H, W)` tensor, or a dict with a "latents"/"latent" key.
  - text `.pt`:   a dict `{"video_prompt_embeds": (L, Dctx),
                           "prompt_attention_mask": (L,),
                           "text_format": "extractor" | "connector"}` (legacy key
                  "prompt_embeds" is accepted; mask optional; the marker is
                  optional for pre-marker corpora, whose files are extractor
                  output).

TEXT FORMAT CONTRACT. `model.text_refine: frozen_connector` refines the stored
context once per step and therefore needs the feature-EXTRACTOR output
(`"extractor"`); `text_refine: none` feeds the stored context straight to the
DiT and therefore needs the CONNECTOR output (`"connector"`). Feeding the wrong
one runs the connector twice or never. `V1Dataset(text_format=...)` (set by
`from_config` from `cfg.model.text_refine`) refuses a file whose marker says
otherwise; unmarked files are accepted (production corpora predate the marker).

Note: on Neuron the DataLoader must run `num_workers=0` (the runtime is
fork-unsafe) — this Dataset itself is worker-agnostic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from omni_reason._vendor.reason.data.packing import (
    CC_FULL,
    AlignmentType,
    Condition,
    ModalityType,
    PackedExample,
    RoleType,
    build_example,
)

# Text storage format marker (key inside every text .pt written by `data/encode.py`).
TEXT_FORMAT_KEY = "text_format"
TEXT_FORMAT_EXTRACTOR = "extractor"   # feature-extractor output; connector runs per step
TEXT_FORMAT_CONNECTOR = "connector"   # connector output; nothing runs per step
TEXT_FORMAT_RAW = "raw"               # Gemma last_hidden_state (no connector checkpoint)


def expected_text_format(text_refine: str | None) -> str:
    """The stored text format a `model.text_refine` mode consumes."""
    if text_refine in ("none", "", None):
        return TEXT_FORMAT_CONNECTOR
    if text_refine == "frozen_connector":
        return TEXT_FORMAT_EXTRACTOR
    raise ValueError(f"model.text_refine: unknown mode {text_refine!r}")


# Manifest string -> enum.
_ALIGN_MAP = {
    "aligned": AlignmentType.ALIGNED,
    "unaligned": AlignmentType.UNALIGNED,
}
_MODALITY_MAP = {
    "video": ModalityType.VIDEO,
    "mask": ModalityType.MASK,
}


def _load_latent(path: Path) -> torch.Tensor:
    """Load a `(C, F, H, W)` latent from a `.pt` tensor or dict."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        for k in ("latents", "latent"):
            if k in data:
                data = data[k]
                break
        else:
            raise KeyError(f"{path}: latent dict has no 'latents'/'latent' key")
    if data.dim() != 4:
        raise ValueError(f"{path}: expected latent (C,F,H,W), got shape {tuple(data.shape)}")
    return data.to(torch.float32)


def _load_text(path: Path, text_format: str | None = None,
               ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load text embeddings `(L, Dctx)` fp32 + optional padding mask `(L,)` fp32.

    `text_format` = the format this run consumes (`expected_text_format`);
    a file carrying a DIFFERENT marker raises. Unmarked files pass."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    emb = d.get("video_prompt_embeds", d.get("prompt_embeds"))
    if emb is None:
        raise KeyError(f"{path}: text dict has no 'video_prompt_embeds'/'prompt_embeds'")
    stored = d.get(TEXT_FORMAT_KEY)
    if text_format is not None and stored is not None and stored != text_format:
        raise ValueError(
            f"{path}: stored text format is {stored!r} but this run consumes "
            f"{text_format!r} (model.text_refine). extractor files need "
            f"text_refine: frozen_connector; connector files need text_refine: none. "
            f"Fix the config or re-encode with training/run.py encode.")
    mask = d.get("prompt_attention_mask")
    if (stored is None and text_format == TEXT_FORMAT_EXTRACTOR and mask is not None
            and mask.is_floating_point() and bool(mask.bool().all())):
        # Unmarked file with an all-ones FLOAT mask: the fingerprint of the
        # connector-output format an earlier `data/encode.py` wrote (production
        # extractor files carry an int64 tokenizer mask with padding zeros).
        # Refining it per step would run the connector twice.
        raise ValueError(
            f"{path}: unmarked text file whose mask is float and all-ones -- this is "
            f"connector output, not the extractor output text_refine: frozen_connector "
            f"consumes. Re-encode with the current data/encode.py (--overwrite).")
    return emb.to(torch.float32), (mask if mask is None else mask.to(torch.float32))


def _align(s: str | None, default: AlignmentType) -> AlignmentType:
    return _ALIGN_MAP[s] if s is not None else default


def _modality(s: str | None) -> ModalityType:
    return _MODALITY_MAP[s or "video"]


class V1Dataset(Dataset):
    """Reads a JSONL manifest -> `PackedExample` per row (see module docstring).

    Args:
        manifest_path: path to the `.jsonl` manifest.
        data_root: base dir for the relative paths in the manifest (defaults to
            the manifest's own directory).
        fps: frames-per-second for the temporal position axis.
        ref_offset_sec / offset_step: unaligned-ref temporal-shift schedule
            (passed through to `build_example`).
        cc_policy: condition->condition self-attention policy ("full" | "strict").
        null_ref: `(h, w)` latent grid of the blank reference to insert when a row
            has no `refs`, so ref-less and ref-bearing rows pack to the same
            length (one NEFF instead of two). `None` (default) = off, byte-identical
            to the previous behaviour. See `packing.build_example`.
        text_format: the stored text format this run consumes ("extractor" |
            "connector", see module docstring); a marked file that disagrees
            raises. `None` = no check.
    """

    def __init__(
        self, manifest_path: str | Path, data_root: str | Path | None = None, *,
        fps: float = 24.0, ref_offset_sec: float = 2.0, offset_step: float = 1.0,
        cc_policy: str = CC_FULL, null_ref: tuple[int, int] | None = None,
        pad_to: int | None = None, pad_to_buckets=None,
        text_format: str | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.text_format = text_format
        self.data_root = Path(data_root) if data_root else self.manifest_path.parent
        self.fps = fps
        self.ref_offset_sec = ref_offset_sec
        self.offset_step = offset_step
        self.cc_policy = cc_policy
        self.null_ref = tuple(null_ref) if null_ref else None
        self.pad_to = pad_to or None
        # LENGTH BUCKETING: per-row `pad_to` = the smallest bucket
        # that fits the row. Takes precedence over `pad_to`. Empty = off.
        self.pad_to_buckets = sorted(int(x) for x in (pad_to_buckets or []))
        with open(self.manifest_path) as f:
            self.rows: list[dict[str, Any]] = [
                json.loads(ln) for ln in f if ln.strip()
            ]
        # Task-dispatched auxiliary loss (training/task_losses.py): None = off, `__getitem__` adds nothing to the example.
        # `from_config` fills it from `training.task_loss*` when the toggle is on.
        self.task_loss: dict | None = None

    @classmethod
    def from_config(cls, cfg, manifest_path: str | Path | None = None) -> "V1Dataset":
        """Build from the top-level `Config` (uses data + position groups)."""
        ds = cls._from_config(cfg, manifest_path)
        tc = getattr(cfg, "training", None)
        if tc is not None and getattr(tc, "task_loss", False):
            ds.enable_task_loss(tc)
        return ds

    def enable_task_loss(self, tc) -> None:
        """Route every manifest row to an extras kind once, up front (so the assignment can be printed and audited before a
        run), and keep what `__getitem__` needs. Class per row = the row's `loss_kind` field if present, else the
        `training.task_loss_map` JSON {task name: class} when set (a task missing from it -> none), else the substring
        lists. Classes: bg_zero | line | temporal | none (none = base loss only)."""
        from omni_reason_training.core.task_losses import CLASSES, NONE, route_kind, row_class, row_task  # noqa: PLC0415
        table = None
        if getattr(tc, "task_loss_map", ""):
            table = json.loads(Path(tc.task_loss_map).read_text())
            bad = {k: v for k, v in table.items() if v not in CLASSES}
            if bad:
                raise ValueError(f"training.task_loss_map: unknown class(es) {bad}; accepted: {CLASSES}")
        kinds, per_task = [], {}
        for row in self.rows:
            t = row_task(row)
            k = row_class(row)                                   # 1. the row's own `loss_kind`
            if k is None and table is not None:
                k = table.get(t)                                 # 2. the map file (a task missing from it -> none)
            elif k is None:
                k = route_kind(t, tc.task_loss_bg_zero_tasks, tc.task_loss_line_tasks, tc.task_loss_temporal_tasks,
                               getattr(tc, "task_loss_none_tasks", ()))   # 3. the substring lists
            k = None if k in (None, NONE) else k                 # `none` and unclassified rows: base loss only
            kinds.append(k)
            per_task.setdefault(t, [k, 0])[1] += 1
        self.task_loss = {"kinds": kinds, "top_k_frac": float(tc.task_loss_line_top_k_frac), "per_task": per_task}

    def task_loss_summary(self) -> str:
        """One line per kind: rows and tasks — printed by `fit`'s caller so every run records its own assignment."""
        if not self.task_loss:
            return "task_loss: off"
        from omni_reason_training.core.task_losses import row_task  # noqa: PLC0415
        agg: dict = {}                                 # per ROW: a row's own `loss_kind` can split one task over two classes
        for row, k in zip(self.rows, self.task_loss["kinds"]):
            a = agg.setdefault(k or "none", [0, set()]); a[0] += 1; a[1].add(row_task(row))
        agg = {k: (v[0], len(v[1])) for k, v in agg.items()}
        return "task_loss routing: " + " | ".join(f"{k}: {v[0]} rows / {v[1]} tasks" for k, v in sorted(agg.items()))

    @classmethod
    def _from_config(cls, cfg, manifest_path: str | Path | None = None) -> "V1Dataset":
        return cls(
            manifest_path or cfg.data.train_manifest,
            data_root=cfg.data.data_root or None,
            fps=cfg.data.fps,
            ref_offset_sec=cfg.position.ref_offset_sec,
            offset_step=cfg.position.offset_step,
            null_ref=tuple(cfg.data.null_ref) if cfg.data.null_ref else None,
            pad_to=cfg.data.pad_to or None,
            pad_to_buckets=cfg.data.pad_to_buckets,
            text_format=expected_text_format(cfg.model.text_refine),
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _text_for(self, row: dict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        tp = row.get("text_path")
        if tp is None:
            return None, None  # unconditioned example; paths come from the manifest only
        return _load_text(self.data_root / tp, self.text_format)

    def __getitem__(self, idx: int) -> PackedExample:
        row = self.rows[idx]
        target = _load_latent(self.data_root / row["video_path"])

        conditions: list[Condition] = []
        for r in row.get("refs", []):
            conditions.append(Condition(
                _load_latent(self.data_root / r["path"]),
                role=RoleType.REF,
                alignment=_align(r.get("alignment"), AlignmentType.UNALIGNED),
                modality=_modality(r.get("modality")),
            ))
        for s in row.get("sources", []):
            conditions.append(Condition(
                _load_latent(self.data_root / s["path"]),
                role=RoleType.SOURCE,
                alignment=_align(s.get("alignment"), AlignmentType.ALIGNED),
                modality=_modality(s.get("modality")),
            ))

        text, text_mask = self._text_for(row)
        ex = self._build(target, conditions, text, text_mask, row, idx)
        if self.task_loss is not None:
            self._attach_task_loss(ex, idx, target, conditions)
        return ex

    def _attach_task_loss(self, ex: PackedExample, idx: int, target, conditions) -> None:
        """CPU side of the auxiliary loss: the row's kind + the clean-data mask over the packed sequence (target = last rows)."""
        from omni_reason._vendor.reason.model.transformer.patchify import patchify  # noqa: PLC0415
        from omni_reason_training.core.task_losses import row_aux  # noqa: PLC0415
        tok = lambda lat: patchify(lat.unsqueeze(0)).squeeze(0)  # noqa: E731  (T, C), the order packing uses
        src = next((c.latent for c in conditions if c.role == RoleType.SOURCE and c.alignment == AlignmentType.ALIGNED
                    and tuple(c.latent.shape) == tuple(target.shape)), None)
        t_tok = tok(target)
        kind, m = row_aux(self.task_loss["kinds"][idx], t_tok, None if src is None else tok(src), self.task_loss["top_k_frac"])
        ex.target_shape = tuple(int(d) for d in target.shape[1:])
        ex.aux_kind = kind
        if m is not None:
            full = torch.zeros(ex.tokens.shape[0], dtype=torch.float32)
            full[-t_tok.shape[0]:] = m
            ex.aux_mask = full

    def _build(self, target, conditions, text, text_mask, row, idx) -> PackedExample:
        return build_example(
            target, conditions, text=text, text_mask=text_mask,
            text_key=(row.get("text_path") if text is not None else None),
            modality=_modality(row.get("modality")), fps=self.fps,
            ref_offset_sec=self.ref_offset_sec, offset_step=self.offset_step,
            cc_policy=self.cc_policy, null_ref=self.null_ref, pad_to=self.pad_to,
            pad_to_buckets=self.pad_to_buckets, row_id=row.get("id", idx),
        )
