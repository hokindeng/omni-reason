"""Inference operations retained from the original model implementation."""

import torch

class TextConnector:
    def _inputs(self, hidden_states, attention_mask: torch.Tensor):
        hs = tuple(h.to(self.device, self.dtype) for h in hidden_states)
        return hs, attention_mask.to(self.device)

    @torch.inference_mode()
    def extract(self, hidden_states, attention_mask: torch.Tensor,
                padding_side: str = "left") -> tuple[torch.Tensor, torch.Tensor]:
        """Feature extractor ONLY (the stored training format). Returns
        `(features (B, L, 4096) in `self.dtype`, mask (B, L) int64)` on CPU —
        the mask is the INPUT tokenizer mask, untouched (pad rows of the
        features are zero)."""
        hs, m = self._inputs(hidden_states, attention_mask)
        feats, _audio = self.processor.feature_extractor(hs, m, padding_side)
        return feats.to(self.dtype).cpu(), m.to(torch.int64).cpu()
