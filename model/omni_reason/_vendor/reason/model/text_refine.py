"""Inference operations retained from the original model implementation."""

import torch

class TextRefiner:
    @torch.no_grad()
    def __call__(self, context: torch.Tensor, context_mask: torch.Tensor | None
                 ) -> tuple[torch.Tensor, None]:
        if context is None:
            return context, None
        if context_mask is None:
            # Already consumed earlier in the pipeline -- nothing to refine
            # against. Returning unchanged is safer than inventing an all-valid
            # mask.
            return context, None
        # Build the additive mask the connector's entry point expects inline
        # (3 lines) rather than through the loader package's
        # `convert_to_additive_mask` helper, which is not installed in the
        # container. The exact recipe:
        #   (mask.int() - 1).to(dtype).reshape(B, 1, -1, S) * finfo(dtype).max
        # valid(1) -> 0.0 ; pad(0) -> -finfo.max. The connector only COMPARES
        # this (`>= 0`) and then returns a zeroed mask, so the huge sentinel
        # never reaches a softmax -- that is why -finfo.max is safe here even
        # though this repo uses -1e4 everywhere else (finfo.max -> -inf -> NaN
        # in bf16 if it ever hit an actual attention bias).
        dt = context.dtype
        add = ((context_mask.to(torch.int64) - 1).to(dt).reshape(
            context_mask.shape[0], 1, -1, context_mask.shape[-1])
            * torch.finfo(dt).max)
        # Call the VIDEO connector directly instead of `create_embeddings`.
        # Two reasons:
        #  1. Our base checkpoint carries BOTH a video and an audio connector, so
        #     `create_embeddings` raises "Audio connector is configured but no
        #     audio features were provided" unless we hand it audio features --
        #     which we would immediately discard, paying a second 1.6B forward.
        #  2. `create_embeddings`'s only other job is `_compute_right_pad_order`,
        #     normalising [pad, valid] -> [valid, pad]. Our `collate` ALREADY
        #     compacts real tokens to the front, so the input is right-padded and
        #     that sort is a documented no-op ("Idempotent for inputs already
        #     right-padded"). Skipping it changes nothing and saves a sort.
        # This is also the call the measurements in the module docstring were
        # made through.
        video, _mask = self._connector(context.to(self.dtype), add)
        return video.to(context.dtype), None
